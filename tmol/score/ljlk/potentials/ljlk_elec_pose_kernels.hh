#pragma once

#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/reduce_ops.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/count_pair.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/sphere_overlap_dispatch.hh>
#include <tmol/score/common/tile_atom_pair_evaluation.hh>
#include <tmol/score/common/upper_triangle_indices.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/ljlk/potentials/ljlk_elec_ctx.hh>
#include <tmol/score/ljlk/potentials/ljlk_elec_tile.hh>
#include <type_traits>

// Caller owns zeroed score/coordinate-gradient/f64 accumulation buffers.
// Scientific traversal, count-pair behavior, derivatives and dispatch policy
// are common; framework bindings own allocation, streams and registration.
namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {
namespace ljlk_elec_detail {

constexpr int tile_size = 32;
// Must not sit below the widest block type the database carries: the shared
// tile is indexed by a block's own connection count, so a narrower bound writes
// past it. The unfused kernels hold the same number.
constexpr int max_n_conn = 12;

// Consecutive candidates often share the first rotamer and backbone
// coordinates of the second. Keep one tile per worker, scoped to this
// call. Only unchanged columns can reuse their unweighted atom scores.
template <typename Scores>
struct RotamerTileCache {
  common::BlockPair previous{-1};
  int previous_offset = 0;
  bool reuse[tile_size];
  Scores scores[tile_size][tile_size];

  template <typename Coords>
  void prepare(common::BlockPair pair, Coords coords, int offset, int count) {
    bool const same = previous.pose == pair.pose && previous.rot1 == pair.rot1
                      && previous.block2 == pair.block2
                      && previous.type2 == pair.type2;
    for (int j = 0; j < count; ++j) {
      reuse[j] = same;
      if (!same) continue;
      auto const& a = coords[previous_offset + j];
      auto const& b = coords[offset + j];
      reuse[j] = a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
    }
    previous = pair;
    previous_offset = offset;
  }
};

template <typename Real>
struct ScoringData {
  int pose_ind;
  int output_ind;
  LJLKElecSingleResData<Real, int32_t> r1;
  LJLKElecSingleResData<Real, int32_t> r2;
  int min_separation;
  bool crossover_3full;
  unsigned char* conn_seps;
  LJGlobalParams<Real> ljlk_global_params;
  tmol::score::elec::potentials::ElecGlobalParams<Real> elec_global_params;
  Real total_ljatr;
  Real total_ljrep;
  Real total_lk;
  Real total_elec;
  Real total_weighted;
};

template <
    bool weighted,
    bool rotamer_pairs,
    template <tmol::Device> class DeviceOperations,
    tmol::Device D,
    int nt,
    typename Real,
    typename Shared>
TMOL_DEVICE_FUNC void store_score_totals(
    int tid,
    ScoringData<Real>& data,
    Shared& shared,
    TView<Real, 4, D> output,
    double* pose_accum,
    int n_outputs) {
  // Summing thousands of FP32 block-pair energies into a pose-sized FP32
  // total loses low bits in an order-dependent way, especially when weighted
  // terms cancel. Both CPU and CUDA accumulate these totals in double and
  // round once on output. Atom-pair arithmetic and derivatives retain Real.
  if constexpr (weighted) {
    Real const total = DeviceOperations<D>::template reduce_in_workgroup<nt>(
        data.total_weighted, shared, tmol::portable::plus_t<Real>());
    if (tid == 0) {
      if constexpr (rotamer_pairs) {
        output[0][0][0][data.output_ind] = total;
      } else {
        accumulate<D, double>::add(pose_accum[data.pose_ind], double(total));
      }
    }
  } else {
    Real const totals[4] = {
        DeviceOperations<D>::template reduce_in_workgroup<nt>(
            data.total_ljatr, shared, tmol::portable::plus_t<Real>()),
        DeviceOperations<D>::template reduce_in_workgroup<nt>(
            data.total_ljrep, shared, tmol::portable::plus_t<Real>()),
        DeviceOperations<D>::template reduce_in_workgroup<nt>(
            data.total_lk, shared, tmol::portable::plus_t<Real>()),
        DeviceOperations<D>::template reduce_in_workgroup<nt>(
            data.total_elec, shared, tmol::portable::plus_t<Real>())};
    if (tid == 0) {
      for (int score_type = 0; score_type < 4; ++score_type) {
        accumulate<D, double>::add(
            pose_accum[score_type * n_outputs + data.pose_ind],
            double(totals[score_type]));
      }
    }
  }
}

}  // namespace ljlk_elec_detail

template <
    bool require_gradient,
    bool weighted,
    bool rotamer_pairs,
    template <tmol::Device> class DeviceOperations,
    tmol::Device D,
    typename Real,
    typename Int,
    typename GradReal = Real>
auto ljlk_elec_native_forward(
    ContextManager& mgr,
    LJLKElecCtxT<common::TViewBinder<D>::template View, Real, Int> c,
    TView<Int, 1, D> shared_compact_block_neighbors,
    TView<Real, 1, D> output_gradients,
    Int n_valid_rots,
    TView<tmol::portable::Vec<GradReal, 3>, 2, D> dV_dcoords,
    double* pose_accum,
    bool allow_split_pairs = false,
    common::sphere_overlap::CpuNeighborShard shard = {}) -> void {
  using namespace ljlk_elec_detail;
  using Real3 = tmol::portable::Vec<Real, 3>;
  // Pair physics stays in Real; callers may widen only the atomic sum.
  static_assert(sizeof(GradReal) >= sizeof(Real));
  static_assert(!require_gradient || !rotamer_pairs || weighted);
  // Rotamer backward only needs coordinate derivatives; its score table is
  // discarded by autograd.
  constexpr bool compute_scores = !require_gradient || !rotamer_pairs;
  using PairScores = tmol::portable::array<Real, compute_scores ? 4 : 0>;
  using Cache = RotamerTileCache<PairScores>;

  int const n_poses = c.rot_offset_for_block.size(0);
  int const max_n_blocks = c.max_n_blocks;
  int const max_n_upper_triangle_inds = score::common::checked_triangular_size(
      max_n_blocks, true, "fused LJ/LK-electrostatics block-pair dispatch");

  int constexpr n_output_scores = weighted ? 1 : 4;
  int const n_outputs = rotamer_pairs ? c.dispatch_indices.size(1) : n_poses;
  LAUNCH_BOX_32_OCC_AS(launch_t, 32);
  CTA_REAL_REDUCE_T_TYPEDEF;
  // CPU workgroup lanes run serially; one lane traverses each tile directly.
  constexpr int score_nt = D == tmol::Device::CPU ? 1 : nt;
  // An empty view for a single-block pose requests its implicit self pair.
  // An explicit compact list containing only count=0 still requests no pairs.
  // Invalid rotamers/types and atom-distance cutoffs remain the pair body's
  // responsibility, exactly as for explicit candidate lists.
  bool const implicit_self_pairs =
      !rotamer_pairs && max_n_blocks == 1
      && shared_compact_block_neighbors.size(0) == 0;
#ifdef __NVCC__
  int const candidate_capacity =
      implicit_self_pairs ? n_poses
                          : shared_compact_block_neighbors.size(0) - 1;
  // Small systems have too few residue pairs to occupy the GPU. Partition
  // each tile's atom-pair lanes across CTAs while sharing its exact physics,
  // loaders and reductions. Large batches retain their original dispatch.
  int const pair_shards =
      !rotamer_pairs ? common::sphere_overlap::small_pair_partitions(
                           candidate_capacity, c.block_type_atom_types.size(1))
                     : 1;
#else
  int const pair_shards = 1;
#endif

  auto finalize_pose_scores = [&]() {
    if constexpr (!rotamer_pairs) {
      if (c.output.data() == nullptr) return;
      DeviceOperations<D>::template forall<launch_t>(
          mgr, n_outputs, [=] TMOL_DEVICE_FUNC(int p) {
            for (int term = 0; term < n_output_scores; ++term) {
              c.output[term][p][0][0] = Real(pose_accum[term * n_outputs + p]);
            }
          });
    }
  };

#ifdef __NVCC__
  auto eval_pair = ([=] TMOL_DEVICE_FUNC(
                        int candidate, auto pair_mode_tag, int pair_shard = 0) {
    constexpr auto pair_mode = decltype(pair_mode_tag)::value;
    constexpr Cache* cache = nullptr;
#else
  auto eval_neighbor = ([=](int candidate, Cache* cache = nullptr) {
    constexpr auto pair_mode = common::TilePairMode::InterAndIntra;
    int const pair_shard = 0;
#endif
    Real derivative_scale = 1;
    if (require_gradient && rotamer_pairs) {
      derivative_scale = output_gradients[candidate];
    }
    common::BlockPair pair;
    if (rotamer_pairs) {
      if (!pair.load_sparse(c, candidate)) {
        // Sparse forward owns an uninitialized output slot for padded pairs.
        if (compute_scores) {
          DeviceOperations<D>::template for_each_in_workgroup<score_nt>(
              [&](int tid) {
                if (tid == 0) c.output[0][0][0][candidate] = 0;
              });
        }
        return;
      }
    } else if (pair_mode == common::TilePairMode::Intra) {
      int const block = candidate % max_n_blocks;
      if (!pair.load_pose(c, candidate / max_n_blocks, block, block)) return;
    } else {
      auto const indices = common::upper_triangle_inds_from_linear_index(
          candidate % max_n_upper_triangle_inds, max_n_blocks + 1);
      int const b1 = common::get<0>(indices), b2 = common::get<1>(indices) - 1;
      if (pair_mode == common::TilePairMode::Inter && b1 == b2) return;
      if (!pair.load_pose(c, candidate / max_n_upper_triangle_inds, b1, b2))
        return;
    }

    SHARED_MEMORY union shared_mem_union {
      shared_mem_union() {}
      LJLKElecSharedData<Real, tile_size, max_n_conn, int32_t> m;
      CTA_REAL_REDUCE_T_VARIABLE;
    } shared;

    ScoringData<Real> data{};
    prepare_ljlk_elec_pair<DeviceOperations, D, score_nt>(
        c, pair, data, shared.m, {});
#ifndef __NVCC__
    if (cache) {
      if (pair.block1 == pair.block2 || data.r1.n_atoms > tile_size
          || data.r2.n_atoms > tile_size)
        cache = nullptr;
      else
        cache->prepare(
            pair, c.rot_coords, data.r2.rot_coord_offset, data.r2.n_atoms);
    }
#endif
    data.pose_ind = pair.pose;
    data.output_ind = candidate;

    auto load_tile = [&](int,
                         int start,
                         int count,
                         LJLKElecSingleResData<Real, int32_t>& res,
                         int const* conn_ats) {
      load_ljlk_elec_tile<DeviceOperations, D, score_nt, tile_size>(
          c, res, conn_ats, start, count);
    };

    auto eval_pairs = ([&](ScoringData<Real>& data,
                           int start1,
                           int start2,
                           bool intra) {
      Real const cutoff2 = ljlk_elec_cutoff2(data);
      auto pair_score = ([&](int pair_start1,
                             int pair_start2,
                             int atom1,
                             int atom2,
                             ScoringData<Real> const& pair_data) {
        Real3 const delta = coord_from_shared(pair_data.r1.coords, atom1)
                            - coord_from_shared(pair_data.r2.coords, atom2);
        Real const dist2 = delta.squaredNorm();
        if (dist2 >= cutoff2) return PairScores{};
        Real const dist = tmol::portable::math::sqrt(dist2);
        auto const result =
            evaluate_ljlk_elec_pair<require_gradient, tile_size>(
                pair_start1,
                pair_start2,
                atom1,
                atom2,
                intra,
                pair_data,
                dist2,
                dist,
                c);
        if (require_gradient && dist != 0) {
          common::add_pair_gradient<weighted, false, D, GradReal>(
              pair_data.r1.rot_coord_offset + pair_start1 + atom1,
              pair_data.r2.rot_coord_offset + pair_start2 + atom2,
              dist,
              delta,
              result.derivative,
              c.score_weights,
              dV_dcoords,
              derivative_scale);
        }
        if constexpr (compute_scores)
          return result.energy;
        else
          return PairScores{};
      });
      auto evaluate = ([&](int tid) {
        int const score_tid = tid + pair_shard * score_nt;
        int const score_stride = score_nt * pair_shards;
        auto score =
            [&](int row, int col, int i, int j, ScoringData<Real> const& tile) {
              if (cache && cache->reuse[j]) return cache->scores[i][j];
              auto result = pair_score(row, col, i, j, tile);
              if (cache) cache->scores[i][j] = result;
              return result;
            };
        auto const scores = common::evaluate_atom_pairs<tile_size, PairScores>(
            score_tid, score_stride, start1, start2, intra, data, score);
        if constexpr (compute_scores) {
          if constexpr (weighted) {
            data.total_weighted += c.score_weights[0] * scores[0]
                                   + c.score_weights[1] * scores[1]
                                   + c.score_weights[2] * scores[2]
                                   + c.score_weights[3] * scores[3];
          } else {
            data.total_ljatr += scores[0];
            data.total_ljrep += scores[1];
            data.total_lk += scores[2];
            data.total_elec += scores[3];
          }
        }
      });
      DeviceOperations<D>::template for_each_in_workgroup<score_nt>(evaluate);
    });
    auto eval_inter = ([&](ScoringData<Real>& data, int start1, int start2) {
      eval_pairs(data, start1, start2, false);
    });

    auto eval_intra = ([&](ScoringData<Real>& data, int start1, int start2) {
      eval_pairs(data, start1, start2, true);
    });

    common::tile_evaluate_rot_pair<DeviceOperations, D, tile_size, pair_mode>(
        pair, data, shared.m, load_tile, eval_inter, eval_intra);
    if (compute_scores) {
      auto reduce = [&](int tid) {
        store_score_totals<
            weighted,
            rotamer_pairs,
            DeviceOperations,
            D,
            score_nt>(tid, data, shared, c.output, pose_accum, n_outputs);
      };
      DeviceOperations<D>::template for_each_in_workgroup<score_nt>(reduce);
    }
  });

#ifdef __NVCC__
  using PairMode = common::TilePairMode;
  auto eval_neighbor = ([=] TMOL_DEVICE_FUNC(int candidate) {
    eval_pair(
        candidate, std::integral_constant<PairMode, PairMode::InterAndIntra>{});
  });
  if constexpr (!rotamer_pairs) {
    if (pair_shards > 1) {
      auto eval_shard = ([=] TMOL_DEVICE_FUNC(int candidate, int shard, int) {
        eval_pair(
            candidate,
            std::integral_constant<PairMode, PairMode::InterAndIntra>{},
            shard);
      });
      common::sphere_overlap::
          launch_partitioned_block_neighbors<DeviceOperations, D, launch_t>(
              mgr,
              shared_compact_block_neighbors,
              n_poses,
              max_n_blocks,
              pair_shards,
              eval_shard);
      finalize_pose_scores();
      return;
    }
  }
  if constexpr (!rotamer_pairs) {
    // The dense intra pass requires every diagonal pair. A supplied list can
    // omit any of them, even when its storage has full capacity.
    // Derivative evaluation has enough work to benefit at a smaller size.
    constexpr int min_split_rots = require_gradient ? 1024 : 2048;
    if (allow_split_pairs && max_n_blocks > 1 && n_valid_rots >= min_split_rots
        && shared_compact_block_neighbors.size(0) - 1 >= (1 << 15)) {
      auto eval_inter = ([=] TMOL_DEVICE_FUNC(int candidate) {
        eval_pair(
            candidate, std::integral_constant<PairMode, PairMode::Inter>{});
      });
      auto eval_intra = ([=] TMOL_DEVICE_FUNC(int candidate) {
        eval_pair(
            candidate, std::integral_constant<PairMode, PairMode::Intra>{});
      });
      common::sphere_overlap::launch_precomputed_block_neighbors<
          DeviceOperations,
          D,
          launch_t,
          Int>(
          mgr,
          shared_compact_block_neighbors,
          n_poses,
          max_n_blocks,
          eval_inter);
      DeviceOperations<D>::template foreach_pose_workgroup<launch_t>(
          mgr, n_poses, max_n_blocks, eval_intra);
      finalize_pose_scores();
      return;
    }
  }
#endif

  if constexpr (rotamer_pairs) {
    if constexpr (require_gradient) {
      // Rotamer pairs share coordinate outputs. Keep CPU workgroups serial;
      // CUDA accumulation is atomic, so its workgroups remain concurrent.
      DeviceOperations<D>::template foreach_workgroup<launch_t>(
          mgr, n_outputs, eval_neighbor);
    } else {
#ifdef __NVCC__
      DeviceOperations<D>::template foreach_independent_workgroup<launch_t>(
          mgr, n_outputs, eval_neighbor);
#else
      DeviceOperations<D>::foreach_independent_range(
          n_outputs, [&](int begin, int end) {
            Cache cache;
            for (int i = begin; i < end; ++i) eval_neighbor(i, &cache);
          });
#endif
    }
  } else {
    if (implicit_self_pairs) {
      DeviceOperations<D>::template foreach_pose_workgroup<launch_t>(
          mgr, n_poses, 1, eval_neighbor);
    } else {
      common::sphere_overlap::launch_precomputed_block_neighbors<
          DeviceOperations,
          D,
          launch_t,
          Int>(
          mgr,
          shared_compact_block_neighbors,
          n_poses,
          max_n_blocks,
          eval_neighbor,
          shard);
    }
  }
  finalize_pose_scores();
  return;
}

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
