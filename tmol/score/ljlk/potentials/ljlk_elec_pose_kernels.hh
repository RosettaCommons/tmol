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
#include <tmol/score/common/rotamer_reuse.hh>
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

constexpr int tile_size = common::atom_pair_tile_size;
constexpr int max_n_conn = common::atom_pair_max_connections;

// Consecutive candidates often share the first rotamer and backbone
// coordinates of the second. Keep one tile per worker, scoped to this
// call. Only unchanged columns can reuse their unweighted atom scores.
template <typename Scores>
struct RotamerTileCache {
  common::BlockPair previous{-1, 0, 0, 0, 0, 0, 0};
  int previous_offset = 0;
  bool reuse[tile_size];
  Scores scores[tile_size][tile_size];

  template <typename Coords>
  void prepare(common::BlockPair pair, Coords coords, int offset, int count) {
    bool const same = common::detail::same_rotamer_row(previous, pair);
    for (int j = 0; j < count; ++j) {
      reuse[j] = same
                 && common::detail::same_xyz(
                     coords[previous_offset + j], coords[offset + j]);
    }
    previous = pair;
    previous_offset = offset;
  }
};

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
    LJLKElecCtxT<common::TViewBinder<D>::template View, Real, Int> const& c,
    TView<Int, 1, D> shared_compact_block_neighbors,
    TView<Real, 1, D> output_gradients,
    [[maybe_unused]] Int n_valid_rots,
    TView<tmol::portable::Vec<GradReal, 3>, 2, D> dV_dcoords,
    double* pose_accum,
    [[maybe_unused]] bool allow_split_pairs = false,
    common::sphere_overlap::CpuNeighborShard shard = {}) -> void {
  using namespace ljlk_elec_detail;
  using Real3 = tmol::portable::Vec<Real, 3>;
  // Pair physics stays in Real; callers may widen only the atomic sum.
  static_assert(sizeof(GradReal) >= sizeof(Real));
  static_assert(!rotamer_pairs || weighted);
  // Rotamer backward only needs coordinate derivatives; its score table is
  // discarded by autograd.
  constexpr bool compute_scores = !require_gradient || !rotamer_pairs;
  using PairScores = tmol::portable::array<Real, compute_scores ? 4 : 0>;
  using Cache = RotamerTileCache<PairScores>;
  // Only CPU rotamer forward reuses atom scores across candidates.
  constexpr bool use_cache =
      D == tmol::Device::CPU && rotamer_pairs && !require_gradient;

  int const n_poses = c.rot_offset_for_block.size(0);
  int const max_n_blocks = c.max_n_blocks;
  int const max_n_upper_triangle_inds = score::common::checked_triangular_size(
      max_n_blocks, true, "fused LJ/LK-electrostatics block-pair dispatch");

  int constexpr n_output_scores = weighted ? 1 : 4;
  int const n_outputs = rotamer_pairs ? c.dispatch_indices.size(1) : n_poses;
  // One warp per block pair, four warps per CTA. FP32 pose forward targets six
  // resident CTAs (80 regs/thread); FP32 backward/rotamer targets five (96
  // regs); FP64 uses four resident CTAs (128 regs) to eliminate register spills
  // while keeping shared-memory occupancy balanced.
  LAUNCH_BOX_128_OCC_AS(pose_fwd_launch_t, 6);
  LAUNCH_BOX_128_OCC_AS(wide_launch_t, 5);
  LAUNCH_BOX_128_OCC_AS(f64_launch_t, 4);
  using f32_launch_t = std::conditional_t<
      require_gradient || rotamer_pairs,
      wide_launch_t,
      pose_fwd_launch_t>;
  using launch_t =
      std::conditional_t<(sizeof(Real) > 4), f64_launch_t, f32_launch_t>;
  using WG = common::WarpGroupConfig<D, launch_t>;
#ifdef __NVCC__
  typedef tmol::score::common::CtaReduceStorage<WG::lane_nt, Real> reduce_t;
#endif
  // CPU workgroup lanes run serially; one lane traverses each tile directly.
  constexpr int score_nt = D == tmol::Device::CPU ? 1 : WG::lane_nt;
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
                           candidate_capacity, c.ljlk.atom_types.size(1))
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
  struct LeftTile {
    int rot = -1;
    int connections = 0;
  };
  auto eval_pair = ([=] TMOL_DEVICE_FUNC(
                        int candidate,
                        auto pair_mode_tag,
                        int pair_shard = 0,
                        LeftTile* left = nullptr) {
    constexpr auto pair_mode = decltype(pair_mode_tag)::value;
    constexpr Cache* cache = nullptr;
#else
  auto eval_neighbor = ([&](int candidate, Cache* cache = nullptr) {
    constexpr auto pair_mode = common::TilePairMode::InterAndIntra;
    int const pair_shard = 0;
#endif
    Real derivative_scale = 1;
    if (require_gradient && rotamer_pairs) {
      derivative_scale = output_gradients[candidate];
      if (derivative_scale == 0) return;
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

    using AtomType = int32_t;
#ifdef __NVCC__
    constexpr int kActivePairBuf = 256;
#endif
    SHARED_MEMORY union shared_mem_union {
      shared_mem_union() {}
      struct {
        LJLKElecSharedData<Real, tile_size, max_n_conn, AtomType> data;
#ifdef __NVCC__
        unsigned short active_pairs[kActivePairBuf];
#endif
      } tile;
      CTA_REAL_REDUCE_T_VARIABLE;
    } shared_warps[WG::warps];
    auto& shared = shared_warps[WG::warp_id()];
    auto const lane = WG::lane();

    using Data = LJLKElecScoringData<Real, AtomType>;
    Data data{};
    tmol::portable::array<Real, n_output_scores> totals{};
    prepare_ljlk_elec_pair<DeviceOperations, D, score_nt>(
        c, pair, data, shared.tile.data, lane);
#ifndef __NVCC__
    if (use_cache && cache) {
      if (pair.block1 == pair.block2 || data.r1.n_atoms > tile_size
          || data.r2.n_atoms > tile_size)
        cache = nullptr;
      else
        cache->prepare(
            pair, c.rot_coords, data.r2.rot_coord_offset, data.r2.n_atoms);
    }
#endif
    auto load_tile = [&](int slot,
                         int start,
                         int count,
                         LJLKElecSingleResData<Real, AtomType>& res,
                         int const* conn_ats) {
      auto& sm = shared.tile.data;
      constexpr int nt_local = D == tmol::Device::CPU ? 1 : WG::lane_nt;
#ifdef __CUDA_ARCH__
      if constexpr (D == tmol::Device::CUDA && nt_local == tile_size) {
        load_ljlk_elec_tile_direct<DeviceOperations, D, nt_local, tile_size>(
            c,
            res.block_type,
            res.rot_coord_offset,
            res.n_conn,
            slot == 0 ? sm.coords1 : sm.coords2,
            slot == 0 ? sm.atom_types1 : sm.atom_types2,
            slot == 0 ? sm.charges1 : sm.charges2,
            slot == 0 ? sm.ljlk_path_dist1 : sm.ljlk_path_dist2,
            slot == 0 ? sm.elec_path_dist1 : sm.elec_path_dist2,
            conn_ats,
            start,
            count,
            lane);
        return;
      }
#endif
      (void)slot;
      (void)sm;
      load_ljlk_elec_tile<DeviceOperations, D, nt_local, tile_size>(
          c, res, conn_ats, start, count, lane);
    };

    auto eval_pairs = ([&](Data& data,
                           int start1,
                           int start2,
                           bool intra,
                           [[maybe_unused]] bool self_tile) {
      auto accumulate_totals = [&](PairScores const& scores) {
        if constexpr (compute_scores) {
          if constexpr (weighted) {
            totals[0] += c.score_weights[0] * scores[0]
                         + c.score_weights[1] * scores[1]
                         + c.score_weights[2] * scores[2]
                         + c.score_weights[3] * scores[3];
          } else {
#ifdef __CUDACC__
#pragma unroll
#endif
            for (int t = 0; t < totals.size(); ++t) totals[t] += scores[t];
          }
        }
      };
      // Capture before the CUDA-only constexpr branch (extended lambda).
      auto const& gradients = dV_dcoords;
      auto evaluate = ([&](int tid) {
        int const score_tid = tid + pair_shard * score_nt;
        int const score_stride = score_nt * pair_shards;
#ifdef __CUDA_ARCH__
        if constexpr (D == tmol::Device::CUDA && score_nt == tile_size) {
          int const n1 = min(int(tile_size), data.r1.n_atoms - start1);
          int const n2 = min(int(tile_size), data.r2.n_atoms - start2);
          if (n1 <= 0 || n2 <= 0) return;

          // Address shared memory directly from shared.tile.data so nvcc uses
          // 32-bit shared offsets instead of keeping 64-bit generic pointers
          // live in registers across the screening and evaluation loops.
          auto& sm = shared.tile.data;
          auto load_c2 = [&](int idx) {
            return self_tile ? coord_from_shared(sm.coords1, idx)
                             : coord_from_shared(sm.coords2, idx);
          };
          auto load_t2 = [&](int idx) {
            return self_tile ? sm.atom_types1[idx] : sm.atom_types2[idx];
          };
          auto load_q2 = [&](int idx) {
            return self_tile ? sm.charges1[idx] : sm.charges2[idx];
          };

          Real const lj_max = c.ljlk.global_params[0].max_dis;
          Real const el_max = c.elec.global_params[0].max_dis;
          Real const lj_cutoff2 = lj_max * lj_max;
          Real const elec_cutoff2 = el_max * el_max;
          Real const max_cutoff2 =
              lj_cutoff2 > elec_cutoff2 ? lj_cutoff2 : elec_cutoff2;

          struct SepData {
            int min_separation;
            struct {
              int n_conn;
            } r1, r2;
            unsigned char const* conn_seps;
          };
          SepData const sep_data{
              data.min_separation,
              {data.r1.n_conn},
              {data.r2.n_conn},
              sm.conn_seps};

          bool const diagonal = intra && self_tile;
          int const n_pairs = n1 * n2;
          int const stride = 32 * pair_shards;
          int base = pair_shard * 32;
          unsigned const lane_lt_mask = (1u << tid) - 1u;

          // Divide at the midpoint of each integer cell. For indices <= 1055
          // and 1 <= n2 <= 32, the quotient is at least 1/64 from either
          // integer boundary, well beyond reciprocal and multiply rounding.
          static_assert(tile_size <= 32);
          float const inv_cols = __frcp_rn(float(n2));
          while (base < n_pairs) {
            int count = 0;
            {
              int const step_row = int((float(stride) + 0.5f) * inv_cols);
              int const step_col = stride - step_row * n2;
              int const init_ind = base + tid;
              int atom1 = int((float(init_ind) + 0.5f) * inv_cols);
              int atom2 = init_ind - atom1 * n2;
              for (; base < n_pairs && count <= kActivePairBuf - 32;
                   base += stride) {
                bool hit = false;
                if (atom1 < n1 && (!diagonal || atom1 < atom2)) {
                  Real3 const delta =
                      coord_from_shared(sm.coords1, atom1) - load_c2(atom2);
                  hit = !(delta.squaredNorm() >= max_cutoff2);
                }
                unsigned const mask = __ballot_sync(0xffffffffu, hit);
                if (mask != 0u) {
                  if (hit) {
                    shared.tile
                        .active_pairs[count + __popc(mask & lane_lt_mask)] =
                        static_cast<unsigned short>(
                            (atom1 & 31) | ((atom2 & 31) << 5));
                  }
                  count += __popc(mask);
                }
                atom1 += step_row;
                atom2 += step_col;
                if (atom2 >= n2) {
                  atom2 -= n2;
                  ++atom1;
                }
              }
            }
            if (count > 0) {
              __syncwarp();
              for (int k = tid; k < count; k += 32) {
                unsigned short const pkt = shared.tile.active_pairs[k];
                int const atom1 = int(pkt & 31u);
                int const atom2 = int((pkt >> 5) & 31u);
                Real3 const delta =
                    coord_from_shared(sm.coords1, atom1) - load_c2(atom2);
                Real const dist2 = delta.squaredNorm();
                int lj_sep = 0;
                int const type1 = sm.atom_types1[atom1];
                int const type2 = load_t2(atom2);
                if (dist2 < lj_cutoff2 && type1 >= 0 && type2 >= 0) {
                  lj_sep =
                      intra
                          ? c.ljlk.paths[data.r1.block_type][start1 + atom1]
                                        [start2 + atom2]
                          : common::count_pair::interres_separation<tile_size>(
                                sep_data,
                                atom1,
                                atom2,
                                sm.ljlk_path_dist1,
                                self_tile ? sm.ljlk_path_dist1
                                          : sm.ljlk_path_dist2,
                                data.crossover_3full);
                }
                int elec_sep = 0;
                Real const q1 = sm.charges1[atom1];
                Real const q2 = load_q2(atom2);
                if (!(dist2 >= elec_cutoff2) && q1 * q2 != Real(0)) {
                  elec_sep =
                      intra
                          ? c.elec.intra_paths[data.r1.block_type]
                                              [start1 + atom1][start2 + atom2]
                          : common::count_pair::interres_separation<tile_size>(
                                sep_data,
                                atom1,
                                atom2,
                                sm.elec_path_dist1,
                                self_tile ? sm.elec_path_dist1
                                          : sm.elec_path_dist2,
                                data.crossover_3full);
                }
                if (lj_sep < 4 && elec_sep < 4) continue;

                Real const dist = tmol::portable::math::sqrt(dist2);
                auto scatter = [&](int channel, Real3 const& force) {
                  int const a1 = data.r1.rot_coord_offset + start1 + atom1;
                  int const a2 = data.r2.rot_coord_offset + start2 + atom2;
#pragma unroll
                  for (int axis = 0; axis < 3; ++axis) {
                    common::accumulate_grad<D, GradReal>::add(
                        gradients[channel][a1][axis], force[axis]);
                    common::accumulate_grad<D, GradReal>::add(
                        gradients[channel][a2][axis], -force[axis]);
                  }
                };
                [[maybe_unused]] Real radial_weighted = Real(0);

                if (lj_sep >= 4) {
                  auto const lj = LJLKPotential::
                      evaluate_with_dist2<require_gradient, Real>(
                          dist,
                          dist2,
                          lj_sep,
                          c.ljlk.type_params[type1],
                          c.ljlk.type_params[type2],
                          c.ljlk.global_params[0]);
                  if constexpr (compute_scores) {
                    if constexpr (weighted) {
                      totals[0] += c.score_weights[0] * lj.energy[0]
                                   + c.score_weights[1] * lj.energy[1]
                                   + c.score_weights[2] * lj.energy[2];
                    } else {
                      totals[0] += lj.energy[0];
                      totals[1] += lj.energy[1];
                      totals[2] += lj.energy[2];
                    }
                  }
                  if constexpr (require_gradient) {
                    if constexpr (weighted) {
                      radial_weighted +=
                          c.score_weights[0] * lj.derivative[0]
                          + c.score_weights[1] * lj.derivative[1]
                          + c.score_weights[2] * lj.derivative[2];
                    } else if (dist != Real(0)) {
                      auto const unit = delta / dist;
#pragma unroll
                      for (int t = 0; t < 3; ++t) {
                        Real const r = lj.derivative[t];
                        if (r == Real(0)) continue;
                        scatter(t, r * unit);
                      }
                    }
                  }
                }
                if (elec_sep >= 4) {
                  auto const el = score::elec::potentials::ElecPotential::
                      evaluate<require_gradient, Real>(
                          dist, elec_sep, q1, q2, c.elec.global_params[0]);
                  if constexpr (compute_scores) {
                    if constexpr (weighted) {
                      totals[0] += c.score_weights[3] * el.energy[0];
                    } else {
                      totals[3] += el.energy[0];
                    }
                  }
                  if constexpr (require_gradient) {
                    if constexpr (weighted) {
                      radial_weighted += c.score_weights[3] * el.derivative[0];
                    } else if (dist != Real(0) && el.derivative[0] != Real(0)) {
                      auto const force = el.derivative[0] * (delta / dist);
                      scatter(3, force);
                    }
                  }
                }
                if constexpr (require_gradient && weighted) {
                  if (dist != Real(0) && radial_weighted != Real(0)) {
                    auto const force =
                        (radial_weighted * derivative_scale) * (delta / dist);
                    scatter(0, force);
                  }
                }
              }
              if (base < n_pairs) __syncwarp();
            }
          }
          return;
        }
#endif
        Real const cutoff2 = ljlk_elec_cutoff2(data);
        auto pair_score = ([&](int pair_start1,
                               int pair_start2,
                               int atom1,
                               int atom2,
                               Data const& pair_data) {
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
          if (require_gradient) {
            common::add_pair_gradient<weighted, false, D, GradReal>(
                pair_data.r1.rot_coord_offset + pair_start1 + atom1,
                pair_data.r2.rot_coord_offset + pair_start2 + atom2,
                dist,
                delta,
                result.derivative,
                c.score_weights,
                gradients,
                derivative_scale);
          }
          if constexpr (compute_scores)
            return result.energy;
          else
            return PairScores{};
        });
        auto score = [&](int row, int col, int i, int j, Data const& tile) {
          if (use_cache && cache && cache->reuse[j]) return cache->scores[i][j];
          auto result = pair_score(row, col, i, j, tile);
          if (use_cache && cache) cache->scores[i][j] = result;
          return result;
        };
        auto const scores = common::evaluate_atom_pairs<tile_size, PairScores>(
            score_tid, score_stride, start1, start2, intra, data, score);
        accumulate_totals(scores);
      });
      DeviceOperations<D>::template for_each_in_workgroup<score_nt>(
          evaluate, lane);
    });

    // Single-call tile loop avoids duplicating the heavy eval_pairs body across
    // diagonal, off-diagonal intra, and inter tile paths.
    bool const intra = (pair_mode == common::TilePairMode::Intra)
                       || (pair_mode == common::TilePairMode::InterAndIntra
                           && pair.block1 == pair.block2);
    int const n1 = data.r1.n_atoms;
    int const n2 = data.r2.n_atoms;
#ifdef __NVCC__
    // Rotamer IDs index both coordinates and type. A distant partner can
    // suppress path loading, so check coverage before scoring a near partner.
    // The 32-lane shuffle reduction leaves the shared tile intact.
    bool reuse_left = false;
    if constexpr (rotamer_pairs && !require_gradient) {
      if (left) {
        reuse_left =
            left->rot == pair.rot1 && left->connections >= data.r1.n_conn;
        if (!reuse_left)
          *left = {n1 <= tile_size ? pair.rot1 : -1, data.r1.n_conn};
      }
    }
#endif
    for (int i = 0; i < n1; i += tile_size) {
      DeviceOperations<D>::synchronize_workgroup(lane);
#ifdef __NVCC__
      if (!reuse_left)
#endif
        load_tile(
            0,
            i,
            min(int(tile_size), n1 - i),
            data.r1,
            shared.tile.data.conn_ats1);
      for (int j = intra ? i : 0; j < n2; j += tile_size) {
        bool const self_tile = intra && j == i;
        if (self_tile) {
          DeviceOperations<D>::synchronize_workgroup(lane);
#ifndef __CUDA_ARCH__
          data.r2 = data.r1;
#endif
        } else {
          if (j != 0) DeviceOperations<D>::synchronize_workgroup(lane);
          load_tile(
              1,
              j,
              min(int(tile_size), n2 - j),
              data.r2,
              shared.tile.data.conn_ats2);
          DeviceOperations<D>::synchronize_workgroup(lane);
        }
        eval_pairs(data, i, j, intra, self_tile);
#ifndef __CUDA_ARCH__
        if (self_tile && j + tile_size < n2) {
          data.r2.coords = shared.tile.data.coords2;
          data.r2.atom_types = shared.tile.data.atom_types2;
          data.r2.charges = shared.tile.data.charges2;
          data.r2.ljlk_path_dist = shared.tile.data.ljlk_path_dist2;
          data.r2.elec_path_dist = shared.tile.data.elec_path_dist2;
        }
#endif
      }
    }
    DeviceOperations<D>::synchronize_workgroup(lane);
    if (compute_scores) {
      // Every lane participates. Only lane zero writes the reduced score.
      auto reduce = [&](int tid) {
        auto const values =
            common::reduce_pair_scores<DeviceOperations, D, score_nt>(
                totals, shared, lane);
        if (tid != 0) return;
        if (rotamer_pairs) {
          c.output[0][0][0][candidate] = values[0];
        } else {
          // Accumulate pose scores in double and round once at the end.
#ifdef __CUDACC__
#pragma unroll
#endif
          for (int t = 0; t < n_output_scores; ++t)
            accumulate<D, double>::add(
                pose_accum[t * n_outputs + pair.pose], double(values[t]));
        }
      };
      DeviceOperations<D>::template for_each_in_workgroup<score_nt>(
          reduce, lane);
    }
  });

#ifdef __NVCC__
  using PairMode = common::TilePairMode;
  auto eval_neighbor = ([=] TMOL_DEVICE_FUNC(int candidate) {
    eval_pair(
        candidate, std::integral_constant<PairMode, PairMode::InterAndIntra>{});
  });
  auto eval_intra = ([=] TMOL_DEVICE_FUNC(int candidate) {
    eval_pair(candidate, std::integral_constant<PairMode, PairMode::Intra>{});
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
      DeviceOperations<D>::template foreach_pose_warp_workgroup<launch_t>(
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
      DeviceOperations<D>::template foreach_warp_workgroup<launch_t>(
          mgr, n_outputs, eval_neighbor);
    } else {
      bool const wide = common::detail::multi_tile_rotamers(c);
      auto reuse = [=] TMOL_DEVICE_FUNC(int i) {
        auto const reach = max(
            c.ljlk.global_params[0].max_dis, c.elec.global_params[0].max_dis);
        auto changed = [&](int, int old, int now, int j) {
          return common::detail::same_xyz(
                     c.rot_coords[old + j], c.rot_coords[now + j])
                     ? -1
                     : j;
        };
        if (!common::detail::unchanged_interactions(c, i, reach, changed))
          return false;
        DeviceOperations<D>::template for_each_in_workgroup<score_nt>(
            [&](int tid) {
              if (!tid) c.output[0][0][0][i] = c.output[0][0][0][i - 1];
            });
        return true;
      };
#ifdef __NVCC__
      if (wide) {
        common::detail::launch_rotamer_pairs<DeviceOperations, D, launch_t>(
            mgr, n_outputs, wide, eval_neighbor, reuse);
      } else if (n_outputs) {
        constexpr int batch = 4;
        auto eval_row = [=] TMOL_DEVICE_FUNC(int group) {
          LeftTile left;
          int const begin = group * batch;
          int const end = begin + min(batch, n_outputs - begin);
#pragma unroll 1
          for (int i = begin; i < end; ++i)
            eval_pair(
                i,
                std::integral_constant<PairMode, PairMode::InterAndIntra>{},
                0,
                &left);
        };
        DeviceOperations<D>::template foreach_independent_warp_workgroup<
            launch_t>(mgr, (n_outputs - 1) / batch + 1, eval_row);
      }
#else
      DeviceOperations<D>::foreach_independent_range(
          n_outputs, [&](int begin, int end) {
            Cache cache;
            for (int i = begin; i < end; ++i)
              if (!wide || i == begin || !reuse(i)) eval_neighbor(i, &cache);
          });
#endif
    }
  } else {
    if (implicit_self_pairs) {
#ifdef __NVCC__
      DeviceOperations<D>::template foreach_pose_warp_workgroup<launch_t>(
          mgr, n_poses, 1, eval_intra);
#else
      DeviceOperations<D>::template foreach_pose_warp_workgroup<launch_t>(
          mgr, n_poses, 1, eval_neighbor);
#endif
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
