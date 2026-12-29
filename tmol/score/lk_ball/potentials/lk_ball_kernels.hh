#pragma once

// The pose and sparse launches share tile traversal and reductions. The
// context's output rank selects the destination at compile time.

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/count_pair.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/tile_atom_pair_evaluation.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/score/common/upper_triangle_indices.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/lk_ball/potentials/lk_ball.hh>
#include <tmol/score/lk_ball/potentials/lk_ball_ctx.hh>
// Scoped constants also work when all score headers share one translation unit.
#include <tmol/score/lk_ball/potentials/constants.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/metal_view.hh>

namespace tmol {
namespace score {
namespace lk_ball {
namespace potentials {

namespace common = tmol::score::common;
using tmol::portable::Vec;
using tmol::score::common::accumulate;
using tmol::score::common::WorkgroupLane;

// LK-ball also supports separate diagonal and off-diagonal launches.
template <common::TilePairMode Mode>
TMOL_HOST_DEVICE_FUNC common::tuple<int, int, int> lk_ball_pose_pair_indices(
    int cta, int max_n_blocks, int n_pairs_with_diagonal) {
  if constexpr (Mode == common::TilePairMode::Inter) {
    int const n_pairs = n_pairs_with_diagonal - max_n_blocks;
    auto pair = common::upper_triangle_inds_from_linear_index(
        cta % n_pairs, max_n_blocks);
    return common::make_tuple(
        cta / n_pairs, common::get<0>(pair), common::get<1>(pair));
  } else if constexpr (Mode == common::TilePairMode::Intra) {
    int const block = cta % max_n_blocks;
    return common::make_tuple(cta / max_n_blocks, block, block);
  } else {
    int const n_pairs = n_pairs_with_diagonal;
    auto pair = common::upper_triangle_inds_from_linear_index(
        cta % n_pairs, max_n_blocks + 1);
    return common::make_tuple(
        cta / n_pairs, common::get<0>(pair), common::get<1>(pair) - 1);
  }
}

// Reuse the two polar-first index rows across the directed pair loops.
template <typename Real>
struct LKBallTile {
  common::AtomPairTile<Real> atoms;
  unsigned char indices[2][lk_tile_size];
#ifdef __NVCC__
  static_assert(lk_max_n_water <= 8, "water_masks requires <= 8 water sites");
  unsigned char water_masks[lk_tile_size][2];
  static constexpr int kActivePairBuf = 128;
  unsigned short active_pairs[kActivePairBuf];
#endif
};

template <typename Real, class Launch>
using LKBallSharedMem =
    common::AtomPairSharedMem<Real, Launch, LKBallTile<Real>>;

namespace detail {

template <
    common::TilePairMode PairMode,
    common::TilePairMode IndexMode,
    typename Ctx>
TMOL_HOST_DEVICE_FUNC bool load_lk_ball_pair(
    TMOL_THREAD Ctx const& ctx, int cta, TMOL_THREAD common::BlockPair& pair) {
  if constexpr (Ctx::is_rotamer) {
    return pair.load_sparse(ctx, cta);
  } else {
    auto indices = lk_ball_pose_pair_indices<IndexMode>(
        cta, ctx.max_n_blocks, ctx.n_block_pairs);
    int const b1 = common::get<1>(indices);
    int const b2 = common::get<2>(indices);
    if constexpr (PairMode != IndexMode)
      if ((b1 == b2) == (PairMode == common::TilePairMode::Inter)) return false;
    return pair.load_pose(ctx, common::get<0>(indices), b1, b2);
  }
}

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    int nt,
    typename Real,
    typename Ctx,
    typename Shared>
TMOL_DEVICE_FUNC void prepare_lk_ball_pair(
    TMOL_THREAD Ctx const& ctx,
    TMOL_THREAD common::BlockPair const& pair,
    TMOL_THREAD LKBallScoringData<Real>& data,
    TMOL_SHARED_REF(Shared) shared,
    WorkgroupLane<Dev> lane) {
  common::count_pair::prepare<DeviceDispatch, Dev, nt>(
      ctx, pair, data, shared.m.atoms, lane);
#ifdef __CUDA_ARCH__
  if constexpr (Dev == tmol::Device::CUDA && nt == 32) {
    return;
  }
#endif
  data.global_params = ctx.global_params[0];
  data.r1.pose_coords = shared.m.atoms.coords1;
  data.r2.pose_coords = shared.m.atoms.coords2;
  data.r1.pol_occ_tile_inds = shared.m.indices[0];
  data.r2.pol_occ_tile_inds = shared.m.indices[1];
  data.r1.path_dist = shared.m.atoms.path_dist1;
  data.r2.path_dist = shared.m.atoms.path_dist2;
}

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    int nt,
    typename Real,
    typename Ctx>
TMOL_DEVICE_FUNC void load_lk_ball_tile(
    TMOL_THREAD Ctx const& ctx,
    int tile,
    int start,
    int count,
    TMOL_THREAD LKBallSingleResData<Real>& res,
    TMOL_SHARED_PTR(int const) conn_ats,
    WorkgroupLane<Dev> lane) {
  res.n_polars = ctx.block_type_tile_n_polar_atoms[res.block_type][tile];
  res.n_occluders = ctx.block_type_tile_n_occluder_atoms[res.block_type][tile];

  // The parameter table already has the tile layout.
  res.lk_ball_params =
      &ctx.block_type_tile_lk_ball_params[res.block_type][tile][0];

  res.pose_coords = common::load_tile_coords<DeviceDispatch, Dev, nt>(
      res.pose_coords,
      ctx.rot_coords,
      res.rot_coord_offset + start,
      count,
      lane);
  DeviceDispatch<Dev>::template copy_contiguous_data_and_cast<nt, 1>(
      res.pol_occ_tile_inds,
      &ctx.block_type_tile_pol_occ_inds[res.block_type][tile][0],
      res.n_occluders,
      lane);
  common::count_pair::load_paths<DeviceDispatch, Dev, nt, lk_tile_size>(
      ctx.block_type_path_distance, res, conn_ats, start, count, lane);
}

template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    int nt,
    common::TilePairMode PairMode,
    class Potential,
    bool Derivatives,
    bool AccumulateEnergy,
    typename Real,
    typename Ctx,
    typename Shared>
TMOL_DEVICE_FUNC void evaluate_lk_ball_tiles(
    TMOL_THREAD Ctx const& ctx,
    TMOL_THREAD common::BlockPair const& pair,
    TMOL_THREAD LKBallScoringData<Real>& data,
    TMOL_SHARED_REF(Shared) shared,
    tmol::portable::Vec<Real, 4> weights,
    WorkgroupLane<Dev> lane) {
  prepare_lk_ball_pair<DeviceDispatch, Dev, nt>(ctx, pair, data, shared, lane);
  auto load_tile = [&](int slot,
                       int tile,
                       int start,
                       int count,
                       TMOL_THREAD LKBallSingleResData<Real>& res,
                       TMOL_SHARED_PTR(int const) conn_ats) {
#ifdef __CUDA_ARCH__
    if constexpr (Dev == tmol::Device::CUDA && nt == 32) {
      res.n_polars = ctx.block_type_tile_n_polar_atoms[res.block_type][tile];
      res.n_occluders =
          ctx.block_type_tile_n_occluder_atoms[res.block_type][tile];
      Real* const coords_dst =
          slot == 0 ? shared.m.atoms.coords1 : shared.m.atoms.coords2;
      unsigned char* const inds_dst =
          slot == 0 ? shared.m.indices[0] : shared.m.indices[1];
      unsigned char* const pd_dst =
          slot == 0 ? shared.m.atoms.path_dist1 : shared.m.atoms.path_dist2;
      common::load_tile_coords<DeviceDispatch, Dev, nt>(
          coords_dst,
          ctx.rot_coords,
          res.rot_coord_offset + start,
          count,
          lane);
      DeviceDispatch<Dev>::template for_each_in_workgroup<nt>(
          [&](int tid) {
            if (tid >= res.n_occluders) return;
            int const atom =
                ctx.block_type_tile_pol_occ_inds[res.block_type][tile][tid];
            inds_dst[tid] = atom;
            if constexpr (!Derivatives) {
              // Only donor heavy atoms and acceptors occupy the polar prefix.
              unsigned mask = 0;
              if (tid < res.n_polars) {
                int const index = res.rot_coord_offset + start + atom;
#pragma unroll
                for (int w = 0; w < lk_max_n_water; ++w) {
                  if (!tmol::portable::math::isnan(
                          ctx.water_coords[index][w][0]))
                    mask |= 1u << w;
                }
              }
              shared.m.water_masks[tid][slot] = mask;
            }
          },
          lane);
      int const n_conn = res.n_conn;
      if (n_conn > 0) {
        int const bt = res.block_type;
        DeviceDispatch<Dev>::template for_each_in_workgroup<nt>(
            [&](int tid) {
              for (int i = tid; i < count; i += nt) {
                for (int j = 0; j < n_conn; ++j) {
                  pd_dst[j * lk_tile_size + i] =
                      ctx.block_type_path_distance[bt][conn_ats[j]][start + i];
                }
              }
            },
            lane);
      }
      return;
    }
#endif
    (void)slot;
    load_lk_ball_tile<DeviceDispatch, Dev, nt>(
        ctx, tile, start, count, res, conn_ats, lane);
  };

  auto evaluate = [&](TMOL_THREAD LKBallScoringData<Real>& tile,
                      int start1,
                      int start2,
                      bool intra,
                      bool self_tile) {
    bool const diagonal = intra && self_tile;
#ifdef __CUDA_ARCH__
    if constexpr (Dev == tmol::Device::CUDA && nt == 32) {
      int const n1_pol = tile.r1.n_polars;
      int const n2_occ = tile.r2.n_occluders;
      int const n2_pol = diagonal ? 0 : tile.r2.n_polars;
      int const n1_occ = tile.r1.n_occluders;
      int const n_first = n1_pol * n2_occ;
      int const n_total = n_first + n2_pol * n1_occ;
      if (n_total == 0) return;

      auto load_ind = [&](bool use_first, int idx) -> int {
        return (use_first || self_tile) ? shared.m.indices[0][idx]
                                        : shared.m.indices[1][idx];
      };
      auto load_xyz = [&](bool use_first, int idx) {
        return (use_first || self_tile)
                   ? common::coord_from_shared(shared.m.atoms.coords1, idx)
                   : common::coord_from_shared(shared.m.atoms.coords2, idx);
      };

      Real const reach = ctx.global_params[0].distance_threshold;
      Real const reach2 = reach * reach;
      constexpr int kBufCap = LKBallTile<Real>::kActivePairBuf;

      DeviceDispatch<Dev>::template for_each_in_workgroup<nt>(
          [&](int tid) {
            unsigned const lane_lt_mask = (1u << tid) - 1u;
            int base = 0;
            while (base < n_total) {
              int count = 0;
              for (; base < n_total && count <= kBufCap - 32; base += 32) {
                int const idx = base + tid;
                bool hit = false;
                unsigned short packed = 0;
                if (idx < n_total) {
                  bool const first = idx < n_first;
                  int const local = first ? idx : (idx - n_first);
                  int const n_occ = first ? n2_occ : n1_occ;
                  int const i = local / n_occ;
                  int const j = local - i * n_occ;
                  if (!(diagonal && i == j)) {
                    int const p = load_ind(first, i);
                    int const o = load_ind(!first, j);
                    auto const polar_xyz = load_xyz(first, p);
                    auto const occluder_xyz = load_xyz(!first, o);
                    if (!((polar_xyz - occluder_xyz).squaredNorm() >= reach2)) {
                      int const pol_start = first ? start1 : start2;
                      int const occ_start = first ? start2 : start1;
                      int const pol_bt =
                          first ? tile.r1.block_type : tile.r2.block_type;
                      int separation;
                      if (intra) {
                        separation =
                            ctx.block_type_path_distance[pol_bt][pol_start + p]
                                                        [occ_start + o];
                      } else {
                        struct SepData {
                          int min_separation;
                          struct {
                            int n_conn;
                          } r1, r2;
                          unsigned char const* conn_seps;
                        };
                        SepData const sep_data{
                            tile.min_separation,
                            {tile.r1.n_conn},
                            {tile.r2.n_conn},
                            shared.m.atoms.conn_seps};
                        separation = common::count_pair::interres_separation<
                            lk_tile_size>(
                            sep_data,
                            first ? p : o,
                            first ? o : p,
                            shared.m.atoms.path_dist1,
                            self_tile ? shared.m.atoms.path_dist1
                                      : shared.m.atoms.path_dist2,
                            false);
                      }
                      if (separation > 3) {
                        hit = true;
                        packed = static_cast<unsigned short>(
                            (i & 31) | ((j & 31) << 5) | (first ? (1 << 10) : 0)
                            | ((separation == 4) ? (1 << 11) : 0));
                      }
                    }
                  }
                }
                unsigned const mask = __ballot_sync(0xffffffffu, hit);
                if (mask != 0u) {
                  if (hit) {
                    shared.m.active_pairs[count + __popc(mask & lane_lt_mask)] =
                        packed;
                  }
                  count += __popc(mask);
                }
              }
              if (count > 0) {
                __syncwarp();
                for (int k = tid; k < count; k += 32) {
                  unsigned short const pkt = shared.m.active_pairs[k];
                  int const i = int(pkt & 31u);
                  int const j = int((pkt >> 5) & 31u);
                  bool const first = ((pkt >> 10) & 1u) != 0u;
                  int const separation = ((pkt >> 11) & 1u) ? 4 : 5;
                  int const p = load_ind(first, i);
                  int const o = load_ind(!first, j);
                  int const pol_start = first ? start1 : start2;
                  int const occ_start = first ? start2 : start1;
                  int const pol_bt =
                      first ? tile.r1.block_type : tile.r2.block_type;
                  int const occ_bt =
                      first ? tile.r2.block_type : tile.r1.block_type;
                  int const pol_atom = (first ? tile.r1.rot_coord_offset
                                              : tile.r2.rot_coord_offset)
                                       + pol_start + p;
                  int const occ_atom = (first ? tile.r2.rot_coord_offset
                                              : tile.r1.rot_coord_offset)
                                       + occ_start + o;
                  auto const polar_xyz = load_xyz(first, p);
                  auto const occluder_xyz = load_xyz(!first, o);
                  auto const polar_params =
                      ctx.block_type_tile_lk_ball_params[pol_bt]
                                                        [pol_start
                                                         / lk_tile_size][i];
                  auto const occluder_params =
                      ctx.block_type_tile_lk_ball_params[occ_bt]
                                                        [occ_start
                                                         / lk_tile_size][j];
                  int pol_mask = -1, occ_mask = -1;
                  if constexpr (!Derivatives) {
                    pol_mask = shared.m.water_masks[i][!first && !self_tile];
                    occ_mask = shared.m.water_masks[j][first && !self_tile];
                  }
                  auto const value = lk_ball_atom_pair_direct<
                      Potential,
                      lk_max_n_water,
                      Dev,
                      Derivatives>(
                      ctx,
                      polar_xyz,
                      occluder_xyz,
                      pol_atom,
                      occ_atom,
                      polar_params,
                      occluder_params,
                      ctx.global_params[0],
                      separation,
                      weights,
                      pol_mask,
                      occ_mask);
                  if constexpr (!Derivatives)
                    tile.add(value);
                  else if constexpr (AccumulateEnergy)
                    tile.totals[w_lk_ball] += value;
                }
                if (base < n_total) __syncwarp();
              }
            }
          },
          lane);
      return;
    }
#endif
    auto score = [&](bool first, int i, int j) {
      if (diagonal && i == j) return;
      using Residue =
          common::PairInput<TMOL_THREAD LKBallSingleResData<Real> const&>;
      Residue pol = first ? tile.r1 : tile.r2;
      Residue occ = first ? tile.r2 : tile.r1;
      int const p = pol.pol_occ_tile_inds[i];
      int const o = occ.pol_occ_tile_inds[j];
      int const pol_start = first ? start1 : start2;
      int const occ_start = first ? start2 : start1;
      int const separation =
          intra ? ctx.block_type_path_distance[pol.block_type][pol_start + p]
                                              [occ_start + o]
                : common::count_pair::interres_separation<lk_tile_size>(
                      tile, first ? p : o, first ? o : p);
      auto const value =
          lk_ball_atom_pair<Potential, lk_max_n_water, Dev, Derivatives>(
              ctx,
              i,
              j,
              p,
              o,
              pol,
              occ,
              tile.global_params,
              separation,
              pol_start,
              occ_start,
              weights);
      if constexpr (!Derivatives)
        tile.add(value);
      else if constexpr (AccumulateEnergy)
        tile.totals[w_lk_ball] += value;
    };
    DeviceDispatch<Dev>::template for_each_in_workgroup<nt>(
        [&](int tid) {
          common::for_each_directed_pair<nt>(
              tid,
              tile.r1.n_polars,
              tile.r1.n_occluders,
              diagonal ? 0 : tile.r2.n_polars,
              tile.r2.n_occluders,
              score);
        },
        lane);
  };
  // Single-call tile loop keeps one copy of the heavy pair evaluator per kernel
  // instead of triplicating across diagonal, off-diagonal intra, and inter.
  bool const intra = (PairMode == common::TilePairMode::Intra)
                     || (PairMode == common::TilePairMode::InterAndIntra
                         && pair.block1 == pair.block2);
  int const n1 = data.r1.n_atoms;
  int const n2 = data.r2.n_atoms;
  for (int i = 0; i < n1; i += lk_tile_size) {
    DeviceDispatch<Dev>::synchronize_workgroup(lane);
    load_tile(
        0,
        i / lk_tile_size,
        i,
        min(int(lk_tile_size), n1 - i),
        data.r1,
        shared.m.atoms.conn_ats1);
    for (int j = intra ? i : 0; j < n2; j += lk_tile_size) {
      bool const self_tile = intra && j == i;
      if (self_tile) {
        DeviceDispatch<Dev>::synchronize_workgroup(lane);
#ifdef __CUDA_ARCH__
        data.r2.n_polars = data.r1.n_polars;
        data.r2.n_occluders = data.r1.n_occluders;
#else
        data.r2 = data.r1;
#endif
      } else {
        if (j != 0) DeviceDispatch<Dev>::synchronize_workgroup(lane);
        load_tile(
            1,
            j / lk_tile_size,
            j,
            min(int(lk_tile_size), n2 - j),
            data.r2,
            shared.m.atoms.conn_ats2);
        DeviceDispatch<Dev>::synchronize_workgroup(lane);
      }
      evaluate(data, i, j, intra, self_tile);
#ifndef __CUDA_ARCH__
      if (self_tile && j + lk_tile_size < n2) {
        data.r2.pose_coords = shared.m.atoms.coords2;
        data.r2.pol_occ_tile_inds = shared.m.indices[1];
        data.r2.path_dist = shared.m.atoms.path_dist2;
      }
#endif
    }
  }
  DeviceDispatch<Dev>::synchronize_workgroup(lane);
}

}  // namespace detail

// Split launches can visit off-diagonal pairs using the full triangle's
// indices. Pose and rotamer scoring share the same traversal.
template <
    class Potential,
    bool Backward,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    bool AccumulateEnergy = false,
    common::TilePairMode PairMode = common::TilePairMode::InterAndIntra,
    common::TilePairMode IndexMode = PairMode,
    typename Ctx,
    typename Shared>
TMOL_HOST_DEVICE_FUNC void evaluate_lk_ball_block(
    TMOL_THREAD Ctx const& ctx,
    TMOL_SHARED_REF(Shared) shared,
    int cta,
    WorkgroupLane<Dev> lane = {}) {
  using Real = typename Ctx::Scalar;
  constexpr int nt = Shared::nt;
  common::BlockPair pair;
  if (!detail::load_lk_ball_pair<PairMode, IndexMode>(ctx, cta, pair)) return;

  tmol::portable::Vec<Real, n_lk_ball_score_types> weights{};
  if constexpr (Backward) {
    // Sparse weights are bound as [term, pair, 1, 1] without copying.
    int const index = Ctx::is_rotamer ? cta : pair.pose;
    bool const blocks = !Ctx::is_rotamer && ctx.block_pair_scoring;
    int const b1 = blocks ? pair.block1 : 0;
    int const b2 = blocks ? pair.block2 : 0;
    for (int i = 0; i < n_lk_ball_score_types; ++i)
      weights[i] = ctx.dTdV[i][index][b1][b2];
    if (weights.isZero()) return;
  }

  LKBallScoringData<Real> data{};
  detail::evaluate_lk_ball_tiles<
      DeviceDispatch,
      Dev,
      nt,
      PairMode,
      Potential,
      Backward,
      AccumulateEnergy>(ctx, pair, data, shared, weights, lane);

  if constexpr (!Backward) {
    auto reduce_energies = [&](int tid) {
      auto const totals = common::reduce_pair_scores<DeviceDispatch, Dev, nt>(
          data.totals, shared, lane);
      if (tid != 0) return;
      int const p = pair.pose;
      for (int term = 0; term < n_lk_ball_score_types; ++term) {
        if constexpr (Ctx::is_rotamer) {
          if (ctx.output_block_pair_energies)
            ctx.output[term][cta] = totals[term];
          else
            accumulate<Dev, typename Ctx::Energy>::add(
                ctx.output[term][p], totals[term]);
        } else if (ctx.output_block_pair_energies) {
          ctx.output[term][p][pair.block1][pair.block2] = totals[term];
        } else {
          accumulate<Dev, typename Ctx::Energy>::add(
              ctx.output[term][p][0][0], totals[term]);
        }
      }
    };
    DeviceDispatch<Dev>::template for_each_in_workgroup<nt>(
        reduce_energies, lane);
  } else if constexpr (AccumulateEnergy) {
    auto reduce_energy = [&](int tid) {
      Real cta_total = DeviceDispatch<Dev>::template reduce_in_workgroup<nt>(
          data.totals[w_lk_ball], shared, tmol::portable::plus_t<Real>(), lane);
      if (tid == 0 && cta_total != Real(0)) {
        accumulate<Dev, typename Ctx::Energy>::add(
            ctx.output[0][pair.pose][0][0], typename Ctx::Energy(cta_total));
      }
    };
    DeviceDispatch<Dev>::template for_each_in_workgroup<nt>(
        reduce_energy, lane);
  }
}

}  // namespace potentials
}  // namespace lk_ball
}  // namespace score
}  // namespace tmol
