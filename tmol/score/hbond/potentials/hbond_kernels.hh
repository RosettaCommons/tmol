#pragma once

// CPU, CUDA and Metal share the hydrogen-bond tile callbacks. The caller
// supplies view-backed state and allocates the workgroup's shared storage.

#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/reduce_ops.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/count_pair.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/tile_atom_pair_evaluation.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/hbond/potentials/hbond.hh>
#include <tmol/score/hbond/potentials/hbond_ctx.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/metal_view.hh>

namespace tmol {
namespace score {
namespace hbond {
namespace potentials {

enum : int {
  MAX_N_CONN = common::atom_pair_max_connections,
  TILE_SIZE = common::atom_pair_tile_size
};

using tmol::portable::Vec;
using tmol::score::common::accumulate;

using common::PairEvaluationMode;
using common::TilePairMode;

namespace detail {
#ifdef __CUDACC__
// A single warp can reject separated residues before loading connectivity,
// atom parameters and derivative data.
template <typename Ctx>
TMOL_DEVICE_FUNC bool has_hbond_contact(
    Ctx const& ctx, common::BlockPair const& p) {
  if (p.block1 == p.block2) return true;
  for (int i = 0; i * TILE_SIZE < ctx.block_type_n_atoms[p.type1]; ++i) {
    int const dh = ctx.block_type_tile_n_donH[p.type1][i];
    int const acc = ctx.block_type_tile_n_acc[p.type1][i];
    if (!dh && !acc) continue;
    for (int j = 0; j * TILE_SIZE < ctx.block_type_n_atoms[p.type2]; ++j) {
      bool contact = false;
      common::for_each_directed_pair<TILE_SIZE>(
          int(threadIdx.x & 31u),
          dh,
          acc,
          ctx.block_type_tile_n_donH[p.type2][j],
          ctx.block_type_tile_n_acc[p.type2][j],
          [&](bool first, int donor, int acceptor) {
            int const d = first ? i : j, a = first ? j : i;
            int const h =
                ctx.rot_coord_offset[first ? p.rot1 : p.rot2] + d * TILE_SIZE
                + ctx.block_type_tile_donH_inds[first ? p.type1 : p.type2][d]
                                               [donor];
            int const x =
                ctx.rot_coord_offset[first ? p.rot2 : p.rot1] + a * TILE_SIZE
                + ctx.block_type_tile_acc_inds[first ? p.type2 : p.type1][a]
                                              [acceptor];
            contact |= within_hbond_cutoff(
                ctx.rot_coords[h],
                ctx.rot_coords[x],
                ctx.global_params[0].max_ha_dis);
          });
      if (__any_sync(0xffffffff, contact)) return true;
    }
  }
  return false;
}
#endif
}  // namespace detail

// Whole poses and sparse rotamers use the same traversal and reduction order.
template <
    class Score,
    PairEvaluationMode Mode,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    TilePairMode PairMode = TilePairMode::InterAndIntra,
    typename Ctx,
    typename Shared>
TMOL_HOST_DEVICE_FUNC void hbond_evaluate_pair(
    TMOL_THREAD Ctx const& ctx,
    TMOL_SHARED_REF(Shared) shared,
    int cta,
    WorkgroupLane<Dev> lane = {}) {
  using Real = typename Ctx::Scalar;
  constexpr int nt = Shared::nt;
  common::BlockPair pair;
  tmol::portable::array<Real, 1> weights{};
  if constexpr (PairMode == TilePairMode::Intra) {
    int const block = cta % ctx.max_n_blocks;
    if (!pair.load_pose(ctx, cta / ctx.max_n_blocks, block, block)) return;
  } else {
    if (!pair.load<Mode>(ctx, cta, weights)) return;
    if constexpr (PairMode == TilePairMode::Inter) {
      if (pair.block1 == pair.block2) return;
    }
#ifdef __CUDACC__
    if constexpr (Dev == Device::CUDA) {
      static_assert(nt == 32);
      bool contact_possible = true;
      if (ctx.block_bounds != nullptr && pair.block1 != pair.block2) {
        Real const raw_max_ha = ctx.global_params[0].max_ha_dis;
        Real const max_ha = raw_max_ha < Real(0) ? -raw_max_ha : raw_max_ha;
        const Real* const b1 =
            ctx.block_bounds
            + (int64_t(pair.pose) * ctx.max_n_blocks + pair.block1) * 10;
        const Real* const b2 =
            ctx.block_bounds
            + (int64_t(pair.pose) * ctx.max_n_blocks + pair.block2) * 10;
        Real const dx = b1[0] - b2[0];
        Real const dy = b1[1] - b2[1];
        Real const dz = b1[2] - b2[2];
        Real const sr = b1[3] + b2[3] + max_ha;
        if (dx * dx + dy * dy + dz * dz >= sr * sr) {
          contact_possible = false;
        } else {
          Real const xa = b1[4] - b2[7], xb = b2[4] - b1[7];
          Real const gx = xa > Real(0) ? xa : (xb > Real(0) ? xb : Real(0));
          Real const ya = b1[5] - b2[8], yb = b2[5] - b1[8];
          Real const gy = ya > Real(0) ? ya : (yb > Real(0) ? yb : Real(0));
          Real const za = b1[6] - b2[9], zb = b2[6] - b1[9];
          Real const gz = za > Real(0) ? za : (zb > Real(0) ? zb : Real(0));
          if (gx * gx + gy * gy + gz * gz >= max_ha * max_ha)
            contact_possible = false;
        }
      }
      if (!contact_possible || !detail::has_hbond_contact(ctx, pair)) {
        if constexpr (Mode != PairEvaluationMode::Backward) {
          if ((threadIdx.x & 31u) == 0) {
            if constexpr (Ctx::is_rotamer)
              ctx.output[0][cta] = Real(0);
            else if (ctx.output_block_pair_energies)
              ctx.output[0][pair.pose][pair.block1][pair.block2] = Real(0);
          }
        }
        return;
      }
    }
#endif
  }

  HBondScoringData<Real> data{};
  common::count_pair::prepare<DeviceDispatch, Dev, nt>(
      ctx, pair, data, shared.m, lane);
  data.global_params = ctx.global_params[0];
  data.r1.coords = shared.m.coords1;
  data.r2.coords = shared.m.coords2;
  data.r1.path_dist = shared.m.path_dist1;
  data.r2.path_dist = shared.m.path_dist2;

  auto load_tile = [&](int tile,
                       int start,
                       int count,
                       TMOL_THREAD HBondSingleResData<Real>& res,
                       TMOL_SHARED_PTR(int const) conn_ats) {
    res.n_donH = ctx.block_type_tile_n_donH[res.block_type][tile];
    res.n_acc = ctx.block_type_tile_n_acc[res.block_type][tile];

    res.coords = common::load_tile_coords<DeviceDispatch, Dev, nt>(
        res.coords, ctx.rot_coords, res.rot_coord_offset + start, count, lane);
    // The indices and types are contiguous, immutable block-type rows.
    res.donH_tile_inds =
        &ctx.block_type_tile_donH_inds[res.block_type][tile][0];
    res.acc_tile_inds = &ctx.block_type_tile_acc_inds[res.block_type][tile][0];
    res.donH_type = &ctx.block_type_tile_donor_type[res.block_type][tile][0];
    res.acc_type = &ctx.block_type_tile_acceptor_type[res.block_type][tile][0];
    common::count_pair::load_paths<DeviceDispatch, Dev, nt, TILE_SIZE>(
        ctx.block_type_path_distance, res, conn_ats, start, count, lane);
  };

  auto evaluate = [&](TMOL_THREAD HBondScoringData<Real>& tile,
                      int start1,
                      int start2,
                      bool intra) {
    detail::eval_hbond_tile<Score, Mode, DeviceDispatch, Dev, nt, TILE_SIZE>(
        ctx, tile, start1, start2, intra, weights[0], lane);
  };
  common::tile_evaluate_rot_pair<DeviceDispatch, Dev, TILE_SIZE, PairMode>(
      pair, data, shared.m, load_tile, evaluate, lane);

  if constexpr (Mode != PairEvaluationMode::Backward) {
    auto reduce = [&](int tid) {
      Real const total = DeviceDispatch<Dev>::template reduce_in_workgroup<nt>(
          data.total_hbond, shared, tmol::portable::plus_t<Real>(), lane);
      if (tid != 0) return;
      if constexpr (Ctx::is_rotamer) {
        ctx.output[0][cta] = total;
      } else {
        int const pose = pair.pose;
        if (ctx.output_block_pair_energies) {
          ctx.output[0][pose][pair.block1][pair.block2] = total;
        } else {
          using Energy = typename Ctx::Energy;
          accumulate<Dev, Energy>::add(
              ctx.output[0][pose][0][0],
              Energy(total) * detail::hbond_score_weight<Energy>(ctx));
        }
      }
    };
    DeviceDispatch<Dev>::template for_each_in_workgroup<nt>(reduce, lane);
  }
}

#ifdef __CUDACC__
// Energy-only sparse rotamer scoring on CUDA uses one thread per rotamer pair
// with zero shared memory and lazy bond-separation lookup on cutoff hits.
template <class Score, typename Ctx>
TMOL_DEVICE_FUNC void hbond_evaluate_rotamer_energy(Ctx const& ctx, int cta) {
  using Real = typename Ctx::Scalar;
  common::BlockPair pair;
  if (!pair.load_sparse(ctx, cta)) return;

  Real const max_ha_dis = ctx.global_params[0].max_ha_dis;
  Real const max_ha_dis_sq = max_ha_dis * max_ha_dis;
  bool const intra = pair.block1 == pair.block2;

  if (!intra && ctx.block_bounds != nullptr) {
    Real const max_ha = max_ha_dis < Real(0) ? -max_ha_dis : max_ha_dis;
    const Real* const b1 =
        ctx.block_bounds
        + (int64_t(pair.pose) * ctx.max_n_blocks + pair.block1) * 10;
    const Real* const b2 =
        ctx.block_bounds
        + (int64_t(pair.pose) * ctx.max_n_blocks + pair.block2) * 10;
    Real const dx = b1[0] - b2[0];
    Real const dy = b1[1] - b2[1];
    Real const dz = b1[2] - b2[2];
    Real const sr = b1[3] + b2[3] + max_ha;
    if (dx * dx + dy * dy + dz * dz >= sr * sr) {
      ctx.output[0][cta] = Real(0);
      return;
    }
    Real const xa = b1[4] - b2[7], xb = b2[4] - b1[7];
    Real const gx = xa > Real(0) ? xa : (xb > Real(0) ? xb : Real(0));
    Real const ya = b1[5] - b2[8], yb = b2[5] - b1[8];
    Real const gy = ya > Real(0) ? ya : (yb > Real(0) ? yb : Real(0));
    Real const za = b1[6] - b2[9], zb = b2[6] - b1[9];
    Real const gz = za > Real(0) ? za : (zb > Real(0) ? zb : Real(0));
    if (gx * gx + gy * gy + gz * gz >= max_ha * max_ha) {
      ctx.output[0][cta] = Real(0);
      return;
    }
  }

  int const off1 = ctx.rot_coord_offset[pair.rot1];
  int const off2 = ctx.rot_coord_offset[pair.rot2];
  int const n_atoms1 = ctx.block_type_n_atoms[pair.type1];
  Real total = Real(0);

  if (intra) {
    for (int ti = 0, s1 = 0; s1 < n_atoms1; ++ti, s1 += TILE_SIZE) {
      int const dh1 = ctx.block_type_tile_n_donH[pair.type1][ti];
      int const ac1 = ctx.block_type_tile_n_acc[pair.type1][ti];
      if (!dh1 && !ac1) continue;
      for (int tj = ti, s2 = s1; s2 < n_atoms1; ++tj, s2 += TILE_SIZE) {
        int const ac2 = ctx.block_type_tile_n_acc[pair.type1][tj];
        if (dh1 && ac2) {
          for (int d = 0; d < dh1; ++d) {
            int const h_atom =
                s1 + ctx.block_type_tile_donH_inds[pair.type1][ti][d];
            auto const H = ctx.rot_coords[off1 + h_atom];
            int const d_type =
                ctx.block_type_tile_donor_type[pair.type1][ti][d];
            for (int a = 0; a < ac2; ++a) {
              int const a_atom =
                  s2 + ctx.block_type_tile_acc_inds[pair.type1][tj][a];
              auto const A = ctx.rot_coords[off2 + a_atom];
              if (!((H - A).squaredNorm() < max_ha_dis_sq)) continue;
              if (ctx.block_type_path_distance[pair.type1][h_atom][a_atom] < 5)
                continue;
              auto const params = ctx.global_params[0];
              total += detail::
                  score_hbond<Score, PairEvaluationMode::Energy, Device::CUDA>(
                      ctx,
                      params,
                      off1 + h_atom,
                      off2 + a_atom,
                      H,
                      A,
                      d_type,
                      ctx.block_type_tile_acceptor_type[pair.type1][tj][a],
                      Real(0));
            }
          }
        }
        if (tj > ti && ac1) {
          int const dh2 = ctx.block_type_tile_n_donH[pair.type1][tj];
          if (dh2) {
            for (int d = 0; d < dh2; ++d) {
              int const h_atom =
                  s2 + ctx.block_type_tile_donH_inds[pair.type1][tj][d];
              auto const H = ctx.rot_coords[off2 + h_atom];
              int const d_type =
                  ctx.block_type_tile_donor_type[pair.type1][tj][d];
              for (int a = 0; a < ac1; ++a) {
                int const a_atom =
                    s1 + ctx.block_type_tile_acc_inds[pair.type1][ti][a];
                auto const A = ctx.rot_coords[off1 + a_atom];
                if (!((H - A).squaredNorm() < max_ha_dis_sq)) continue;
                if (ctx.block_type_path_distance[pair.type1][h_atom][a_atom]
                    < 5)
                  continue;
                auto const params = ctx.global_params[0];
                total += detail::score_hbond<
                    Score,
                    PairEvaluationMode::Energy,
                    Device::CUDA>(
                    ctx,
                    params,
                    off2 + h_atom,
                    off1 + a_atom,
                    H,
                    A,
                    d_type,
                    ctx.block_type_tile_acceptor_type[pair.type1][ti][a],
                    Real(0));
              }
            }
          }
        }
      }
    }
    ctx.output[0][cta] = total;
    return;
  }

  int const n_atoms2 = ctx.block_type_n_atoms[pair.type2];
  bool sep_loaded = false;
  int near_slot = 0;
  int min_sep = common::count_pair::max_important_bond_separation + 1;
  int n_conn1 = 0, n_conn2 = 0;

  auto interres_allowed = [&](int atom1, int atom2) -> bool {
    if (!sep_loaded) {
      sep_loaded = true;
      auto const row = ctx.pose_stack_near_blocks[pair.pose][pair.block1];
      near_slot = common::count_pair::near_block_slot(row, pair.block2);
      min_sep = row[near_slot][1];
      if (min_sep <= common::count_pair::max_important_bond_separation) {
        n_conn1 = ctx.block_type_n_interblock_bonds[pair.type1];
        n_conn2 = ctx.block_type_n_interblock_bonds[pair.type2];
      }
    }
    if (min_sep > common::count_pair::max_important_bond_separation)
      return true;
    int sep = common::count_pair::max_important_bond_separation + 1;
    for (int ci = 0; ci < n_conn1; ++ci) {
      int const c1 =
          ctx.block_type_atoms_forming_chemical_bonds[pair.type1][ci];
      int const left = ctx.block_type_path_distance[pair.type1][c1][atom1];
      for (int cj = 0; cj < n_conn2; ++cj) {
        int const c2 =
            ctx.block_type_atoms_forming_chemical_bonds[pair.type2][cj];
        int const between =
            ctx.pose_stack_inter_block_bondsep[pair.pose][pair.block1]
                                              [near_slot][ci][cj];
        int const length =
            left + between
            + ctx.block_type_path_distance[pair.type2][c2][atom2];
        if (length < sep) sep = length;
      }
    }
    return sep >= 5;
  };

  for (int ti = 0, s1 = 0; s1 < n_atoms1; ++ti, s1 += TILE_SIZE) {
    int const dh1 = ctx.block_type_tile_n_donH[pair.type1][ti];
    int const ac1 = ctx.block_type_tile_n_acc[pair.type1][ti];
    if (!dh1 && !ac1) continue;
    for (int tj = 0, s2 = 0; s2 < n_atoms2; ++tj, s2 += TILE_SIZE) {
      int const ac2 = ctx.block_type_tile_n_acc[pair.type2][tj];
      if (dh1 && ac2) {
        for (int d = 0; d < dh1; ++d) {
          int const h_atom =
              s1 + ctx.block_type_tile_donH_inds[pair.type1][ti][d];
          auto const H = ctx.rot_coords[off1 + h_atom];
          for (int a = 0; a < ac2; ++a) {
            int const a_atom =
                s2 + ctx.block_type_tile_acc_inds[pair.type2][tj][a];
            auto const A = ctx.rot_coords[off2 + a_atom];
            if (!((H - A).squaredNorm() < max_ha_dis_sq)) continue;
            if (!interres_allowed(h_atom, a_atom)) continue;
            auto const params = ctx.global_params[0];
            total += detail::
                score_hbond<Score, PairEvaluationMode::Energy, Device::CUDA>(
                    ctx,
                    params,
                    off1 + h_atom,
                    off2 + a_atom,
                    H,
                    A,
                    ctx.block_type_tile_donor_type[pair.type1][ti][d],
                    ctx.block_type_tile_acceptor_type[pair.type2][tj][a],
                    Real(0));
          }
        }
      }
      int const dh2 = ctx.block_type_tile_n_donH[pair.type2][tj];
      if (dh2 && ac1) {
        for (int d = 0; d < dh2; ++d) {
          int const h_atom =
              s2 + ctx.block_type_tile_donH_inds[pair.type2][tj][d];
          auto const H = ctx.rot_coords[off2 + h_atom];
          for (int a = 0; a < ac1; ++a) {
            int const a_atom =
                s1 + ctx.block_type_tile_acc_inds[pair.type1][ti][a];
            auto const A = ctx.rot_coords[off1 + a_atom];
            if (!((H - A).squaredNorm() < max_ha_dis_sq)) continue;
            if (!interres_allowed(a_atom, h_atom)) continue;
            auto const params = ctx.global_params[0];
            total += detail::
                score_hbond<Score, PairEvaluationMode::Energy, Device::CUDA>(
                    ctx,
                    params,
                    off2 + h_atom,
                    off1 + a_atom,
                    H,
                    A,
                    ctx.block_type_tile_donor_type[pair.type2][tj][d],
                    ctx.block_type_tile_acceptor_type[pair.type1][ti][a],
                    Real(0));
          }
        }
      }
    }
  }
  ctx.output[0][cta] = total;
}
#endif

}  // namespace potentials
}  // namespace hbond
}  // namespace score
}  // namespace tmol
