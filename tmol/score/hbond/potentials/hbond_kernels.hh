#pragma once

// CPU, CUDA and Metal share the directed donor/acceptor traversal.

#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/reduce_ops.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/count_pair.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/hbond/potentials/hbond.hh>
#include <tmol/score/hbond/potentials/hbond_ctx.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/metal_view.hh>

namespace tmol {
namespace score {
namespace hbond {
namespace potentials {

using common::PairEvaluationMode;
using common::WorkgroupLane;

namespace detail {
// Only close H-A contacts need bond paths. Read those paths directly instead
// of staging all connection pairs and both full coordinate tiles per warp.
template <typename Ctx>
TMOL_DEVICE_FUNC bool excluded_contact(
    TMOL_THREAD Ctx const& ctx,
    TMOL_THREAD common::BlockPair const& p,
    int atom1,
    int atom2) {
  auto const row = ctx.pose_stack_near_blocks[p.pose][p.block1];
  int const slot = common::count_pair::near_block_slot(row, p.block2);
  if (row[slot][1] >= 5) return false;
  auto const between =
      ctx.pose_stack_inter_block_bondsep[p.pose][p.block1][slot];
  for (int i = 0; i < ctx.block_type_n_interblock_bonds[p.type1]; ++i) {
    int const c1 = ctx.block_type_atoms_forming_chemical_bonds[p.type1][i];
    int const left = ctx.block_type_path_distance[p.type1][c1][atom1];
    for (int j = 0; j < ctx.block_type_n_interblock_bonds[p.type2]; ++j) {
      int const c2 = ctx.block_type_atoms_forming_chemical_bonds[p.type2][j];
      if (left + between[i][j]
              + ctx.block_type_path_distance[p.type2][c2][atom2]
          < 5)
        return true;
    }
  }
  return false;
}
}  // namespace detail

// Whole poses and sparse rotamers use the same traversal and reduction order.
template <
    class Score,
    PairEvaluationMode Mode,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    typename Ctx,
    typename Shared>
TMOL_DEVICE_FUNC void hbond_evaluate_pair(
    TMOL_THREAD Ctx const& ctx,
    TMOL_SHARED_REF(Shared) shared,
    int cta,
    WorkgroupLane<Dev> lane = {}) {
  using Real = typename Ctx::Scalar;
  constexpr int nt = Shared::nt;
  constexpr int tile_size = common::atom_pair_tile_size;
  common::BlockPair pair;
  tmol::portable::array<Real, 1> weights{};
  if (!pair.load<Mode>(ctx, cta, weights)) return;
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
    if (!contact_possible) {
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

  bool const intra = pair.block1 == pair.block2;
  Real local_total = 0;
  int const offset1 = ctx.rot_coord_offset[pair.rot1];
  int const offset2 = ctx.rot_coord_offset[pair.rot2];
  int const n1 = ctx.block_type_n_atoms[pair.type1];
  int const n2 = ctx.block_type_n_atoms[pair.type2];
  for (int i = 0; i * tile_size < n1; ++i) {
    int const dh = ctx.block_type_tile_n_donH[pair.type1][i];
    int const acc = ctx.block_type_tile_n_acc[pair.type1][i];
    if (!dh && !acc) continue;
    for (int j = intra ? i : 0; j * tile_size < n2; ++j) {
      int const dh2 =
          intra && i == j ? 0 : ctx.block_type_tile_n_donH[pair.type2][j];
      int const acc2 = ctx.block_type_tile_n_acc[pair.type2][j];
      DeviceDispatch<Dev>::template for_each_in_workgroup<nt>(
          [&](int tid) {
            // Retain each lane's original summation order across both
            // rectangles.
            int const forward = dh * acc2;
            for (int k = tid; k < forward + dh2 * acc; k += nt) {
              bool const first = k < forward;
              int const index = first ? k : k - forward;
              int const nacc = first ? acc2 : acc;
              int const donor = index / nacc, acceptor = index % nacc;
              int const dt = first ? pair.type1 : pair.type2,
                        at = first ? pair.type2 : pair.type1;
              int const d = first ? i : j, a = first ? j : i;
              int const h =
                  d * tile_size + ctx.block_type_tile_donH_inds[dt][d][donor];
              int const x =
                  a * tile_size + ctx.block_type_tile_acc_inds[at][a][acceptor];
              int const hydrogen = (first ? offset1 : offset2) + h;
              int const acceptor_atom = (first ? offset2 : offset1) + x;
              auto const H = ctx.rot_coords[hydrogen];
              auto const A = ctx.rot_coords[acceptor_atom];
              if (!detail::within_hbond_cutoff(
                      H, A, ctx.global_params[0].max_ha_dis))
                continue;
              if (intra && ctx.block_type_path_distance[dt][h][x] < 5) continue;
              if (!intra
                  && detail::excluded_contact(
                      ctx, pair, first ? h : x, first ? x : h))
                continue;
              local_total += detail::score_hbond<Score, Mode, Dev>(
                  ctx,
                  hydrogen,
                  acceptor_atom,
                  H,
                  A,
                  ctx.block_type_tile_donor_type[dt][d][donor],
                  ctx.block_type_tile_acceptor_type[at][a][acceptor],
                  weights[0]);
            }
          },
          lane);
    }
  }

  if constexpr (Mode != PairEvaluationMode::Backward) {
    auto reduce = [&](int tid) {
      Real const total = DeviceDispatch<Dev>::template reduce_in_workgroup<nt>(
          local_total, shared, tmol::portable::plus_t<Real>(), lane);
      if (tid != 0) return;
      if constexpr (Ctx::is_rotamer) {
        ctx.output[0][cta] = total;
      } else {
        int const pose = pair.pose;
        if (ctx.output_block_pair_energies) {
          ctx.output[0][pose][pair.block1][pair.block2] = total;
        } else {
          using Energy = typename Ctx::Energy;
          common::accumulate<Dev, Energy>::add(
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
