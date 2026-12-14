#pragma once

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/count_pair.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/tile_atom_pair_evaluation.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/ljlk/potentials/ljlk.hh>
#include <tmol/score/ljlk/potentials/ljlk_ctx.hh>
#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/metal_view.hh>

namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {

enum { ljlk_tile_size = 32, ljlk_max_n_conn = 12 };

using tmol::score::common::PairEvaluationMode;
using tmol::score::common::WorkgroupLane;

// Metal requires the caller to declare threadgroup storage at kernel scope.
template <typename Real, int TILE, int MAX_CONN, typename launch_t>
union LJLKSharedMem {
  CTA_REAL_REDUCE_T_TYPEDEF;

#if !TMOL_PORTABLE_METAL
  LJLKSharedMem() {}
#endif
  LJLKBlockPairSharedData<Real, TILE, MAX_CONN> m;
  CTA_REAL_REDUCE_T_VARIABLE;
};

template <
    PairEvaluationMode Mode,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Ctx,
    typename Shared,
    typename PoseAccum>
TMOL_HOST_DEVICE_FUNC void ljlk_evaluate_pair(
    TMOL_THREAD Ctx const& ctx,
    TMOL_SHARED_REF(Shared) shared,
    int cta,
    PoseAccum cpu_pose_accum,
    WorkgroupLane<D> lane = {},
    int pair_shard = 0,
    int pair_shards = 1) {
  using Real = typename Ctx::Scalar;
  using Int = typename Ctx::Index;
  constexpr int nt = Shared::nt;
  constexpr int max_important_bond_separation = 4;
  common::BlockPair pair;
  tmol::portable::array<Real, 3> weights{};
  if (!pair.load<Mode>(ctx, cta, weights)) return;

  // Keep the per-atom closure independent of the full launch context.
  auto const type_params = ctx.type_params;
  auto const coordinate_derivatives = ctx.dV_dcoords;
  // Backward accumulates one weighted gradient lane. Resolve its subview
  // once per pair workgroup, not once for every atom pair.
  auto weighted_derivatives = decltype(ctx.dV_dcoords[0]){};
  if constexpr (Mode == PairEvaluationMode::Backward)
    weighted_derivatives = ctx.dV_dcoords[0];
  auto atom_pair_ljlk_fn =
      [=] TMOL_DEVICE_FUNC(
          int atom_tile_ind1,
          int atom_tile_ind2,
          int start_atom1,
          int start_atom2,
          TMOL_THREAD LJLKScoringData<Real> const& score_dat,
          int cp_separation) {
        (void)type_params;
        (void)coordinate_derivatives;
        (void)weights;
        (void)weighted_derivatives;
        if constexpr (Mode == PairEvaluationMode::Backward) {
          ljlk_atom_derivs<Real, D, typename Ctx::GradientReal>(
              atom_tile_ind1,
              atom_tile_ind2,
              start_atom1,
              start_atom2,
              score_dat,
              cp_separation,
              weights[0],
              weights[1],
              weights[2],
              weighted_derivatives,
              type_params);
          return tmol::portable::array<Real, 3>{0, 0, 0};
        } else if constexpr (Mode == PairEvaluationMode::EnergyAndDerivatives) {
          return ljlk_atom_energy_and_derivs_full<
              Real,
              D,
              typename Ctx::GradientReal>(
              atom_tile_ind1,
              atom_tile_ind2,
              start_atom1,
              start_atom2,
              score_dat,
              cp_separation,
              coordinate_derivatives,
              type_params);
        } else {
          return ljlk_atom_energy<Real, D>(
              atom_tile_ind1,
              atom_tile_ind2,
              score_dat,
              cp_separation,
              type_params);
        }
      };

  auto score_inter_ljlk_atom_pair = [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
                                        int start_atom1,
                                        int start_atom2,
                                        int atom_tile_ind1,
                                        int atom_tile_ind2,
                                        TMOL_THREAD LJLKScoringData<Real> const&
                                            inter_dat) {
    int separation = interres_count_pair_separation<ljlk_tile_size>(
        inter_dat,
        atom_tile_ind1,
        atom_tile_ind2,
        ctx.block_type_all_atoms_ligand_typed[inter_dat.r1.block_type]
            && ctx.block_type_all_atoms_ligand_typed[inter_dat.r2.block_type]);
    return atom_pair_ljlk_fn(
        atom_tile_ind1,
        atom_tile_ind2,
        start_atom1,
        start_atom2,
        inter_dat,
        separation);
  };

  auto score_intra_ljlk_atom_pair =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          int start_atom1,
          int start_atom2,
          int atom_tile_ind1,
          int atom_tile_ind2,
          TMOL_THREAD LJLKScoringData<Real> const& intra_dat) {
        int const atom_ind1 = start_atom1 + atom_tile_ind1;
        int const atom_ind2 = start_atom2 + atom_tile_ind2;
        int const separation =
            ctx.block_type_path_distance[intra_dat.r1.block_type][atom_ind1]
                                        [atom_ind2];
        return atom_pair_ljlk_fn(
            atom_tile_ind1,
            atom_tile_ind2,
            start_atom1,
            start_atom2,
            intra_dat,
            separation);
      };

  auto load_tile_invariant_interres_data = [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
                                               int pose_ind,
                                               int rot_ind1,
                                               int rot_ind2,
                                               int block_ind1,
                                               int block_ind2,
                                               int block_type1,
                                               int block_type2,
                                               int n_atoms1,
                                               int n_atoms2,
                                               TMOL_THREAD LJLKScoringData<
                                                   Real>& inter_dat,
                                               TMOL_SHARED_REF(Shared) shared) {
    ljlk_load_tile_invariant_interres_data<DeviceDispatch, D, nt, Int, Real>(
        ctx.rot_coord_offset,
        ctx.pose_stack_near_blocks,
        ctx.block_type_n_interblock_bonds,
        ctx.block_type_atoms_forming_chemical_bonds,
        ctx.pose_stack_inter_block_bondsep,
        ctx.global_params,
        max_important_bond_separation,
        pose_ind,
        rot_ind1,
        rot_ind2,
        block_ind1,
        block_ind2,
        block_type1,
        block_type2,
        n_atoms1,
        n_atoms2,
        inter_dat,
        shared.m,
        lane);
  };

  auto load_interres1_tile_data_to_shared =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          int tile_ind,
          int start_atom1,
          int n_atoms_to_load1,
          TMOL_THREAD LJLKScoringData<Real>& inter_dat,
          TMOL_SHARED_REF(Shared) shared) {
        ljlk_load_interres1_tile_data_to_shared<
            DeviceDispatch,
            D,
            nt,
            ljlk_tile_size,
            ljlk_max_n_conn,
            Real,
            Int>(
            ctx.rot_coords,
            ctx.block_type_atom_types,
            ctx.type_params,
            ctx.block_type_path_distance,
            tile_ind,
            start_atom1,
            n_atoms_to_load1,
            inter_dat,
            shared.m,
            lane);
      };

  auto load_interres2_tile_data_to_shared =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          int tile_ind,
          int start_atom2,
          int n_atoms_to_load2,
          TMOL_THREAD LJLKScoringData<Real>& inter_dat,
          TMOL_SHARED_REF(Shared) shared) {
        ljlk_load_interres2_tile_data_to_shared<
            DeviceDispatch,
            D,
            nt,
            ljlk_tile_size,
            ljlk_max_n_conn,
            Real,
            Int>(
            ctx.rot_coords,
            ctx.block_type_atom_types,
            ctx.type_params,
            ctx.block_type_path_distance,
            tile_ind,
            start_atom2,
            n_atoms_to_load2,
            inter_dat,
            shared.m,
            lane);
      };

  auto load_interres_data_from_shared =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          int,
          int,
          TMOL_SHARED_REF(Shared),
          TMOL_THREAD LJLKScoringData<Real>&) {};

  auto eval_interres_atom_pair_scores =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          TMOL_THREAD LJLKScoringData<Real>& inter_dat,
          int start_atom1,
          int start_atom2) {
        auto eval_scores_for_atom_pairs = [&](int tid) {
          auto LJLK = common::InterResBlockEvaluation<
              LJLKScoringData,
              AllAtomPairSelector,
              D,
              ljlk_tile_size,
              nt,
              3,
              Real,
              Int>::
              eval_interres_atom_pair(
                  tid + pair_shard * nt,
                  start_atom1,
                  start_atom2,
                  score_inter_ljlk_atom_pair,
                  inter_dat,
                  nt * pair_shards);
          inter_dat.total_ljatr += tmol::portable::get<0>(LJLK);
          inter_dat.total_ljrep += tmol::portable::get<1>(LJLK);
          inter_dat.total_lk += tmol::portable::get<2>(LJLK);
        };
        DeviceDispatch<D>::template for_each_in_workgroup<nt>(
            eval_scores_for_atom_pairs, lane);
      };

  auto load_tile_invariant_intrares_data = [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
                                               int pose_ind,
                                               int rot_ind1,
                                               int block_ind1,
                                               int block_type1,
                                               int n_atoms1,
                                               TMOL_THREAD LJLKScoringData<
                                                   Real>& intra_dat,
                                               TMOL_SHARED_REF(Shared) shared) {
    ljlk_load_tile_invariant_intrares_data<DeviceDispatch, D, nt, Int, Real>(
        ctx.rot_coord_offset,
        ctx.global_params,
        max_important_bond_separation,
        pose_ind,
        rot_ind1,
        block_ind1,
        block_type1,
        n_atoms1,
        intra_dat,
        shared.m,
        lane);
  };

  auto load_intrares1_tile_data_to_shared =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          int tile_ind,
          int start_atom1,
          int n_atoms_to_load1,
          TMOL_THREAD LJLKScoringData<Real>& intra_dat,
          TMOL_SHARED_REF(Shared) shared) {
        ljlk_load_intrares1_tile_data_to_shared<
            DeviceDispatch,
            D,
            nt,
            ljlk_tile_size,
            ljlk_max_n_conn,
            Real,
            Int>(
            ctx.rot_coords,
            ctx.block_type_atom_types,
            ctx.type_params,
            tile_ind,
            start_atom1,
            n_atoms_to_load1,
            intra_dat,
            shared.m,
            lane);
      };

  auto load_intrares2_tile_data_to_shared =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          int tile_ind,
          int start_atom2,
          int n_atoms_to_load2,
          TMOL_THREAD LJLKScoringData<Real>& intra_dat,
          TMOL_SHARED_REF(Shared) shared) {
        ljlk_load_intrares2_tile_data_to_shared<
            DeviceDispatch,
            D,
            nt,
            ljlk_tile_size,
            ljlk_max_n_conn,
            Real,
            Int>(
            ctx.rot_coords,
            ctx.block_type_atom_types,
            ctx.type_params,
            tile_ind,
            start_atom2,
            n_atoms_to_load2,
            intra_dat,
            shared.m,
            lane);
      };

  auto load_intrares_data_from_shared =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          int tile_ind1,
          int tile_ind2,
          TMOL_SHARED_REF(Shared) shared,
          TMOL_THREAD LJLKScoringData<Real>& intra_dat) {
        ljlk_load_intrares_data_from_shared(
            tile_ind1, tile_ind2, shared.m, intra_dat);
      };

  auto eval_intrares_atom_pair_scores =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          TMOL_THREAD LJLKScoringData<Real>& intra_dat,
          int start_atom1,
          int start_atom2) {
        auto eval_scores_for_atom_pairs = [&](int tid) {
          auto LJLK = common::IntraResBlockEvaluation<
              LJLKScoringData,
              AllAtomPairSelector,
              D,
              ljlk_tile_size,
              nt,
              3,
              Real,
              Int>::
              eval_intrares_atom_pairs(
                  tid + pair_shard * nt,
                  start_atom1,
                  start_atom2,
                  score_intra_ljlk_atom_pair,
                  intra_dat,
                  nt * pair_shards);
          intra_dat.total_ljatr += tmol::portable::get<0>(LJLK);
          intra_dat.total_ljrep += tmol::portable::get<1>(LJLK);
          intra_dat.total_lk += tmol::portable::get<2>(LJLK);
        };
        DeviceDispatch<D>::template for_each_in_workgroup<nt>(
            eval_scores_for_atom_pairs, lane);
      };

  auto store_calculated_energies = [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
                                       TMOL_THREAD LJLKScoringData<Real>&
                                           score_dat,
                                       TMOL_SHARED_REF(Shared) storage) {
    // NVCC needs captures outside constexpr branches.
    (void)ctx;
    (void)cta;
    (void)lane;
    (void)cpu_pose_accum;
    if constexpr (Mode != PairEvaluationMode::Backward) {
      auto reduce_energies = [&](int tid) {
        (void)ctx;
        (void)cta;
        (void)cpu_pose_accum;
        auto reduce = [&](Real value) {
          return DeviceDispatch<D>::template reduce_in_workgroup<nt>(
              value, storage, tmol::portable::plus_t<Real>(), lane);
        };
        Real const totals[] = {
            reduce(score_dat.total_ljatr),
            reduce(score_dat.total_ljrep),
            reduce(score_dat.total_lk)};
        if (tid != 0) return;
        for (int term = 0; term < 3; ++term) {
          if constexpr (Ctx::is_rotamer) {
            ctx.output[term][cta] = totals[term];
          } else {
            int const p = score_dat.pose_ind;
            if (ctx.output_block_pair_energies) {
              ctx.output[term][p][score_dat.block_ind1][score_dat.block_ind2] =
                  totals[term];
            } else if constexpr (D == tmol::Device::CPU) {
              cpu_pose_accum[3 * p + term] += totals[term];
            } else {
              accumulate<D, Real>::add(ctx.output[term][p][0][0], totals[term]);
            }
          }
        }
      };
      DeviceDispatch<D>::template for_each_in_workgroup<nt>(
          reduce_energies, lane);
    }
  };

  common::tile_evaluate_rot_pair<
      DeviceDispatch,
      D,
      LJLKScoringData<Real>,
      LJLKScoringData<Real>,
      Real,
      ljlk_tile_size>(
      shared,
      pair.pose,
      pair.rot1,
      pair.rot2,
      pair.block1,
      pair.block2,
      pair.type1,
      pair.type2,
      ctx.block_type_n_atoms[pair.type1],
      ctx.block_type_n_atoms[pair.type2],
      load_tile_invariant_interres_data,
      load_interres1_tile_data_to_shared,
      load_interres2_tile_data_to_shared,
      load_interres_data_from_shared,
      eval_interres_atom_pair_scores,
      store_calculated_energies,
      load_tile_invariant_intrares_data,
      load_intrares1_tile_data_to_shared,
      load_intrares2_tile_data_to_shared,
      load_intrares_data_from_shared,
      eval_intrares_atom_pair_scores,
      store_calculated_energies,
      lane);
}

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
