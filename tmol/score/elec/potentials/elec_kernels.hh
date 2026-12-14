#pragma once

#include <tmol/utility/portable/array.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/count_pair.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/geom.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/tile_atom_pair_evaluation.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/elec/potentials/elec.hh>
#include <tmol/score/elec/potentials/elec_ctx.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/metal_view.hh>

namespace tmol {
namespace score {
namespace elec {
namespace potentials {
enum { elec_tile_size = 32, elec_max_n_conn = 12 };

using tmol::score::common::PairEvaluationMode;
using tmol::score::common::WorkgroupLane;

// Metal requires the caller to declare threadgroup storage at kernel scope.
template <typename Real, int TILE, int MAX_CONN, typename launch_t>
union ElecSharedMem {
  CTA_REAL_REDUCE_T_TYPEDEF;

#if !TMOL_PORTABLE_METAL
  // Metal does not allow dynamic initialization of threadgroup storage.
  ElecSharedMem() {}
#endif
  ElecBlockPairSharedData<Real, TILE, MAX_CONN> m;
  CTA_REAL_REDUCE_T_VARIABLE;
};

template <
    PairEvaluationMode Mode,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Ctx,
    typename Shared>
TMOL_HOST_DEVICE_FUNC void elec_evaluate_pair(
    TMOL_THREAD Ctx const& ctx,
    TMOL_SHARED_REF(Shared) shared,
    int cta,
    WorkgroupLane<D> lane = {},
    int pair_shard = 0,
    int pair_shards = 1) {
  using Real = typename Ctx::Scalar;
  using Int = typename Ctx::Index;
  constexpr int nt = Shared::nt;
  constexpr int max_important_bond_separation = 4;
  common::BlockPair pair;
  tmol::portable::array<Real, 1> weights{};
  if (!pair.load<Mode>(ctx, cta, weights)) return;

  using Derivatives = decltype(ctx.dV_dcoords);
  auto const coordinate_derivatives = ctx.dV_dcoords;
  auto elec_atom_energy_and_derivs =
      [=] TMOL_DEVICE_FUNC(
          int atom_tile_ind1,
          int atom_tile_ind2,
          int start_atom1,
          int start_atom2,
          TMOL_THREAD ElecScoringData<Real> const& score_dat,
          int cp_separation) {
        // NVCC needs captures outside constexpr branches.
        (void)coordinate_derivatives;
        (void)weights;
        if constexpr (Mode == PairEvaluationMode::Backward) {
          elec_atom_derivs<Real, D, Derivatives, typename Ctx::GradientReal>(
              atom_tile_ind1,
              atom_tile_ind2,
              start_atom1,
              start_atom2,
              score_dat,
              cp_separation,
              weights[0],
              coordinate_derivatives);
          return Real(0);
        } else if constexpr (Mode == PairEvaluationMode::EnergyAndDerivatives) {
          return elec_atom_energy_and_derivs_full<Real, D>(
              atom_tile_ind1,
              atom_tile_ind2,
              start_atom1,
              start_atom2,
              score_dat,
              cp_separation,
              coordinate_derivatives);
        } else {
          return elec_atom_energy(
              atom_tile_ind1, atom_tile_ind2, score_dat, cp_separation);
        }
      };

  auto score_inter_elec_atom_pair =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          int start_atom1,
          int start_atom2,
          int atom_tile_ind1,
          int atom_tile_ind2,
          TMOL_THREAD ElecScoringData<Real> const& inter_dat)
      -> tmol::portable::array<Real, 1> {
    int separation = interres_count_pair_separation<elec_tile_size>(
        inter_dat,
        atom_tile_ind1,
        atom_tile_ind2,
        ctx.block_type_all_atoms_ligand_typed[inter_dat.r1.block_type]
            && ctx.block_type_all_atoms_ligand_typed[inter_dat.r2.block_type]);
    Real elec = elec_atom_energy_and_derivs(
        atom_tile_ind1,
        atom_tile_ind2,
        start_atom1,
        start_atom2,
        inter_dat,
        separation);
    return {elec};
  };

  auto score_intra_elec_atom_pair =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          int start_atom1,
          int start_atom2,
          int atom_tile_ind1,
          int atom_tile_ind2,
          TMOL_THREAD ElecScoringData<Real> const& intra_dat)
      -> tmol::portable::array<Real, 1> {
    int const atom_ind1 = start_atom1 + atom_tile_ind1;
    int const atom_ind2 = start_atom2 + atom_tile_ind2;
    int const separation =
        ctx.block_type_intra_repr_path_distance[intra_dat.r1.block_type]
                                               [atom_ind1][atom_ind2];
    Real elec = elec_atom_energy_and_derivs(
        atom_tile_ind1,
        atom_tile_ind2,
        start_atom1,
        start_atom2,
        intra_dat,
        separation);
    return {elec};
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
                                               TMOL_THREAD ElecScoringData<
                                                   Real>& inter_dat,
                                               TMOL_SHARED_REF(Shared) shared) {
    elec_load_tile_invariant_interres_data<DeviceDispatch, D, nt, Int, Real>(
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
          TMOL_THREAD ElecScoringData<Real>& inter_dat,
          TMOL_SHARED_REF(Shared) shared) {
        elec_load_interres1_tile_data_to_shared<
            DeviceDispatch,
            D,
            nt,
            elec_tile_size,
            elec_max_n_conn,
            Real,
            Int>(
            ctx.rot_coords,
            ctx.block_type_partial_charge,
            ctx.block_type_inter_repr_path_distance,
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
          TMOL_THREAD ElecScoringData<Real>& inter_dat,
          TMOL_SHARED_REF(Shared) shared) {
        elec_load_interres2_tile_data_to_shared<
            DeviceDispatch,
            D,
            nt,
            elec_tile_size,
            elec_max_n_conn,
            Real,
            Int>(
            ctx.rot_coords,
            ctx.block_type_partial_charge,
            ctx.block_type_inter_repr_path_distance,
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
          TMOL_THREAD ElecScoringData<Real>&) {};

  auto eval_interres_atom_pair_scores =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          TMOL_THREAD ElecScoringData<Real>& inter_dat,
          int start_atom1,
          int start_atom2) {
        auto eval_scores_for_atom_pairs = [&](int tid) {
          auto elecE = common::InterResBlockEvaluation<
              ElecScoringData,
              AllAtomPairSelector,
              D,
              elec_tile_size,
              nt,
              1,
              Real,
              Int>::
              eval_interres_atom_pair(
                  tid + pair_shard * nt,
                  start_atom1,
                  start_atom2,
                  score_inter_elec_atom_pair,
                  inter_dat,
                  nt * pair_shards);
          inter_dat.total_elec += tmol::portable::get<0>(elecE);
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
                                               TMOL_THREAD ElecScoringData<
                                                   Real>& intra_dat,
                                               TMOL_SHARED_REF(Shared) shared) {
    elec_load_tile_invariant_intrares_data<DeviceDispatch, D, nt, Int, Real>(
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
          TMOL_THREAD ElecScoringData<Real>& intra_dat,
          TMOL_SHARED_REF(Shared) shared) {
        elec_load_intrares1_tile_data_to_shared<
            DeviceDispatch,
            D,
            nt,
            elec_tile_size,
            elec_max_n_conn,
            Real>(
            ctx.rot_coords,
            ctx.block_type_partial_charge,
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
          TMOL_THREAD ElecScoringData<Real>& intra_dat,
          TMOL_SHARED_REF(Shared) shared) {
        elec_load_intrares2_tile_data_to_shared<
            DeviceDispatch,
            D,
            nt,
            elec_tile_size,
            elec_max_n_conn,
            Real>(
            ctx.rot_coords,
            ctx.block_type_partial_charge,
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
          TMOL_THREAD ElecScoringData<Real>& intra_dat) {
        elec_load_intrares_data_from_shared(
            tile_ind1, tile_ind2, shared.m, intra_dat);
      };

  auto eval_intrares_atom_pair_scores =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          TMOL_THREAD ElecScoringData<Real>& intra_dat,
          int start_atom1,
          int start_atom2) {
        auto eval_scores_for_atom_pairs = [&](int tid) {
          auto elecE = common::IntraResBlockEvaluation<
              ElecScoringData,
              AllAtomPairSelector,
              D,
              elec_tile_size,
              nt,
              1,
              Real,
              Int>::
              eval_intrares_atom_pairs(
                  tid + pair_shard * nt,
                  start_atom1,
                  start_atom2,
                  score_intra_elec_atom_pair,
                  intra_dat,
                  nt * pair_shards);
          intra_dat.total_elec += tmol::portable::get<0>(elecE);
        };
        DeviceDispatch<D>::template for_each_in_workgroup<nt>(
            eval_scores_for_atom_pairs, lane);
      };

  auto store_calculated_energies =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          TMOL_THREAD ElecScoringData<Real>& score_dat,
          TMOL_SHARED_REF(Shared) storage) {
        // NVCC needs captures outside constexpr branches.
        (void)ctx;
        (void)cta;
        (void)lane;
        if constexpr (Mode != PairEvaluationMode::Backward) {
          auto reduce_energies = [&](int tid) {
            (void)ctx;
            (void)cta;
            Real const total =
                DeviceDispatch<D>::template reduce_in_workgroup<nt>(
                    score_dat.total_elec,
                    storage,
                    tmol::portable::plus_t<Real>(),
                    lane);
            if (tid != 0) return;
            if constexpr (Ctx::is_rotamer) {
              ctx.output[0][cta] = total;
            } else if (ctx.output_block_pair_energies) {
              ctx.output[0][score_dat.pose_ind][score_dat.block_ind1]
                        [score_dat.block_ind2] = total;
            } else {
              accumulate<D, Real>::add(
                  ctx.output[0][score_dat.pose_ind][0][0], total);
            }
          };
          DeviceDispatch<D>::template for_each_in_workgroup<nt>(
              reduce_energies, lane);
        }
      };

  common::tile_evaluate_rot_pair<
      DeviceDispatch,
      D,
      ElecScoringData<Real>,
      ElecScoringData<Real>,
      Real,
      elec_tile_size>(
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
}  // namespace elec
}  // namespace score
}  // namespace tmol
