#pragma once

#include <cassert>
#include <type_traits>

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/geom.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/uaid_util.hh>
#include <tmol/score/dunbrack/potentials/potentials.hh>
#include <tmol/score/unresolved_atom_types.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>

namespace tmol::score::dunbrack::potentials {

using tmol::portable::Vec;

namespace detail {

// Output layout is the only difference between dense pose/block scores and
// sparse rotamer entries. Preserve per-entry accumulation order in both modes.
template <Device D, size_t Rank, typename EnergyReal, typename Real>
TMOL_HOST_DEVICE_FUNC void emit_dunbrack_energy(
    TView<EnergyReal, Rank, D> V,
    int term,
    int pose,
    int block,
    int rotamer,
    bool block_pairs,
    Real value) {
  if constexpr (Rank == 2) {
    common::accumulate<D, EnergyReal>::add(
        V[term][block_pairs ? rotamer : pose], value);
  } else {
    if (block_pairs)
      V[term][pose][block][block] = value;
    else
      common::accumulate<D, EnergyReal>::add(V[term][pose][0][0], value);
  }
}

// Evaluate each derivative (including its score weight) in Real, then widen
// only its accumulation. CUDA float callers cast the completed sum once.
template <Device D, typename GradReal, typename Real>
TMOL_HOST_DEVICE_FUNC void emit_dunbrack_derivative(
    Vec<GradReal, 3>& target, Vec<Real, 3> value) {
  for (int axis = 0; axis < 3; ++axis)
    common::accumulate<D, GradReal>::add(target[axis], GradReal(value[axis]));
}

// Backward reads the diagonal of the dense block matrix or one weight
// per sparse entry. In fused forward the three weights share an output.
template <bool Backward, typename Real, typename Energy, size_t Rank, Device D>
TMOL_DEVICE_FUNC Vec<Real, 3> dunbrack_weights(
    TView<Energy, Rank, D> const& values,
    TView<Real, 1, D> const& weights,
    bool fused,
    int pose,
    int block,
    int rotamer) {
  Vec<Real, 3> result;
#pragma unroll
  for (int term = 0; term < 3; ++term) {
    if constexpr (!Backward)
      result[term] = fused ? weights[term] : Real(1);
    else if constexpr (Rank == 2)
      result[term] = values[term][rotamer];
    else
      result[term] = values[term][pose][block][block];
  }
  return result;
}

}  // namespace detail

// One thread handles one block or sparse rotamer. Each active thread
// initializes its own scratch before use. Only accumulated energies and
// gradients need to start at zero. Backward reads values without writing.
template <
    bool Backward,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Real,
    typename Int,
    typename SizeInt = int64_t,
    size_t OutRank = 4,
    typename EnergyReal = Real,
    typename GradReal = Real>
void dunbrack_pose(
    ContextManager& mgr,
    TView<Vec<Real, 3>, 1, D> rot_coords,
    TView<Int, 1, D> rot_coord_offset,
    TView<Int, 2, D> first_rot_for_block,
    TView<Int, 2, D> first_rot_block_type,
    TView<Vec<Int, 2>, 3, D> pose_stack_inter_block_connections,
    TView<Int, 3, D> block_type_atom_downstream_of_conn,
    TView<Real, 3, D> rotameric_neglnprob_tables,
    TView<Vec<SizeInt, 2>, 1, D> rotprob_table_sizes,
    TView<Vec<SizeInt, 2>, 1, D> rotprob_table_strides,
    TView<Real, 3, D> rotameric_mean_tables,
    TView<Real, 3, D> rotameric_sdev_tables,
    TView<Vec<SizeInt, 2>, 1, D> rotmean_table_sizes,
    TView<Vec<SizeInt, 2>, 1, D> rotmean_table_strides,
    TView<Vec<Real, 2>, 1, D> rotameric_bb_start,
    TView<Vec<Real, 2>, 1, D> rotameric_bb_step,
    TView<Vec<Real, 2>, 1, D> rotameric_bb_periodicity,
    TView<Int, 1, D> rotameric_rotind2tableind,
    TView<Int, 1, D> semirotameric_rotind2tableind,
    TView<Real, 4, D> semirotameric_tables,
    TView<Vec<SizeInt, 3>, 1, D> semirot_table_sizes,
    TView<Vec<SizeInt, 3>, 1, D> semirot_table_strides,
    TView<Vec<Real, 3>, 1, D> semirot_start,
    TView<Vec<Real, 3>, 1, D> semirot_step,
    TView<Vec<Real, 3>, 1, D> semirot_periodicity,
    TView<Int, 1, D> block_n_dihedrals,
    TView<UnresolvedAtomID<Int>, 3, D> block_dih_uaids,
    TView<Int, 1, D> block_rotamer_table_set,
    TView<Int, 1, D> block_rotameric_index,
    TView<Int, 1, D> block_semirotameric_index,
    TView<Int, 1, D> block_n_chi,
    TView<Int, 1, D> block_n_rotameric_chi,
    TView<Int, 1, D> block_probability_table_offset,
    TView<Int, 1, D> block_mean_table_offset,
    TView<Int, 1, D> block_rotamer_index_to_table_index,
    TView<Int, 1, D> block_semirotameric_tableset_offset,
    TView<Int, 1, D> block_is_mirrored,
    TView<Int, 2, D> movable_blocks,
    bool output_block_pair_energies,
    bool compute_derivs,
    TView<EnergyReal, OutRank, D> values,
    TView<Vec<GradReal, 3>, 2, D> dV_dx,
    TView<Vec<Int, 4>, 2, D> dihedral_atom_inds,
    TView<Real, 2, D> dihedral_values,
    TView<tmol::portable::Mat<Real, 4, 3>, 2, D> dihedral_deriv,
    TView<tmol::portable::Mat<Real, 4, 3>, 2, D> dterm_dtor_xyz,
    TView<Int, 1, D> pose_ind_for_rot = {},
    TView<Int, 1, D> block_ind_for_rot = {},
    TView<Int, 1, D> block_type_ind_for_rot = {},
    TView<Int, 2, D> dispatch_indices = {},
    TView<Real, 1, D> score_weights = {}) {
  static_assert(OutRank == 4 || OutRank == 2);

  int const n_poses = first_rot_for_block.size(0);
  int const n_rots = rot_coord_offset.size(0);
  int const max_n_blocks = first_rot_for_block.size(1);

  int const max_n_conns = pose_stack_inter_block_connections.size(2);
  constexpr int DIH_N_ATOMS = 4;
  // Table dimensions are checked in bind_dunbrack_tables.
  assert(first_rot_block_type.size(0) == n_poses);
  assert(first_rot_block_type.size(1) == max_n_blocks);
  assert(pose_stack_inter_block_connections.size(0) == n_poses);
  assert(pose_stack_inter_block_connections.size(1) == max_n_blocks);

  bool const accumulate_derivs =
      Backward || (compute_derivs && !output_block_pair_energies);
  LAUNCH_BOX_32;

  auto func = ([=] TMOL_DEVICE_FUNC(int ind, auto deriv_tag) {
    constexpr bool calc_derivs = Backward || decltype(deriv_tag)::value;
    int const pose_index =
        OutRank == 2 ? pose_ind_for_rot[ind] : ind / max_n_blocks;
    int const block_index =
        OutRank == 2 ? block_ind_for_rot[ind] : ind % max_n_blocks;
    int const block_type_index =
        OutRank == 2 ? block_type_ind_for_rot[ind]
                     : first_rot_block_type[pose_index][block_index];
    if (block_type_index < 0) return;  // Padded block.
    auto region_is_frozen = ([=] TMOL_DEVICE_FUNC(int p, int b) {
      if (movable_blocks.size(0) == 0) return false;
      if (movable_blocks[p][b] != 0) return false;
      for (int c = 0; c < max_n_conns; ++c) {
        int const nb = pose_stack_inter_block_connections[p][b][c][0];
        if (nb >= 0 && movable_blocks[p][nb] != 0) return false;
      }
      return true;
    });
    if (OutRank == 4 && region_is_frozen(pose_index, block_index)) {
      return;
    }

    int const rotamer_index =
        OutRank == 2 ? ind : first_rot_for_block[pose_index][block_index];
    // Use an ordinary condition so NVCC captures the dispatch view.
    if (!Backward && OutRank == 2 && output_block_pair_energies) {
      dispatch_indices[0][rotamer_index] = pose_index;
      dispatch_indices[1][rotamer_index] = rotamer_index;
      dispatch_indices[2][rotamer_index] = rotamer_index;
    }
    if (rotamer_index < 0 || block_rotamer_table_set[block_type_index] < 0)
      return;

    bool const weighted =
        !Backward && score_weights.size(0) >= 3 && !output_block_pair_energies;
    auto const weights = detail::dunbrack_weights<Backward>(
        values,
        score_weights,
        weighted,
        pose_index,
        block_index,
        rotamer_index);
    if (Backward && weights[0] == 0 && weights[1] == 0 && weights[2] == 0)
      return;

    for (int ii = 0; ii < block_n_dihedrals[block_type_index]; ii++) {
      auto dih_uaids = block_dih_uaids[block_type_index][ii];
      bool fail = false;
      for (int jj = 0; jj < DIH_N_ATOMS; jj++) {
        UnresolvedAtomID<Int> uaid = dih_uaids[jj];

        if (uaid.atom_id == -1 && uaid.conn_id == -1) {  // Dihedral undefined
          fail = true;
          break;
        }

        dihedral_atom_inds[rotamer_index][ii][jj] =
            resolve_rotamer_atom_from_uaid(
                uaid,
                rotamer_index,
                block_index,
                pose_index,
                rot_coord_offset,
                first_rot_for_block,
                first_rot_block_type,
                pose_stack_inter_block_connections,
                block_type_atom_downstream_of_conn);
        if (dihedral_atom_inds[rotamer_index][ii][jj] == -1) {
          // UAID resolution failed
          fail = true;
          break;
        }
      }
      if (fail) {  // Invalidate the entire partially resolved dihedral.
        dihedral_atom_inds[rotamer_index][ii] =
            tmol::portable::Vec<Int, 4>::Constant(-1);
      }

      // Mirror the terminal defaults too, so both forms read the same table.
      Real const mirror = block_is_mirrored[block_type_index] ? -1.0 : 1.0;
      Real const dih_default = ii == 0   ? mirror * -60.0 * M_PI / 180
                               : ii == 1 ? mirror * 60.0 * M_PI / 180
                                         : 0;
      if (calc_derivs) {
        measure_dihedral_V_dV(
            TensorAccessor<Vec<Real, 3>, 1, D>(rot_coords),
            dihedral_atom_inds[rotamer_index][ii],
            dih_default,
            dihedral_values[rotamer_index][ii],
            dihedral_deriv[rotamer_index][ii]);
      } else {
        measure_dihedral_V(
            TensorAccessor<Vec<Real, 3>, 1, D>(rot_coords),
            dihedral_atom_inds[rotamer_index][ii],
            dih_default,
            dihedral_values[rotamer_index][ii]);
      }
    }

    // Assignment and lookup share a thread. No global scratch is needed.
    Int rotameric_assignment, semirotameric_assignment;
    classify_rotamer_for_block<2>(
        dihedral_values[rotamer_index],
        block_n_rotameric_chi[block_type_index],
        block_rotamer_index_to_table_index[block_type_index],
        rotameric_rotind2tableind,
        semirotameric_rotind2tableind,
        rotameric_assignment,
        semirotameric_assignment);

    // Keep the per-atom accumulation order phi, psi, then optional chi.
    auto add_derivatives = [=] TMOL_DEVICE_FUNC(int term, int chi) {
      auto const inds = dihedral_atom_inds[rotamer_index];
      auto const phi = inds[0], psi = inds[1];
      auto const side = chi < 0 ? Vec<Int, 4>::Constant(-1) : inds[chi];
      auto const deriv = dterm_dtor_xyz[rotamer_index];
      Real const weight = weights[term];
      auto dst = dV_dx[weighted ? 0 : term];
      for (int j = 0; j < DIH_N_ATOMS; ++j) {
        if (phi[j] >= 0)
          detail::emit_dunbrack_derivative<D>(
              dst[phi[j]], deriv[0].row(j) * weight);
        if (psi[j] >= 0)
          detail::emit_dunbrack_derivative<D>(
              dst[psi[j]], deriv[1].row(j) * weight);
        if (side[j] >= 0)
          detail::emit_dunbrack_derivative<D>(
              dst[side[j]], deriv[2].row(j) * weight);
      }
    };
    auto add_energy = [=] TMOL_DEVICE_FUNC(int term, Real value) {
      if (!Backward)
        detail::emit_dunbrack_energy<D>(
            values,
            weighted ? 0 : term,
            pose_index,
            block_index,
            rotamer_index,
            output_block_pair_energies,
            value * weights[term]);
    };
    if (block_rotameric_index[block_type_index] != -1) {
      Real prob = rotameric_chi_probability_for_block(
          rotameric_neglnprob_tables,
          rotprob_table_sizes,
          rotprob_table_strides,
          rotameric_bb_start,
          rotameric_bb_step,
          rotameric_bb_periodicity,
          block_probability_table_offset[block_type_index],
          block_rotamer_table_set[block_type_index],
          dihedral_values[rotamer_index],
          rotameric_assignment,
          calc_derivs ? dterm_dtor_xyz[rotamer_index]
                      : TensorAccessor<CoordQuad<Real>, 1, D>(),
          calc_derivs ? dihedral_deriv[rotamer_index]
                      : TensorAccessor<CoordQuad<Real>, 1, D>(),
          calc_derivs);

      add_energy(0, prob);
      if (calc_derivs) add_derivatives(0, -1);
    }

    Real penalty = 0;
    for (int ii = 0; ii < block_n_rotameric_chi[block_type_index]; ii++) {
      // deviation from chi for chis within this block
      auto Erotdev = block_deviation_penalty_for_chi(
          // DB tables
          rotameric_mean_tables,
          rotameric_sdev_tables,
          rotmean_table_sizes,
          rotmean_table_strides,
          rotameric_bb_start,
          rotameric_bb_step,
          rotameric_bb_periodicity,
          // Block type info
          block_rotamer_table_set[block_type_index],
          block_mean_table_offset[block_type_index],
          block_n_chi[block_type_index],
          // Block info
          dihedral_values[rotamer_index],
          ii,
          rotameric_assignment,
          // Out
          calc_derivs ? dterm_dtor_xyz[rotamer_index]
                      : TensorAccessor<CoordQuad<Real>, 1, D>(),
          calc_derivs ? dihedral_deriv[rotamer_index]
                      : TensorAccessor<CoordQuad<Real>, 1, D>(),
          calc_derivs);
      if constexpr (OutRank == 2)
        add_energy(1, Erotdev);
      else
        penalty += Erotdev;
      if (calc_derivs) add_derivatives(1, 2 + ii);
    }
    if (!Backward && OutRank == 4 && penalty != 0) add_energy(1, penalty);

    if (block_semirotameric_index[block_type_index] != -1) {
      auto Esemi = block_semirotameric_energy(
          semirotameric_tables,
          semirot_table_sizes,
          semirot_table_strides,
          semirot_start,
          semirot_step,
          semirot_periodicity,

          block_semirotameric_index[block_type_index],
          block_semirotameric_tableset_offset[block_type_index],
          block_n_chi[block_type_index] + 1,

          dihedral_values[rotamer_index],
          semirotameric_assignment,

          calc_derivs ? dterm_dtor_xyz[rotamer_index]
                      : TensorAccessor<CoordQuad<Real>, 1, D>(),
          calc_derivs ? dihedral_deriv[rotamer_index]
                      : TensorAccessor<CoordQuad<Real>, 1, D>(),
          calc_derivs);

      add_energy(2, Esemi);
      if (calc_derivs) add_derivatives(2, block_n_chi[block_type_index] + 1);
    }
  });

  // Specialize the two paths so unused derivative scratch and arithmetic
  // disappear from score-only kernels without adding per-residue branches.
  if (accumulate_derivs) {
    auto eval =
        ([=] TMOL_DEVICE_FUNC(int ind) { func(ind, std::true_type{}); });
    if constexpr (OutRank == 2) {
      DeviceDispatch<D>::template forall<launch_t>(mgr, n_rots, eval);
    } else {
      DeviceDispatch<D>::template forall_grouped<launch_t>(
          mgr, n_poses, max_n_blocks, eval);
    }
  } else {
    auto eval =
        ([=] TMOL_DEVICE_FUNC(int ind) { func(ind, std::false_type{}); });
    if constexpr (OutRank == 2) {
      if constexpr (D == Device::CPU) {
        if (output_block_pair_energies) {
          DeviceDispatch<D>::template foreach_independent_workgroup<launch_t>(
              mgr, n_rots, eval);
          return;
        }
      }
      DeviceDispatch<D>::template forall<launch_t>(mgr, n_rots, eval);
    } else {
      DeviceDispatch<D>::template forall_grouped<launch_t>(
          mgr, n_poses, max_n_blocks, eval);
    }
  }
}

}  // namespace tmol::score::dunbrack::potentials
