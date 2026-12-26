#pragma once

#include <cassert>
#include <type_traits>

#include <tmol/kernels/tensor_ref.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/connection.hh>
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

template <typename T>
TMOL_HOST_DEVICE_FUNC T load_ro(T const* ptr) {
#ifdef __CUDA_ARCH__
  return __ldg(ptr);
#else
  return *ptr;
#endif
}

// Separable cubic B-spline basis along one periodic axis.
template <typename Real, bool Derivs>
struct CubicAxis {
  int base;
  Real w[4];
  Real dw[4];
  Real inv_step;

  TMOL_HOST_DEVICE_FUNC static CubicAxis make(
      Real angle, Real start, Real step, Real period) {
    CubicAxis a{};
    Real wrap = angle - start;
    constexpr Real two_pi = Real(2.0 * M_PI);
    while (wrap < Real(0)) wrap += two_pi;
    while (wrap >= period) wrap -= period;
    a.inv_step = Real(1) / step;
    Real const x = wrap / step;
    int const idx = static_cast<int>(tmol::portable::math::floor(x));
    Real const f = x - Real(idx);
    a.base = idx - 1;
    Real const f2 = f * f;
    a.w[3] = Real(1.0 / 6.0) * f2 * f;
    a.w[0] = Real(1.0 / 6.0) + Real(0.5) * (f2 - f) - a.w[3];
    a.w[2] = f + a.w[0] - Real(2.0) * a.w[3];
    a.w[1] = Real(1.0) - a.w[0] - a.w[2] - a.w[3];
    if constexpr (Derivs) {
      a.dw[3] = Real(0.5) * f2;
      a.dw[0] = (f - Real(0.5)) - a.dw[3];
      a.dw[2] = Real(1.0) + a.dw[0] - Real(2.0) * a.dw[3];
      a.dw[1] = -a.dw[0] - a.dw[2] - a.dw[3];
    }
    return a;
  }

  TMOL_HOST_DEVICE_FUNC void wrapped_offsets(
      int64_t size, int64_t stride, int64_t out[4]) const {
    int const s = static_cast<int>(size);
    int b = base % s;
    if (b < 0) b += s;
    if (s >= 4) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        int const idx = b + t;
        out[t] = static_cast<int64_t>(idx >= s ? idx - s : idx) * stride;
      }
    } else {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        out[t] = static_cast<int64_t>((b + t) % s) * stride;
      }
    }
  }
};

template <typename Real, bool Derivs>
TMOL_HOST_DEVICE_FUNC void eval_cubic_2d(
    Real const* data,
    int64_t const off0[4],
    int64_t const off1[4],
    CubicAxis<Real, Derivs> const& a0,
    CubicAxis<Real, Derivs> const& a1,
    Real& val,
    Real& d0,
    Real& d1) {
  val = Real(0);
  d0 = Real(0);
  d1 = Real(0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    Real const* row = data + off0[i];
    Real r = Real(0);
    Real dr1 = Real(0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      Real const c = load_ro(row + off1[j]);
      r += a1.w[j] * c;
      if constexpr (Derivs) dr1 += a1.dw[j] * c;
    }
    val += a0.w[i] * r;
    if constexpr (Derivs) {
      d0 += a0.dw[i] * r;
      d1 += a0.w[i] * dr1;
    }
  }
  if constexpr (Derivs) {
    d0 *= a0.inv_step;
    d1 *= a1.inv_step;
  }
}

template <typename Real, bool Derivs>
TMOL_HOST_DEVICE_FUNC void eval_cubic_3d(
    Real const* data,
    int64_t const off0[4],
    int64_t const off1[4],
    int64_t const off2[4],
    CubicAxis<Real, Derivs> const& a0,
    CubicAxis<Real, Derivs> const& a1,
    CubicAxis<Real, Derivs> const& a2,
    Real& val,
    Real& d0,
    Real& d1,
    Real& d2) {
  val = Real(0);
  d0 = Real(0);
  d1 = Real(0);
  d2 = Real(0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    Real const* plane = data + off0[i];
    Real p = Real(0);
    Real dp1 = Real(0);
    Real dp2 = Real(0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      Real const* row = plane + off1[j];
      Real r = Real(0);
      Real dr2 = Real(0);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        Real const c = load_ro(row + off2[k]);
        r += a2.w[k] * c;
        if constexpr (Derivs) dr2 += a2.dw[k] * c;
      }
      p += a1.w[j] * r;
      if constexpr (Derivs) {
        dp1 += a1.dw[j] * r;
        dp2 += a1.w[j] * dr2;
      }
    }
    val += a0.w[i] * p;
    if constexpr (Derivs) {
      d0 += a0.dw[i] * p;
      d1 += a0.w[i] * dp1;
      d2 += a0.w[i] * dp2;
    }
  }
  if constexpr (Derivs) {
    d0 *= a0.inv_step;
    d1 *= a1.inv_step;
    d2 *= a2.inv_step;
  }
}

template <Device D, typename GradReal, typename Real, typename Int>
TMOL_HOST_DEVICE_FUNC void emit_dihedral_deriv(
    TView<Vec<GradReal, 3>, 2, D> const& dV_dx,
    int term_row,
    Vec<Int, 4> const& atoms,
    Vec<Real, 3> const& dI,
    Vec<Real, 3> const& dJ,
    Vec<Real, 3> const& dK,
    Vec<Real, 3> const& dL,
    Real scale) {
  auto dst = dV_dx[term_row];
  emit_dunbrack_derivative<D>(dst[atoms[0]], dI * scale);
  emit_dunbrack_derivative<D>(dst[atoms[1]], dJ * scale);
  emit_dunbrack_derivative<D>(dst[atoms[2]], dK * scale);
  emit_dunbrack_derivative<D>(dst[atoms[3]], dL * scale);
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
    typename GradReal = Real,
    typename Scratch>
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
    Scratch const& work,
    TView<Int, 1, D> pose_ind_for_rot = {},
    TView<Int, 1, D> block_ind_for_rot = {},
    TView<Int, 1, D> block_type_ind_for_rot = {},
    TView<Int, 2, D> dispatch_indices = {},
    TView<Real, 1, D> score_weights = {}) {
  static_assert(OutRank == 4 || OutRank == 2);

  int const n_poses = first_rot_for_block.size(0);
  int const n_rots = rot_coord_offset.size(0);
  int const max_n_blocks = first_rot_for_block.size(1);

  constexpr int DIH_N_ATOMS = 4;
  // Table dimensions are checked in bind_dunbrack_tables.
  assert(first_rot_block_type.size(0) == n_poses);
  assert(first_rot_block_type.size(1) == max_n_blocks);
  assert(pose_stack_inter_block_connections.size(0) == n_poses);
  assert(pose_stack_inter_block_connections.size(1) == max_n_blocks);

  bool const accumulate_derivs =
      Backward || (compute_derivs && !output_block_pair_energies);
  (void)work;
  LAUNCH_BOX_128_OCC_AS(deriv_launch_t, 4);
  LAUNCH_BOX_128_OCC_AS(score_launch_t, 6);

  auto func = ([=] TMOL_DEVICE_FUNC(int ind, auto deriv_tag) {
    (void)dV_dx;
    constexpr bool calc_derivs = Backward || decltype(deriv_tag)::value;
    int const pose_index =
        OutRank == 2 ? pose_ind_for_rot[ind] : ind / max_n_blocks;
    int const block_index =
        OutRank == 2 ? block_ind_for_rot[ind] : ind % max_n_blocks;
    int const block_type_index =
        OutRank == 2 ? block_type_ind_for_rot[ind]
                     : first_rot_block_type[pose_index][block_index];
    if (block_type_index < 0) return;  // Padded block.
    if (common::region_is_frozen(
            movable_blocks,
            pose_stack_inter_block_connections,
            pose_index,
            block_index))
      return;

    int const rotamer_index =
        OutRank == 2 ? ind : first_rot_for_block[pose_index][block_index];
    // Use an ordinary condition so NVCC captures the dispatch view.
    if (!Backward && OutRank == 2 && output_block_pair_energies) {
      dispatch_indices[0][rotamer_index] = pose_index;
      dispatch_indices[1][rotamer_index] = rotamer_index;
      dispatch_indices[2][rotamer_index] = rotamer_index;
    }
    int const table_set = block_rotamer_table_set[block_type_index];
    if (rotamer_index < 0 || table_set < 0) return;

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

    int const n_dih = block_n_dihedrals[block_type_index];
    Real const mirror =
        block_is_mirrored[block_type_index] ? Real(-1) : Real(1);

    auto resolve_dih_atoms = [&](int ii) -> Vec<Int, 4> {
      if (ii >= n_dih) return Vec<Int, 4>::Constant(-1);
      auto const dih_uaids = block_dih_uaids[block_type_index][ii];
      Vec<Int, 4> atoms;
#pragma unroll
      for (int jj = 0; jj < DIH_N_ATOMS; ++jj) {
        UnresolvedAtomID<Int> const uaid = dih_uaids[jj];
        if (uaid.atom_id == -1 && uaid.conn_id == -1) {
          return Vec<Int, 4>::Constant(-1);
        }
        Int const atom = resolve_rotamer_atom_from_uaid(
            uaid,
            rotamer_index,
            block_index,
            pose_index,
            rot_coord_offset,
            first_rot_for_block,
            first_rot_block_type,
            pose_stack_inter_block_connections,
            block_type_atom_downstream_of_conn);
        if (atom == -1) return Vec<Int, 4>::Constant(-1);
        atoms[jj] = atom;
      }
      return atoms;
    };

    auto measure_angle = [&](Vec<Int, 4> const& atoms, Real fallback) -> Real {
      if (atoms[0] < 0) return fallback;
      return dihedral_angle<Real>::V(
          rot_coords[atoms[0]],
          rot_coords[atoms[1]],
          rot_coords[atoms[2]],
          rot_coords[atoms[3]]);
    };

    // Resolve and measure phi and psi directly in registers.
    Vec<Int, 4> const phi_atoms = resolve_dih_atoms(0);
    Vec<Int, 4> const psi_atoms = resolve_dih_atoms(1);
    Real const phi =
        measure_angle(phi_atoms, mirror * Real(-60.0 * M_PI / 180.0));
    Real const psi =
        measure_angle(psi_atoms, mirror * Real(60.0 * M_PI / 180.0));

    // Phi and psi precede the rotameric chis. Only a well decision near
    // a boundary needs more precision than the table interpolation.
    int const n_rot_chi = block_n_rotameric_chi[block_type_index];
    Real chi_cache0 = Real(0), chi_cache1 = Real(0), chi_cache2 = Real(0),
         chi_cache3 = Real(0);
    int rot_ind = 0;
    for (int i = 0; i < n_rot_chi; ++i) {
      Vec<Int, 4> const chi_atoms = resolve_dih_atoms(2 + i);
      Real const chi = measure_angle(chi_atoms, Real(0));
      if constexpr (!calc_derivs) {
        if (i == 0)
          chi_cache0 = chi;
        else if (i == 1)
          chi_cache1 = chi;
        else if (i == 2)
          chi_cache2 = chi;
        else if (i == 3)
          chi_cache3 = chi;
      }
      int bin = rotamer_bin(chi);
      if constexpr (std::is_same_v<Real, float>) {
        using tmol::portable::math::abs;
        Real const angle = abs(chi);
        if (angle < 1e-5f || abs(angle - Real(chi_boundary)) < 1e-5f) {
          if (chi_atoms[0] >= 0) {
            auto point = [&](int j) {
              auto const v = rot_coords[chi_atoms[j]];
              return Vec<double, 3>{v[0], v[1], v[2]};
            };
            bin = rotamer_bin(
                dihedral_angle<double>::V(
                    point(0), point(1), point(2), point(3)));
          }
        }
      }
      rot_ind = 3 * rot_ind + bin;
    }

    int const table =
        block_rotamer_index_to_table_index[block_type_index] + rot_ind;
    Int const rotameric_assignment = rotameric_rotind2tableind[table];
    Int const semirotameric_assignment = semirotameric_rotind2tableind[table];

    auto add_energy = [&](int term, Real value) {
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

    // Accumulate scalar chain-rule weights for phi and psi across all terms so
    // V_dV and atomicAdd run once per backbone torsion at the end.
    Real d_phi0 = Real(0), d_psi0 = Real(0);
    Real d_phi1 = Real(0), d_psi1 = Real(0);
    Real d_phi2 = Real(0), d_psi2 = Real(0);

    bool const has_rotprob = block_rotameric_index[block_type_index] != -1;
    if (has_rotprob || n_rot_chi > 0) {
      auto const bb0 = detail::CubicAxis<Real, calc_derivs>::make(
          phi,
          rotameric_bb_start[table_set][0],
          rotameric_bb_step[table_set][0],
          rotameric_bb_periodicity[table_set][0]);
      auto const bb1 = detail::CubicAxis<Real, calc_derivs>::make(
          psi,
          rotameric_bb_start[table_set][1],
          rotameric_bb_step[table_set][1],
          rotameric_bb_periodicity[table_set][1]);

      if (has_rotprob) {
        Int const res_rottable =
            block_probability_table_offset[block_type_index]
            + rotameric_assignment;
        int64_t off0[4], off1[4];
        bb0.wrapped_offsets(
            rotprob_table_sizes[res_rottable][0],
            rotprob_table_strides[res_rottable][0],
            off0);
        bb1.wrapped_offsets(
            rotprob_table_sizes[res_rottable][1],
            rotprob_table_strides[res_rottable][1],
            off1);
        Real prob = Real(0), d0 = Real(0), d1 = Real(0);
        detail::eval_cubic_2d<Real, calc_derivs>(
            rotameric_neglnprob_tables.data()
                + int64_t(res_rottable) * rotameric_neglnprob_tables.stride(0),
            off0,
            off1,
            bb0,
            bb1,
            prob,
            d0,
            d1);
        add_energy(0, prob);
        if constexpr (calc_derivs) {
          d_phi0 += d0 * weights[0];
          d_psi0 += d1 * weights[0];
        }
      }

      Real penalty = Real(0);
      Int const block_mean_off = block_mean_table_offset[block_type_index];
      Int const block_nchi = block_n_chi[block_type_index];
      int const term1_row = weighted ? 0 : 1;
      for (int ii = 0; ii < n_rot_chi; ++ii) {
        Int const tableind =
            block_mean_off + rotameric_assignment * block_nchi + ii;
        int64_t off0[4], off1[4];
        bb0.wrapped_offsets(
            rotmean_table_sizes[tableind][0],
            rotmean_table_strides[tableind][0],
            off0);
        bb1.wrapped_offsets(
            rotmean_table_sizes[tableind][1],
            rotmean_table_strides[tableind][1],
            off1);

        Real mean = Real(0), dmean0 = Real(0), dmean1 = Real(0);
        Real sdev = Real(0), dsdev0 = Real(0), dsdev1 = Real(0);
        detail::eval_cubic_2d<Real, calc_derivs>(
            rotameric_mean_tables.data()
                + int64_t(tableind) * rotameric_mean_tables.stride(0),
            off0,
            off1,
            bb0,
            bb1,
            mean,
            dmean0,
            dmean1);
        detail::eval_cubic_2d<Real, calc_derivs>(
            rotameric_sdev_tables.data()
                + int64_t(tableind) * rotameric_sdev_tables.stride(0),
            off0,
            off1,
            bb0,
            bb1,
            sdev,
            dsdev0,
            dsdev1);

        Real chi = Real(0);
        if constexpr (calc_derivs) {
          Vec<Int, 4> const chi_atoms = resolve_dih_atoms(2 + ii);
          if (chi_atoms[0] >= 0) {
            auto const dihe = dihedral_angle<Real>::V_dV(
                rot_coords[chi_atoms[0]],
                rot_coords[chi_atoms[1]],
                rot_coords[chi_atoms[2]],
                rot_coords[chi_atoms[3]]);
            chi = dihe.V;
            Real const chi_dev = periodic_chi_difference(chi, mean);
            Real const f = chi_dev * chi_dev;
            Real const g = Real(2) * sdev * sdev;
            Real const invg = Real(1) / g;
            Real const Erotdev = f * invg;
            if constexpr (OutRank == 2)
              add_energy(1, Erotdev);
            else
              penalty += Erotdev;

            Real const invgg = invg * invg;
            Real const fprime = Real(-2) * chi_dev;
            Real const gprime = Real(4) * sdev;
            Real const dpen_dchi = Real(2) * chi_dev * invg;
            Real const dpen_dphi =
                (g * fprime * dmean0 - f * gprime * dsdev0) * invgg;
            Real const dpen_dpsi =
                (g * fprime * dmean1 - f * gprime * dsdev1) * invgg;

            Real const w1 = weights[1];
            if (weighted) {
              d_phi0 += dpen_dphi * w1;
              d_psi0 += dpen_dpsi * w1;
            } else {
              d_phi1 += dpen_dphi * w1;
              d_psi1 += dpen_dpsi * w1;
            }
            detail::emit_dihedral_deriv<D>(
                dV_dx,
                term1_row,
                chi_atoms,
                dihe.dV_dI,
                dihe.dV_dJ,
                dihe.dV_dK,
                dihe.dV_dL,
                dpen_dchi * w1);
          } else {
            Real const chi_dev = periodic_chi_difference(Real(0), mean);
            Real const f = chi_dev * chi_dev;
            Real const g = Real(2) * sdev * sdev;
            Real const invg = Real(1) / g;
            Real const Erotdev = f * invg;
            if constexpr (OutRank == 2)
              add_energy(1, Erotdev);
            else
              penalty += Erotdev;

            Real const invgg = invg * invg;
            Real const fprime = Real(-2) * chi_dev;
            Real const gprime = Real(4) * sdev;
            Real const dpen_dphi =
                (g * fprime * dmean0 - f * gprime * dsdev0) * invgg;
            Real const dpen_dpsi =
                (g * fprime * dmean1 - f * gprime * dsdev1) * invgg;

            Real const w1 = weights[1];
            if (weighted) {
              d_phi0 += dpen_dphi * w1;
              d_psi0 += dpen_dpsi * w1;
            } else {
              d_phi1 += dpen_dphi * w1;
              d_psi1 += dpen_dpsi * w1;
            }
          }
        } else {
          if (ii == 0)
            chi = chi_cache0;
          else if (ii == 1)
            chi = chi_cache1;
          else if (ii == 2)
            chi = chi_cache2;
          else if (ii == 3)
            chi = chi_cache3;
          else
            chi = measure_angle(resolve_dih_atoms(2 + ii), Real(0));
          Real const chi_dev = periodic_chi_difference(chi, mean);
          Real const Erotdev = (chi_dev * chi_dev) / (Real(2) * sdev * sdev);
          if constexpr (OutRank == 2)
            add_energy(1, Erotdev);
          else
            penalty += Erotdev;
        }
      }
      if (!Backward && OutRank == 4 && penalty != 0) add_energy(1, penalty);
    }

    Int const semirot_idx = block_semirotameric_index[block_type_index];
    if (semirot_idx != -1) {
      int const semi_dih_idx = block_n_chi[block_type_index] + 1;
      Vec<Int, 4> const semi_atoms = resolve_dih_atoms(semi_dih_idx);
      Int const table_ind =
          semirotameric_assignment
          + block_semirotameric_tableset_offset[block_type_index];
      int64_t off0[4], off1[4], off2[4];
      auto const s0 = detail::CubicAxis<Real, calc_derivs>::make(
          phi,
          semirot_start[semirot_idx][0],
          semirot_step[semirot_idx][0],
          semirot_periodicity[semirot_idx][0]);
      auto const s1 = detail::CubicAxis<Real, calc_derivs>::make(
          psi,
          semirot_start[semirot_idx][1],
          semirot_step[semirot_idx][1],
          semirot_periodicity[semirot_idx][1]);
      s0.wrapped_offsets(
          semirot_table_sizes[table_ind][0],
          semirot_table_strides[table_ind][0],
          off0);
      s1.wrapped_offsets(
          semirot_table_sizes[table_ind][1],
          semirot_table_strides[table_ind][1],
          off1);

      Real const* table_ptr =
          semirotameric_tables.data()
          + int64_t(table_ind) * semirotameric_tables.stride(0);

      if constexpr (calc_derivs) {
        if (semi_atoms[0] >= 0) {
          auto const dihe = dihedral_angle<Real>::V_dV(
              rot_coords[semi_atoms[0]],
              rot_coords[semi_atoms[1]],
              rot_coords[semi_atoms[2]],
              rot_coords[semi_atoms[3]]);
          auto const s2 = detail::CubicAxis<Real, true>::make(
              dihe.V,
              semirot_start[semirot_idx][2],
              semirot_step[semirot_idx][2],
              semirot_periodicity[semirot_idx][2]);
          s2.wrapped_offsets(
              semirot_table_sizes[table_ind][2],
              semirot_table_strides[table_ind][2],
              off2);
          Real Esemi = Real(0), d0 = Real(0), d1 = Real(0), d2 = Real(0);
          detail::eval_cubic_3d<Real, true>(
              table_ptr, off0, off1, off2, s0, s1, s2, Esemi, d0, d1, d2);
          add_energy(2, Esemi);
          Real const w2 = weights[2];
          if (weighted) {
            d_phi0 += d0 * w2;
            d_psi0 += d1 * w2;
          } else {
            d_phi2 += d0 * w2;
            d_psi2 += d1 * w2;
          }
          detail::emit_dihedral_deriv<D>(
              dV_dx,
              weighted ? 0 : 2,
              semi_atoms,
              dihe.dV_dI,
              dihe.dV_dJ,
              dihe.dV_dK,
              dihe.dV_dL,
              d2 * w2);
        } else {
          auto const s2 = detail::CubicAxis<Real, true>::make(
              Real(0),
              semirot_start[semirot_idx][2],
              semirot_step[semirot_idx][2],
              semirot_periodicity[semirot_idx][2]);
          s2.wrapped_offsets(
              semirot_table_sizes[table_ind][2],
              semirot_table_strides[table_ind][2],
              off2);
          Real Esemi = Real(0), d0 = Real(0), d1 = Real(0), d2 = Real(0);
          detail::eval_cubic_3d<Real, true>(
              table_ptr, off0, off1, off2, s0, s1, s2, Esemi, d0, d1, d2);
          add_energy(2, Esemi);
          Real const w2 = weights[2];
          if (weighted) {
            d_phi0 += d0 * w2;
            d_psi0 += d1 * w2;
          } else {
            d_phi2 += d0 * w2;
            d_psi2 += d1 * w2;
          }
        }
      } else {
        Real const semi_chi = measure_angle(semi_atoms, Real(0));
        auto const s2 = detail::CubicAxis<Real, false>::make(
            semi_chi,
            semirot_start[semirot_idx][2],
            semirot_step[semirot_idx][2],
            semirot_periodicity[semirot_idx][2]);
        s2.wrapped_offsets(
            semirot_table_sizes[table_ind][2],
            semirot_table_strides[table_ind][2],
            off2);
        Real Esemi = Real(0), d0 = Real(0), d1 = Real(0), d2 = Real(0);
        detail::eval_cubic_3d<Real, false>(
            table_ptr, off0, off1, off2, s0, s1, s2, Esemi, d0, d1, d2);
        add_energy(2, Esemi);
      }
    }

    if constexpr (calc_derivs) {
      if (phi_atoms[0] >= 0
          && (d_phi0 != Real(0) || d_phi1 != Real(0) || d_phi2 != Real(0))) {
        auto const dphi = dihedral_angle<Real>::V_dV(
            rot_coords[phi_atoms[0]],
            rot_coords[phi_atoms[1]],
            rot_coords[phi_atoms[2]],
            rot_coords[phi_atoms[3]]);
        if (d_phi0 != Real(0))
          detail::emit_dihedral_deriv<D>(
              dV_dx,
              0,
              phi_atoms,
              dphi.dV_dI,
              dphi.dV_dJ,
              dphi.dV_dK,
              dphi.dV_dL,
              d_phi0);
        if (!weighted && d_phi1 != Real(0))
          detail::emit_dihedral_deriv<D>(
              dV_dx,
              1,
              phi_atoms,
              dphi.dV_dI,
              dphi.dV_dJ,
              dphi.dV_dK,
              dphi.dV_dL,
              d_phi1);
        if (!weighted && d_phi2 != Real(0))
          detail::emit_dihedral_deriv<D>(
              dV_dx,
              2,
              phi_atoms,
              dphi.dV_dI,
              dphi.dV_dJ,
              dphi.dV_dK,
              dphi.dV_dL,
              d_phi2);
      }
      if (psi_atoms[0] >= 0
          && (d_psi0 != Real(0) || d_psi1 != Real(0) || d_psi2 != Real(0))) {
        auto const dpsi = dihedral_angle<Real>::V_dV(
            rot_coords[psi_atoms[0]],
            rot_coords[psi_atoms[1]],
            rot_coords[psi_atoms[2]],
            rot_coords[psi_atoms[3]]);
        if (d_psi0 != Real(0))
          detail::emit_dihedral_deriv<D>(
              dV_dx,
              0,
              psi_atoms,
              dpsi.dV_dI,
              dpsi.dV_dJ,
              dpsi.dV_dK,
              dpsi.dV_dL,
              d_psi0);
        if (!weighted && d_psi1 != Real(0))
          detail::emit_dihedral_deriv<D>(
              dV_dx,
              1,
              psi_atoms,
              dpsi.dV_dI,
              dpsi.dV_dJ,
              dpsi.dV_dK,
              dpsi.dV_dL,
              d_psi1);
        if (!weighted && d_psi2 != Real(0))
          detail::emit_dihedral_deriv<D>(
              dV_dx,
              2,
              psi_atoms,
              dpsi.dV_dI,
              dpsi.dV_dJ,
              dpsi.dV_dK,
              dpsi.dV_dL,
              d_psi2);
      }
    }
  });

  // Specialize the two paths so unused derivative scratch and arithmetic
  // disappear from score-only kernels without adding per-residue branches.
  if constexpr (Backward) {
    auto eval =
        ([=] TMOL_DEVICE_FUNC(int ind) { func(ind, std::true_type{}); });
    if constexpr (OutRank == 2) {
      DeviceDispatch<D>::template forall<deriv_launch_t>(mgr, n_rots, eval);
    } else {
      DeviceDispatch<D>::template forall_grouped<deriv_launch_t>(
          mgr, n_poses, max_n_blocks, eval);
    }
  } else if (accumulate_derivs) {
    auto eval =
        ([=] TMOL_DEVICE_FUNC(int ind) { func(ind, std::true_type{}); });
    if constexpr (OutRank == 2) {
      DeviceDispatch<D>::template forall<deriv_launch_t>(mgr, n_rots, eval);
    } else {
      DeviceDispatch<D>::template forall_grouped<deriv_launch_t>(
          mgr, n_poses, max_n_blocks, eval);
    }
  } else {
    auto eval =
        ([=] TMOL_DEVICE_FUNC(int ind) { func(ind, std::false_type{}); });
    if constexpr (OutRank == 2) {
      if constexpr (D == Device::CPU) {
        if (output_block_pair_energies) {
          DeviceDispatch<D>::template foreach_independent_workgroup<
              score_launch_t>(mgr, n_rots, eval);
          return;
        }
      }
      DeviceDispatch<D>::template forall<score_launch_t>(mgr, n_rots, eval);
    } else {
      DeviceDispatch<D>::template forall_grouped<score_launch_t>(
          mgr, n_poses, max_n_blocks, eval);
    }
  }
}

}  // namespace tmol::score::dunbrack::potentials
