#pragma once

#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>

#include <tmol/score/common/geom.hh>
#include <tmol/score/common/tuple.hh>
#include <tmol/score/common/tuple_operators.hh>

#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/numeric/bspline_compiled/bspline_kernel.hh>

namespace tmol {
namespace score {
namespace dunbrack {
namespace potentials {

using namespace tmol::score::common;

using tmol::portable::Vec;

template <typename Real>
using CoordQuad = tmol::portable::Mat<Real, 4, 3>;

// Own dimensions locally so bindings may use either checked int32 or int64
// table metadata without widening whole buffers or changing global precision.
template <typename Real, int N, tmol::Device D, typename SizeInt>
TMOL_HOST_DEVICE_FUNC TView<Real, N, D> spline_table_view(
    Real* data, Vec<SizeInt, N> const& shape, Vec<SizeInt, N> const& stride) {
  int64_t sizes[N], strides[N];
  for (int i = 0; i < N; ++i) {
    sizes[i] = shape[i];
    strides[i] = stride[i];
  }
  return TView<Real, N, D>(data, sizes, strides);
}

constexpr float operator""_2rad(long double deg) {
  return float(M_PI * deg / 180.);
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC auto periodic_chi_difference(Real chi, Real mean)
    -> Real {
  Real difference = chi - mean;
  while (difference > Real(M_PI)) difference -= Real(2 * M_PI);
  while (difference < Real(-M_PI)) difference += Real(2 * M_PI);
  return difference;
}

template <typename Real, typename Int, tmol::Device D>
TMOL_HOST_DEVICE_FUNC auto measure_dihedral_V_dV(
    TensorAccessor<tmol::portable::Vec<Real, 3>, 1, D> coordinates,
    const Vec<Int, 4>& dihedral_atom_inds,
    Real dih_default,
    Real& dihedral,
    tmol::portable::Mat<Real, 4, 3>& ddihe_dxyz) -> void {
  Int at1 = dihedral_atom_inds[0];
  Int at2 = dihedral_atom_inds[1];
  Int at3 = dihedral_atom_inds[2];
  Int at4 = dihedral_atom_inds[3];
  if (at1 >= 0) {
    auto dihe = dihedral_angle<Real>::V_dV(
        coordinates[at1], coordinates[at2], coordinates[at3], coordinates[at4]);
    dihedral = dihe.V;

    tmol::portable::row_ref(ddihe_dxyz, 0) = dihe.dV_dI;
    tmol::portable::row_ref(ddihe_dxyz, 1) = dihe.dV_dJ;
    tmol::portable::row_ref(ddihe_dxyz, 2) = dihe.dV_dK;
    tmol::portable::row_ref(ddihe_dxyz, 3) = dihe.dV_dL;
  } else if (at1 == -1) {
    // -1 is sentinel value for undefined dihedral
    dihedral = dih_default;
    // Default angles are constant. Downstream derivative helpers consume
    // this scratch even though unresolved atom indices prevent accumulation.
    ddihe_dxyz.setZero();
  }
}

template <typename Real, typename Int, tmol::Device D>
TMOL_HOST_DEVICE_FUNC auto measure_dihedral_V(
    TensorAccessor<tmol::portable::Vec<Real, 3>, 1, D> coordinates,
    const Vec<Int, 4>& dihedral_atom_inds,
    Real dih_default,
    Real& dihedral) -> void {
  Int at1 = dihedral_atom_inds[0];
  if (at1 >= 0) {
    dihedral = dihedral_angle<Real>::V(
        coordinates[at1],
        coordinates[dihedral_atom_inds[1]],
        coordinates[dihedral_atom_inds[2]],
        coordinates[dihedral_atom_inds[3]]);
  } else if (at1 == -1) {
    dihedral = dih_default;
  }
}

template <typename Real, tmol::Device D>
TMOL_HOST_DEVICE_FUNC auto classify_rotamer(
    TensorAccessor<Real, 1, D> dihedrals, int n_rotameric_chi, int dihe_offset)
    -> int {
  // Input dihedral value must be in the range [-pi,+pi)
  // three bins: g+ (  0--120) = 0
  //             t  (120--240) = 1
  //             g- (240--360) = 2
  int rotamer_ind = 0;

  for (int ii = 0; ii < n_rotameric_chi; ++ii) {
    Real iidihe = dihedrals[dihe_offset + ii];
    rotamer_ind *= 3;
    if (iidihe < -120.0_2rad) {
      // dihedral between -180 and -120: trans
      rotamer_ind += 1;
    } else if (iidihe < 0) {
      // dihedral between -120 and 0: g-
      rotamer_ind += 2;
    } else if (iidihe < 120.0_2rad) {
      // dihedral between 0 and +120: g+
      rotamer_ind += 0;
    } else {
      // dihedral between +120 and +180: trans
      rotamer_ind += 1;
    }
  }
  return rotamer_ind;
}

template <size_t Nbb, typename Real, typename Int, tmol::Device D>
TMOL_HOST_DEVICE_FUNC auto classify_rotamer_for_block(
    TensorAccessor<Real, 1, D> dihedrals,
    const Int& nrotameric_chi_for_res,
    const Int& rotind2tableind_offset_for_res,
    TView<Int, 1, D> rotameric_rotind2tableind,
    TView<Int, 1, D> semirotameric_rotind2tableind,
    Int& rotameric_rottable_assignment,
    Int& semirotameric_rottable_assignment) -> void {
  // Offset by the number of backbone dihedrals for this residue
  Int rot_ind = classify_rotamer(dihedrals, nrotameric_chi_for_res, Nbb);

  Int ri2ti_offset = rotind2tableind_offset_for_res;
  Int rotameric_table_ind = rotameric_rotind2tableind[ri2ti_offset + rot_ind];
  Int semirotameric_table_ind =
      semirotameric_rotind2tableind[ri2ti_offset + rot_ind];

  rotameric_rottable_assignment = rotameric_table_ind;
  semirotameric_rottable_assignment = semirotameric_table_ind;
}

// Interpolate the mean and standard deviations on the backbone
// dihedral angles.
template <
    size_t NbbP1,
    typename Real,
    typename Int,
    tmol::Device D,
    typename SizeInt = int64_t>
TMOL_HOST_DEVICE_FUNC auto block_interpolate_rotameric_tables(
    TView<Real, NbbP1, D> rotameric_mean_tables,
    TView<Real, NbbP1, D> rotameric_sdev_tables,
    TView<Vec<SizeInt, (int)NbbP1 - 1>, 1, D> rotmean_table_sizes,
    TView<Vec<SizeInt, (int)NbbP1 - 1>, 1, D> rotmean_table_strides,
    TView<Vec<Real, (int)NbbP1 - 1>, 1, D> rotameric_bb_start,
    TView<Vec<Real, (int)NbbP1 - 1>, 1, D> rotameric_bb_step,
    TView<Vec<Real, (int)NbbP1 - 1>, 1, D> rotameric_bb_periodicity,

    Int table_set,
    Int block_rotmean_table_offset,
    Int block_nchi,

    TensorAccessor<Real, 1, D> dihedrals,
    int chi_ind,
    Int rottable_assignment)
    -> tuple<
        Real,
        tmol::portable::Vec<Real, NbbP1 - 1>,
        Real,
        tmol::portable::Vec<Real, NbbP1 - 1> > {
  Int tableind =
      block_rotmean_table_offset + block_nchi * rottable_assignment + chi_ind;

  // Wrap and scale the input dihedrals to the range appropriate for the tables
  tmol::portable::Vec<Real, NbbP1 - 1> bbdihe, bbstep;
  for (int ii = 0; ii < NbbP1 - 1; ++ii) {
    Real wrap_iidihe = dihedrals[ii] - rotameric_bb_start[table_set][ii];
    while (wrap_iidihe < 0) {
      wrap_iidihe += 2 * M_PI;
    }
    Real ii_period = rotameric_bb_periodicity[table_set][ii];
    while (wrap_iidihe >= ii_period) {
      wrap_iidihe -= ii_period;
    }

    bbstep[ii] = rotameric_bb_step[table_set][ii];
    bbdihe[ii] = wrap_iidihe / bbstep[ii];
  }

  Real mean, sdev;
  tmol::portable::Vec<Real, NbbP1 - 1> dmean_dbb, dsdev_dbb;

  // Perform the interpolation
  auto mean_slice = spline_table_view<Real, NbbP1 - 1, D>(
      rotameric_mean_tables.data() + tableind * rotameric_mean_tables.stride(0),
      rotmean_table_sizes[tableind],
      rotmean_table_strides[tableind]);
  tie(mean, dmean_dbb) =
      tmol::numeric::bspline::ndspline_kernel<NbbP1 - 1, 3, D, Real, Int>::
          interpolate(mean_slice, bbdihe);

  auto sdev_slice = spline_table_view<Real, NbbP1 - 1, D>(
      rotameric_sdev_tables.data() + tableind * rotameric_sdev_tables.stride(0),
      rotmean_table_sizes[tableind],
      rotmean_table_strides[tableind]);
  tie(sdev, dsdev_dbb) =
      tmol::numeric::bspline::ndspline_kernel<NbbP1 - 1, 3, D, Real, Int>::
          interpolate(sdev_slice, bbdihe);

  for (int ii = 0; ii < NbbP1 - 1; ++ii) {
    dmean_dbb[ii] /= bbstep[ii];
    dsdev_dbb[ii] /= bbstep[ii];
  }
  return {mean, dmean_dbb, sdev, dsdev_dbb};
}

template <
    size_t NbbP1,
    typename Real,
    typename Int,
    tmol::Device D,
    typename SizeInt = int64_t>
TMOL_HOST_DEVICE_FUNC auto block_chi_deviation_penalty(
    TView<Real, NbbP1, D> rotameric_mean_tables,
    TView<Real, NbbP1, D> rotameric_sdev_tables,
    TView<Vec<SizeInt, (int)NbbP1 - 1>, 1, D> rotmean_table_sizes,
    TView<Vec<SizeInt, (int)NbbP1 - 1>, 1, D> rotmean_table_strides,
    TView<Vec<Real, (int)NbbP1 - 1>, 1, D> const& rotameric_bb_start,
    TView<Vec<Real, (int)NbbP1 - 1>, 1, D> const& rotameric_bb_step,
    TView<Vec<Real, (int)NbbP1 - 1>, 1, D> const& rotameric_bb_periodicity,

    Int block_rottable_set,
    Int block_rotmean_table_offset,
    Int block_nchi,

    TensorAccessor<Real, 1, D> dihedrals,
    Int chi_ind,
    Int rotameric_rottable_assignment)
    -> tuple<Real, Real, tmol::portable::Vec<Real, NbbP1 - 1> > {
  Real mean, sdev;
  tmol::portable::Vec<Real, NbbP1 - 1> dmean_dbb, dsdev_dbb;
  tie(mean, dmean_dbb, sdev, dsdev_dbb) = block_interpolate_rotameric_tables(
      rotameric_mean_tables,
      rotameric_sdev_tables,
      rotmean_table_sizes,
      rotmean_table_strides,
      rotameric_bb_start,
      rotameric_bb_step,
      rotameric_bb_periodicity,

      block_rottable_set,
      block_rotmean_table_offset,
      block_nchi,

      dihedrals,
      chi_ind,
      rotameric_rottable_assignment);

  Int chi_index = chi_ind + NbbP1 - 1;  // Where does this -1 come from?
  Real const chi = dihedrals[chi_index];
  Real const chi_dev = periodic_chi_difference(chi, mean);

  // Now calculate d penalty / dbb

  // From Rosetta3:
  // Backbone derivatives for chi-dev penalty.
  // Xmean and sd both depend on phi and psi.
  // Let: f = (X_i-Xmean_i)**2
  // Let: g = 2 sd_i**2
  // Then, chidevpen = f/g
  // and, dchidevpen = (f'g - fg')/(gg)

  Real const f = chi_dev * chi_dev;
  Real const fprime = -2 * chi_dev;
  Real const g = 2 * sdev * sdev;
  Real const invg = 1 / g;
  Real const gprime = 4 * sdev;
  Real const invgg = invg * invg;

  Real const deviation_penalty = f * invg;
  Real const dpen_dchi = 2 * (chi_dev)*invg;

  tmol::portable::Vec<Real, NbbP1 - 1> ddev_dbb;
  for (Int ii = 0; ii < NbbP1 - 1; ++ii) {
    ddev_dbb[ii] =
        (g * fprime * dmean_dbb[ii] - f * gprime * dsdev_dbb[ii]) * invgg;
  }

  return {deviation_penalty, dpen_dchi, ddev_dbb};
}

template <
    size_t NbbP1,
    typename Real,
    typename Int,
    tmol::Device D,
    typename SizeInt = int64_t>
TMOL_HOST_DEVICE_FUNC auto block_deviation_penalty_for_chi(
    // From DB
    TView<Real, NbbP1, D> rotameric_mean_tables,
    TView<Real, NbbP1, D> rotameric_sdev_tables,
    TView<Vec<SizeInt, (int)NbbP1 - 1>, 1, D> rotmean_table_sizes,
    TView<Vec<SizeInt, (int)NbbP1 - 1>, 1, D> rotmean_table_strides,
    TView<Vec<Real, (int)NbbP1 - 1>, 1, D> const& rotameric_bb_start,
    TView<Vec<Real, (int)NbbP1 - 1>, 1, D> const& rotameric_bb_step,
    TView<Vec<Real, (int)NbbP1 - 1>, 1, D> const& rotameric_bb_periodicity,
    // From block type
    Int block_rottable_set,
    Int block_rotmean_table_offset,
    Int block_nchi,
    // From block
    TensorAccessor<Real, 1, D> dihedrals,
    int chi_ind,
    Int rotameric_rottable_assignment,
    // Out
    TensorAccessor<CoordQuad<Real>, 1, D> drotchi_devpen_dtor_xyz,
    TensorAccessor<CoordQuad<Real>, 1, D> ddihe_dxyz,
    bool compute_derivs = true) -> Real {
  Real devpen, dpen_dchi;
  tmol::portable::Vec<Real, 2> dpen_dbb;

  tie(devpen, dpen_dchi, dpen_dbb) = block_chi_deviation_penalty(
      rotameric_mean_tables,
      rotameric_sdev_tables,
      rotmean_table_sizes,
      rotmean_table_strides,
      rotameric_bb_start,
      rotameric_bb_step,
      rotameric_bb_periodicity,

      block_rottable_set,
      block_rotmean_table_offset,
      block_nchi,

      dihedrals,
      Int(chi_ind),
      rotameric_rottable_assignment);

  if (compute_derivs) {
    for (int ii = 0; ii < NbbP1 - 1 + 1; ++ii) {
      int tor_ind = (ii == NbbP1 - 1 ? (NbbP1 - 1 + chi_ind) : ii);
      Real dpen_dtor = ii == NbbP1 - 1 ? dpen_dchi : dpen_dbb(ii);
      for (int jj = 0; jj < 4; ++jj) {
        for (int kk = 0; kk < 3; ++kk) {
          drotchi_devpen_dtor_xyz[ii](jj, kk) =
              dpen_dtor * ddihe_dxyz[tor_ind](jj, kk);
        }
      }
    }
  }

  return devpen;
}

template <
    size_t NbbP1,
    typename Real,
    typename Int,
    tmol::Device D,
    typename SizeInt = int64_t>
TMOL_HOST_DEVICE_FUNC auto block_rotameric_chi_probability(
    TView<Real, NbbP1, D> rotameric_neglnprob_tables,
    TView<Vec<SizeInt, (int)NbbP1 - 1>, 1, D> rotprob_table_sizes,
    TView<Vec<SizeInt, (int)NbbP1 - 1>, 1, D> rotprob_table_strides,
    TView<Vec<Real, (int)NbbP1 - 1>, 1, D> rotameric_bb_start,
    TView<Vec<Real, (int)NbbP1 - 1>, 1, D> rotameric_bb_step,
    TView<Vec<Real, (int)NbbP1 - 1>, 1, D> rotameric_bb_periodicity,
    Int prob_table_offset,
    TensorAccessor<Real, 1, D> dihedrals,
    Int table_set,
    Int rotameric_rottable_assignment)
    -> tuple<Real, tmol::portable::Vec<Real, NbbP1 - 1> > {
  tmol::portable::Vec<Real, NbbP1 - 1> bbdihe, bbstep;

  Int const res_rottable = prob_table_offset + rotameric_rottable_assignment;

  for (Int ii = 0; ii < NbbP1 - 1; ++ii) {
    Real wrap_iidihe = dihedrals[ii] - rotameric_bb_start[table_set][ii];
    while (wrap_iidihe < 0) {
      wrap_iidihe += 2 * M_PI;
    }
    Real ii_period = rotameric_bb_periodicity[table_set][ii];
    while (wrap_iidihe >= ii_period) {
      wrap_iidihe -= ii_period;
    }

    bbstep[ii] = rotameric_bb_step[table_set][ii];
    bbdihe[ii] = wrap_iidihe / bbstep[ii];
  }
  Real V;
  tmol::portable::Vec<Real, NbbP1 - 1> dVdbb;
  auto rotprob_slice = spline_table_view<Real, NbbP1 - 1, D>(
      rotameric_neglnprob_tables.data()
          + res_rottable * rotameric_neglnprob_tables.stride(0),
      rotprob_table_sizes[res_rottable],
      rotprob_table_strides[res_rottable]);

  tie(V, dVdbb) =
      tmol::numeric::bspline::ndspline_kernel<NbbP1 - 1, 3, D, Real, Int>::
          interpolate(rotprob_slice, bbdihe);
  for (int ii = 0; ii < NbbP1 - 1; ++ii) {
    dVdbb[ii] /= bbstep[ii];
  }
  return {V, dVdbb};
}

template <
    size_t NbbP1,
    typename Real,
    typename Int,
    tmol::Device D,
    typename SizeInt = int64_t>
TMOL_HOST_DEVICE_FUNC auto rotameric_chi_probability_for_block(
    TView<Real, NbbP1, D> rotameric_neglnprob_tables,
    TView<Vec<SizeInt, (int)NbbP1 - 1>, 1, D> rotprob_table_sizes,
    TView<Vec<SizeInt, (int)NbbP1 - 1>, 1, D> rotprob_table_strides,
    TView<Vec<Real, (int)NbbP1 - 1>, 1, D> rotameric_bb_start,
    TView<Vec<Real, (int)NbbP1 - 1>, 1, D> rotameric_bb_step,
    TView<Vec<Real, (int)NbbP1 - 1>, 1, D> rotameric_bb_periodicity,
    Int block_probability_table_offset,
    Int block_rotamer_table_set,
    TensorAccessor<Real, 1, D> dihedrals,
    Int rotameric_rottable_assignment,
    TensorAccessor<CoordQuad<Real>, 1, D> dneglnprob_rot_dbb_xyz,
    TensorAccessor<CoordQuad<Real>, 1, D> ddihe_dxyz,
    bool compute_derivs = true) -> Real {
  Real neglnprobE = 0.0;
  tmol::portable::Vec<Real, NbbP1 - 1> dneglnprob_ddihe;
  tie(neglnprobE, dneglnprob_ddihe) = block_rotameric_chi_probability(
      rotameric_neglnprob_tables,
      rotprob_table_sizes,
      rotprob_table_strides,
      rotameric_bb_start,
      rotameric_bb_step,
      rotameric_bb_periodicity,
      block_probability_table_offset,
      dihedrals,
      block_rotamer_table_set,
      rotameric_rottable_assignment);

  if (compute_derivs) {
    for (int ii = 0; ii < 2; ++ii) {
      for (int jj = 0; jj < 4; ++jj) {
        for (int kk = 0; kk < 3; ++kk) {
          dneglnprob_rot_dbb_xyz[ii](jj, kk) =
              dneglnprob_ddihe(ii) * ddihe_dxyz[ii](jj, kk);
        }
      }
    }
  }

  return neglnprobE;
}

template <
    size_t NbbP2,
    typename Real,
    typename Int,
    tmol::Device D,
    typename SizeInt = int64_t>
TMOL_HOST_DEVICE_FUNC auto block_semirotameric_energy(
    TView<Real, NbbP2, D> semirotameric_tables,
    TView<Vec<SizeInt, (int)NbbP2 - 1>, 1, D> semirot_table_sizes,
    TView<Vec<SizeInt, (int)NbbP2 - 1>, 1, D> semirot_table_strides,
    TView<Vec<Real, (int)NbbP2 - 1>, 1, D> semirot_start,
    TView<Vec<Real, (int)NbbP2 - 1>, 1, D> semirot_step,
    TView<Vec<Real, (int)NbbP2 - 1>, 1, D> semirot_periodicity,

    Int block_table_set,
    Int block_table_offset,
    Int block_semirot_dihedral_index,  // the last dihedral in a semirot residue

    TensorAccessor<Real, 1, D> dihedrals,
    Int semirotameric_rottable_assignment,
    TensorAccessor<CoordQuad<Real>, 1, D> dneglnprob_nonrot_dtor_xyz,
    TensorAccessor<CoordQuad<Real>, 1, D> ddihe_dxyz,
    bool compute_derivs = true) -> Real {
  tmol::portable::Vec<Real, NbbP2 - 1> dihe;
  tmol::portable::Vec<Real, NbbP2 - 1> temp_dihe_deg;
  tmol::portable::Vec<Real, NbbP2 - 1> temp_orig_dihe_deg;
  tmol::portable::Vec<Real, NbbP2 - 1> dihe_step;
  tmol::portable::Vec<Real, NbbP2 - 1> temp_dihe_period;
  tmol::portable::Vec<Real, NbbP2 - 1> temp_dihe_start;

  Int const semirot_table_offset =
      block_table_offset;  // semirotameric_chi_desc[i][2];
  Int const semirot_table_set =
      block_table_set;  // semirotameric_chi_desc[i][3];

  Int table_ind = semirotameric_rottable_assignment + semirot_table_offset;

  for (int ii = 0; ii < NbbP2 - 1; ++ii) {
    int ii_dihe_ind = ii == NbbP2 - 2 ? block_semirot_dihedral_index : ii;
    Real wrap_iidihe =
        dihedrals[ii_dihe_ind] - semirot_start[semirot_table_set][ii];
    temp_dihe_start(ii) = semirot_start[semirot_table_set][ii] * 180 / M_PI;
    temp_orig_dihe_deg(ii) = dihedrals[ii_dihe_ind] * 180 / M_PI;
    while (wrap_iidihe < 0) {
      wrap_iidihe += 2 * M_PI;
    }
    Real ii_period = semirot_periodicity[semirot_table_set][ii];
    while (wrap_iidihe >= ii_period) {
      wrap_iidihe -= ii_period;
    }
    temp_dihe_deg(ii) = wrap_iidihe * 180 / M_PI;
    dihe_step[ii] = semirot_step[semirot_table_set][ii];
    dihe[ii] = wrap_iidihe / dihe_step[ii];
    temp_dihe_period(ii) = ii_period;
  }

  Real neglnprob;
  tmol::portable::Vec<Real, NbbP2 - 1> dnlp_ddihe;
  auto semirot_slice = spline_table_view<Real, NbbP2 - 1, D>(
      semirotameric_tables.data() + table_ind * semirotameric_tables.stride(0),
      semirot_table_sizes[table_ind],
      semirot_table_strides[table_ind]);

  tie(neglnprob, dnlp_ddihe) =
      tmol::numeric::bspline::ndspline_kernel<NbbP2 - 1, 3, D, Real, Int>::
          interpolate(semirot_slice, dihe);
  for (int ii = 0; ii < NbbP2 - 1; ++ii) {
    dnlp_ddihe[ii] /= dihe_step[ii];
  }

  if (compute_derivs) {
    for (int ii = 0; ii < 3; ++ii) {
      int tor_ind = ii == 2 ? block_semirot_dihedral_index : ii;
      for (int jj = 0; jj < 4; ++jj) {
        tmol::portable::row_ref(dneglnprob_nonrot_dtor_xyz[ii], jj) =
            dnlp_ddihe(ii) * ddihe_dxyz[tor_ind].row(jj);
      }
    }
  }

  return neglnprob;
}

}  // namespace potentials
}  // namespace dunbrack
}  // namespace score
}  // namespace tmol
