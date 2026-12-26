#pragma once

#include <tmol/score/backbone_torsion/potentials/params_types.hh>
#include <tmol/score/backbone_torsion/potentials/potentials.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/geom.hh>
#include <tmol/score/common/uaid_util.hh>
#include <tmol/score/unresolved_atom_types.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/TensorAccessor.h>

namespace tmol::score::backbone_torsion::potentials {

using portable::Vec;

// Both pose and sparse dispatch select tables by type and whether the
// upper neighbor is proline. Each row of atom IDs stores phi, psi, omega.
template <typename Real, typename Int, Device D>
struct BackboneTables {
  TView<Int, 3, D> downstream;
  TView<Int, 2, D> rama_index, omega_index;
  TView<Int, 1, D> lower, upper, is_pro;
  TView<UnresolvedAtomID<Int>, 2, D> atoms;
  TView<Real, 3, D> rama;
  TView<RamaTableParams<Real>, 1, D> rama_params;
  TView<Real, 4, D> omega;
  TView<RamaTableParams<Real>, 1, D> omega_params;
};

namespace detail {

struct Block {
  int index, rotamer, type;
};

template <typename Real, typename Int>
struct Torsion {
  Vec<Int, 4> atoms;
  typename common::dihedral_angle<Real>::V_dV_T angle;

  TMOL_HOST_DEVICE_FUNC auto gradient(Real scale, Real step = 1) const {
    portable::Mat<Real, 4, 3> g;
    portable::row_ref(g, 0) = scale * angle.dV_dI / step;
    portable::row_ref(g, 1) = scale * angle.dV_dJ / step;
    portable::row_ref(g, 2) = scale * angle.dV_dK / step;
    portable::row_ref(g, 3) = scale * angle.dV_dL / step;
    return g;
  }
};

// A backward pass supplies only the upstream weight. The fused forward
// pass may share both output channels. Widen sums, never derivative math.
template <typename Real, typename EnergyReal, typename GradReal, Device D>
struct Term {
  EnergyReal* energy;
  Real weight;
  TensorAccessor<Vec<GradReal, 3>, 1, D> gradient;

  TMOL_DEVICE_FUNC void add_energy(Real value) const {
    if (energy)
      common::accumulate<D, EnergyReal>::add(
          *energy, EnergyReal(value) * EnergyReal(weight));
  }

  TMOL_DEVICE_FUNC void add_gradient(int atom, Vec<Real, 3> value) const {
    for (int axis = 0; axis < 3; ++axis)
      common::accumulate<D, GradReal>::add(
          gradient[atom][axis], GradReal(value[axis] * weight));
  }
  TMOL_DEVICE_FUNC void add_scaled_gradient(
      int atom, Vec<Real, 3> value, Real scale) const {
#pragma unroll
    for (int axis = 0; axis < 3; ++axis)
      common::accumulate<D, GradReal>::add(
          gradient[atom][axis], GradReal(value[axis] * scale));
  }

  template <typename Int>
  TMOL_DEVICE_FUNC void add_torsion_gradient(
      Vec<Int, 4> const& atoms,
      typename common::dihedral_angle<Real>::V_dV_T const& ang,
      Real scale) const {
    add_scaled_gradient(atoms[0], ang.dV_dI, scale);
    add_scaled_gradient(atoms[1], ang.dV_dJ, scale);
    add_scaled_gradient(atoms[2], ang.dV_dK, scale);
    add_scaled_gradient(atoms[3], ang.dV_dL, scale);
  }
};

template <typename Real, typename Int, Device D>
struct BackboneInputs {
  TView<Vec<Real, 3>, 1, D> coords;
  TView<Int, 1, D> offsets;
  TView<Int, 2, D> first_rot, first_type;
  TView<Vec<Int, 2>, 3, D> connections;
  BackboneTables<Real, Int, D> tables;
  TView<Int, 2, D> groups{};
  TView<Int, 1, D> rotamer_types{};

  TMOL_DEVICE_FUNC int neighbor(int pose, int block, int conn) const {
    return conn < 0 ? -1 : connections[pose][block][conn][0];
  }

  TMOL_DEVICE_FUNC bool frozen(
      TView<Int, 2, D> movable, int pose, int i, int j, int type) const {
    if (!movable.size(0) || movable[pose][i] || movable[pose][j]) return false;
    // Phi also depends on the previous residue.
    int const prev = neighbor(pose, i, tables.lower[type]);
    return prev < 0 || !movable[pose][prev];
  }

  TMOL_DEVICE_FUNC bool resolve_atoms(
      int pose, Block a, Block b, int start, Vec<Int, 4>& atoms) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      atoms[i] = common::resolve_rotamer_pair_atom_from_uaid(
          tables.atoms[a.type][start + i],
          a.rotamer,
          b.rotamer,
          a.index,
          b.index,
          b.type,
          pose,
          offsets,
          first_rot,
          first_type,
          connections,
          tables.downstream,
          groups,
          rotamer_types);
      // Includes the {-1, -1, ...} sentinel for an undefined torsion.
      if (atoms[i] < 0) return false;
    }
    return true;
  }

  template <bool Derivatives>
  TMOL_DEVICE_FUNC bool load(
      int pose, Block a, Block b, int start, Torsion<Real, Int>& out) const {
    if (!resolve_atoms(pose, a, b, start, out.atoms)) return false;
    using Angle = common::dihedral_angle<Real>;
    auto const& ids = out.atoms;
    if constexpr (Derivatives) {
      out.angle = Angle::V_dV(
          coords[ids[0]], coords[ids[1]], coords[ids[2]], coords[ids[3]]);
    } else {
      out.angle.V = Angle::V(
          coords[ids[0]], coords[ids[1]], coords[ids[2]], coords[ids[3]]);
    }
    return true;
  }

  template <bool Derivatives, typename Output>
  TMOL_DEVICE_FUNC void score(
      int pose, Block a, Block b, Output rama, Output omega) const {
    int const prepro = tables.is_pro[b.type];
    int const r = tables.rama_index[a.type][prepro];
    int const o = tables.omega_index[a.type][prepro];
    if (r < 0 && o < 0) return;

    using Angle = common::dihedral_angle<Real>;
    Vec<Int, 4> phi_atoms, psi_atoms;
    bool const valid = resolve_atoms(pose, a, b, 0, phi_atoms)
                       && resolve_atoms(pose, a, b, 4, psi_atoms);
    Real phi_val = Real(0), psi_val = Real(0);
    if (valid) {
      phi_val = Angle::V(
          coords[phi_atoms[0]],
          coords[phi_atoms[1]],
          coords[phi_atoms[2]],
          coords[phi_atoms[3]]);
      psi_val = Angle::V(
          coords[psi_atoms[0]],
          coords[psi_atoms[1]],
          coords[psi_atoms[2]],
          coords[psi_atoms[3]]);
    }

    Real dphi_rama = Real(0), dpsi_rama = Real(0);
    Real dphi_omega = Real(0), dpsi_omega = Real(0);
    Vec<Real, 2> dgrid;
    if (valid && r >= 0) {
      auto const& params = tables.rama_params[r];
      auto pos = grid_position(phi_val, psi_val, params);
      rama.add_energy(sample<Derivatives, Int>(tables.rama[r], pos, dgrid));
      if constexpr (Derivatives) {
        dphi_rama = (dgrid[0] / params.bbsteps[0]) * rama.weight;
        dpsi_rama = (dgrid[1] / params.bbsteps[1]) * rama.weight;
      }
    }

    Torsion<Real, Int> om;
    if (o >= 0 && load<Derivatives>(pose, a, b, 8, om)) {
      Real const angle = om.angle.V;
      Real const pi = portable::math::pi<Real>();
      Real dangle = Real(0);
      if (!valid || (angle > -Real(0.5) * pi && angle < Real(0.5) * pi)) {
        omega.add_energy(simple_omega(angle, dangle));
        if constexpr (Derivatives) {
          omega.add_torsion_gradient(om.atoms, om.angle, dangle * omega.weight);
        }
      } else {
        auto const& params = tables.omega_params[o];
        auto pos = grid_position(phi_val, psi_val, params);
        omega.add_energy(
            trans_omega<Derivatives, Int>(
                angle, tables.omega[o], pos, dgrid, dangle));
        if constexpr (Derivatives) {
          dphi_omega = (dgrid[0] / params.bbsteps[0]) * omega.weight;
          dpsi_omega = (dgrid[1] / params.bbsteps[1]) * omega.weight;
          omega.add_torsion_gradient(om.atoms, om.angle, dangle * omega.weight);
        }
      }
    }

    if constexpr (Derivatives) {
      if (!valid) return;
      bool const merged = (rama.gradient.data() == omega.gradient.data());
      if (merged) {
        Real const s_phi = dphi_rama + dphi_omega;
        if (s_phi != Real(0)) {
          auto const ang = Angle::V_dV(
              coords[phi_atoms[0]],
              coords[phi_atoms[1]],
              coords[phi_atoms[2]],
              coords[phi_atoms[3]]);
          rama.add_torsion_gradient(phi_atoms, ang, s_phi);
        }
        Real const s_psi = dpsi_rama + dpsi_omega;
        if (s_psi != Real(0)) {
          auto const ang = Angle::V_dV(
              coords[psi_atoms[0]],
              coords[psi_atoms[1]],
              coords[psi_atoms[2]],
              coords[psi_atoms[3]]);
          rama.add_torsion_gradient(psi_atoms, ang, s_psi);
        }
      } else {
        if (dphi_rama != Real(0) || dphi_omega != Real(0)) {
          auto const ang = Angle::V_dV(
              coords[phi_atoms[0]],
              coords[phi_atoms[1]],
              coords[phi_atoms[2]],
              coords[phi_atoms[3]]);
          if (dphi_rama != Real(0))
            rama.add_torsion_gradient(phi_atoms, ang, dphi_rama);
          if (dphi_omega != Real(0))
            omega.add_torsion_gradient(phi_atoms, ang, dphi_omega);
        }
        if (dpsi_rama != Real(0) || dpsi_omega != Real(0)) {
          auto const ang = Angle::V_dV(
              coords[psi_atoms[0]],
              coords[psi_atoms[1]],
              coords[psi_atoms[2]],
              coords[psi_atoms[3]]);
          if (dpsi_rama != Real(0))
            rama.add_torsion_gradient(psi_atoms, ang, dpsi_rama);
          if (dpsi_omega != Real(0))
            omega.add_torsion_gradient(psi_atoms, ang, dpsi_omega);
        }
      }
    }
  }
};

}  // namespace detail
}  // namespace tmol::score::backbone_torsion::potentials
