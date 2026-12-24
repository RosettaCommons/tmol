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

  template <bool Derivatives>
  TMOL_DEVICE_FUNC bool load(
      int pose, Block a, Block b, int start, Torsion<Real, Int>& out) const {
    for (int i = 0; i < 4; ++i) {
      out.atoms[i] = common::resolve_rotamer_pair_atom_from_uaid(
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
      if (out.atoms[i] < 0) return false;
    }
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

    // Evaluate phi and psi once for both terms. Interleave gradient writes
    // in atom order because the three angles share atoms.
    Torsion<Real, Int> phi, psi, om;
    bool const valid = load<Derivatives>(pose, a, b, 0, phi)
                       && load<Derivatives>(pose, a, b, 4, psi);
    Vec<Real, 2> dgrid;
    if (valid && r >= 0) {
      auto const& params = tables.rama_params[r];
      auto pos = grid_position(phi.angle.V, psi.angle.V, params);
      rama.add_energy(sample<Derivatives, Int>(tables.rama[r], pos, dgrid));
      if constexpr (Derivatives) {
        auto dp = phi.gradient(dgrid[0], params.bbsteps[0]);
        auto dq = psi.gradient(dgrid[1], params.bbsteps[1]);
        for (int j = 0; j < 4; ++j) {
          rama.add_gradient(phi.atoms[j], dp.row(j));
          rama.add_gradient(psi.atoms[j], dq.row(j));
        }
      }
    }

    if (o < 0 || !load<Derivatives>(pose, a, b, 8, om)) return;
    Real const angle = om.angle.V;
    Real const pi = portable::math::pi<Real>();
    Real dangle;
    if (!valid || (angle > -Real(0.5) * pi && angle < Real(0.5) * pi)) {
      omega.add_energy(simple_omega(angle, dangle));
      if constexpr (Derivatives) {
        auto dw = om.gradient(dangle);
        for (int j = 0; j < 4; ++j) omega.add_gradient(om.atoms[j], dw.row(j));
      }
      return;
    }

    auto const& params = tables.omega_params[o];
    auto pos = grid_position(phi.angle.V, psi.angle.V, params);
    omega.add_energy(
        trans_omega<Derivatives, Int>(
            angle, tables.omega[o], pos, dgrid, dangle));
    if constexpr (Derivatives) {
      auto dp = phi.gradient(dgrid[0], params.bbsteps[0]);
      auto dq = psi.gradient(dgrid[1], params.bbsteps[1]);
      auto dw = om.gradient(dangle);
      for (int j = 0; j < 4; ++j) {
        omega.add_gradient(phi.atoms[j], dp.row(j));
        omega.add_gradient(psi.atoms[j], dq.row(j));
        omega.add_gradient(om.atoms[j], dw.row(j));
      }
    }
  }
};

}  // namespace detail
}  // namespace tmol::score::backbone_torsion::potentials
