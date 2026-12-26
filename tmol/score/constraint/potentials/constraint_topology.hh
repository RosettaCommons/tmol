#pragma once
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/geom.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/rotamer_correlation.hh>
namespace tmol::score::constraint::potentials {
using tmol::portable::Vec;
// Structural inputs only. Parameters and custom callbacks stay with the
// frontend, which gathers their rows through the returned source indices.
// Expanded ordering preserves the mature two-body rows followed by one-body
// rows; the first block's local conformer index advances fastest. This entry
// does not add support for three-body constraints. Nonempty group metadata
// requires validated equal active conformer counts within each coupled group.
template <typename Int, tmol::Device D>
struct ConstraintCandidateTopology {
  TView<Vec<Int, 3>, 2, D> atoms;
  TView<Int, 1, D> n_unique, coordinate_offsets;
  TView<Vec<Int, 3>, 1, D> unique_blocks;
  TView<Int, 2, D> n_conformers, first_conformer;
  TView<Int, 2, D> lockstep_group_for_block;
};
template <template <tmol::Device> class Ops, tmol::Device D, typename Int>
void constraint_candidate_count_native(
    ContextManager& mgr,
    ConstraintCandidateTopology<Int, D> ctx,
    TView<int64_t, 1, D> counts) {
  LAUNCH_BOX_128;
  int const n = ctx.atoms.size(0);
  auto count = [ctx, n, counts] TMOL_DEVICE_FUNC(int row) {
    int const source = row % n, phase = row / n;
    int const body = ctx.n_unique[source];
    auto const blocks = ctx.unique_blocks[source];
    int64_t total = 0;
    if ((phase == 0 && body == 2) || (phase == 1 && body == 1)) {
      total = ctx.n_conformers[blocks[0]][blocks[1]];
      if (body == 2) {
        Int const other = ctx.n_conformers[blocks[0]][blocks[2]];
        bool const coupled = common::same_rotamer_group(
            ctx.lockstep_group_for_block, blocks[0], blocks[1], blocks[2]);
        total *= coupled && other > 0 ? 1 : other;
      }
    }
    counts[row] = total;
  };
  Ops<D>::template forall<launch_t>(mgr, 2 * n, count);
}
template <
    template <tmol::Device> class Ops,
    tmol::Device D,
    typename Int,
    typename Index>
void constraint_candidate_fill_native(
    ContextManager& mgr,
    ConstraintCandidateTopology<Int, D> ctx,
    bool expanded,
    TView<int64_t, 1, D> offsets,
    TView<Int, 1, D> owners,
    TView<Int, 1, D> source_rows,
    TView<Vec<Int, 4>, 1, D> atom_indices,
    TView<Vec<Index, 3>, 1, D> sparse_indices) {
  LAUNCH_BOX_128;
  int const n = ctx.atoms.size(0);
  auto fill = [ctx,
               expanded,
               offsets,
               owners,
               source_rows,
               atom_indices,
               sparse_indices,
               n] TMOL_DEVICE_FUNC(int output) {
    Int const owner = expanded ? owners[output] : Int(output);
    Int const source = expanded ? owner % n : owner;
    source_rows[output] = source;
    auto const blocks = ctx.unique_blocks[source];
    if (!expanded) {
      sparse_indices[output] = Vec<Index, 3>{blocks[0], blocks[1], blocks[2]};
      for (int a = 0; a < 4; ++a) {
        auto const atom = ctx.atoms[source][a];
        // Preserve Python indexing for unused padded atom slots. Callbacks
        // define how many of the four slots are physically meaningful.
        Int const pose =
            atom[0] < 0 ? ctx.first_conformer.size(0) + atom[0] : atom[0];
        Int const block =
            atom[1] < 0 ? ctx.first_conformer.size(1) + atom[1] : atom[1];
        Int rot = ctx.first_conformer[pose][block];
        if (rot < 0) rot += ctx.coordinate_offsets.size(0);
        atom_indices[output][a] = ctx.coordinate_offsets[rot] + atom[2];
      }
      return;
    }
    int64_t const local = int64_t(output) - offsets[owner];
    bool const two = ctx.n_unique[source] == 2;
    Int const n_first = ctx.n_conformers[blocks[0]][blocks[1]];
    bool const coupled =
        two
        && common::same_rotamer_group(
            ctx.lockstep_group_for_block, blocks[0], blocks[1], blocks[2]);
    Int const first = ctx.first_conformer[blocks[0]][blocks[1]]
                      + (two && !coupled ? local % n_first : local);
    Int const second = two ? ctx.first_conformer[blocks[0]][blocks[2]]
                                 + (coupled ? local : local / n_first)
                           : first;
    sparse_indices[output] = Vec<Index, 3>{blocks[0], first, second};
    for (int a = 0; a < 4; ++a) {
      auto const atom = ctx.atoms[source][a];
      bool const on_first = atom[1] == ctx.atoms[source][0][1];
      Int const offset = on_first
                             ? ctx.coordinate_offsets[first]
                             : (two ? ctx.coordinate_offsets[second] : Int(0));
      atom_indices[output][a] = offset + atom[2];
    }
  };
  Ops<D>::template forall<launch_t>(mgr, source_rows.size(0), fill);
}

template <template <tmol::Device> class Ops, tmol::Device D, typename Real>
void launch_torsion_angle_native(
    ContextManager& mgr,
    TView<portable::Vec<Real, 3>, 2, D> coords,
    TView<Real, 2, D> value,
    TView<portable::Vec<Real, 3>, 3, D> deriv,
    bool compute_derivs) {
  int const count = coords.size(0);
  LAUNCH_BOX_128;
  Ops<D>::template forall_independent<launch_t>(
      mgr, count, [=] TMOL_DEVICE_FUNC(int i) {
        using Angle = score::common::weighted_dihedral<Real>;
        auto const x = coords[i];
        typename Angle::V_dV_T res;
        if (compute_derivs) {
          res = Angle::V_dV(x[0], x[1], x[2], x[3]);
          for (int a = 0; a < 4; ++a) {
            deriv[0][i][a] = res.dangle[a];
            deriv[1][i][a] = res.dweight[a];
          }
        } else {
          res.value = Angle::V(x[0], x[1], x[2], x[3]);
        }
        value[0][i] = res.value.angle;
        value[1][i] = res.value.weight;
      });
}

enum ConstraintOpcode : int32_t {
  CONSTRAINT_HARMONIC = 0,
  CONSTRAINT_HARMONIC_ANGLE = 1,
  CONSTRAINT_HARMONIC_COORDINATE = 2,
  CONSTRAINT_BOUNDED = 3,
  CONSTRAINT_CIRCULAR_HARMONIC = 4,
  CONSTRAINT_COORDINATE_FLATBOTTOM = 5,
  CONSTRAINT_BOUNDED_WITH_CUTOFF = 6,
};

template <tmol::Device D, typename GradReal, typename Real>
TMOL_DEVICE_FUNC void accumulate_constraint_grad(
    TView<Vec<GradReal, 3>, 2, D> dV_dx, int atom_ind, Vec<Real, 3> const& g) {
  score::common::accumulate<D, Vec<GradReal, 3>>::add(
      dV_dx[0][atom_ind],
      Vec<GradReal, 3>{GradReal(g[0]), GradReal(g[1]), GradReal(g[2])});
}

// Native WholePosePlan kernel for the six stock differentiable constraints in
// tmol_core/scoring/constraints.py. Custom Python callbacks stay outside the
// fused plan.
template <
    template <tmol::Device> class Ops,
    tmol::Device D,
    typename Real,
    typename Int,
    typename EnergyReal = Real,
    typename GradReal = Real>
void launch_constraint_plan_native(
    ContextManager& mgr,
    TView<Vec<Real, 3>, 1, D> coords,
    TView<Int, 1, D> opcodes,
    TView<Int, 1, D> poses,
    TView<Vec<Int, 4>, 1, D> atoms,
    TView<Real, 2, D> params,
    TView<Real, 1, D> weights,
    bool compute_derivs,
    EnergyReal* energy_out,
    TView<Vec<GradReal, 3>, 2, D> dV_dx) {
  int const count = opcodes.size(0);
  if (count <= 0) return;
  LAUNCH_BOX_128;
  auto eval = [=] TMOL_DEVICE_FUNC(int i) {
    Real const w = weights[0];
    if (w == Real(0)) return;
    int const op = int(opcodes[i]);
    int const pose = int(poses[i]);
    auto const a = atoms[i];
    auto const p = params[i];
    Real energy = Real(0);

    switch (op) {
      case CONSTRAINT_HARMONIC: {
        Vec<Real, 3> const diff = coords[a[0]] - coords[a[1]];
        Real const dist = diff.norm();
        Real const z = (dist - p[0]) / p[1];
        energy = z * z;
        if (compute_derivs && dist > Real(0)) {
          Vec<Real, 3> const g = ((Real(2) * z / p[1]) * w / dist) * diff;
          accumulate_constraint_grad<D, GradReal, Real>(dV_dx, a[0], g);
          accumulate_constraint_grad<D, GradReal, Real>(dV_dx, a[1], -g);
        }
        break;
      }
      case CONSTRAINT_HARMONIC_ANGLE: {
        Vec<Real, 3> const u = coords[a[0]] - coords[a[1]];
        Vec<Real, 3> const v = coords[a[2]] - coords[a[1]];
        Vec<Real, 3> const c = u.cross(v);
        Real const y = c.norm();
        Real const x = u.dot(v);
        bool const collapsed = (x == Real(0) && y == Real(0));
        Real const angle =
            collapsed ? Real(0) : tmol::portable::math::atan2(y, x);
        Real const z = (angle - p[0]) / p[1];
        energy = z * z;
        if (compute_derivs && !collapsed && y > Real(0)) {
          Real const r2 = x * x + y * y;
          Real const dE_dangle = (Real(2) * z / p[1]) * w;
          Real const dE_dx = dE_dangle * (-y / r2);
          Real const dE_dy = dE_dangle * (x / r2);
          Vec<Real, 3> const dE_dc = (dE_dy / y) * c;
          Vec<Real, 3> const du = dE_dx * v + v.cross(dE_dc);
          Vec<Real, 3> const dv = dE_dx * u + dE_dc.cross(u);
          accumulate_constraint_grad<D, GradReal, Real>(dV_dx, a[0], du);
          accumulate_constraint_grad<D, GradReal, Real>(
              dV_dx, a[1], -(du + dv));
          accumulate_constraint_grad<D, GradReal, Real>(dV_dx, a[2], dv);
        }
        break;
      }
      case CONSTRAINT_HARMONIC_COORDINATE: {
        Vec<Real, 3> const target{p[1], p[2], p[3]};
        Vec<Real, 3> const diff = coords[a[0]] - target;
        Real const dist = diff.norm();
        Real const z = (dist - p[0]) / p[4];
        energy = z * z;
        if (compute_derivs && dist > Real(0)) {
          Vec<Real, 3> const g = ((Real(2) * z / p[4]) * w / dist) * diff;
          accumulate_constraint_grad<D, GradReal, Real>(dV_dx, a[0], g);
        }
        break;
      }
      case CONSTRAINT_BOUNDED:
      case CONSTRAINT_BOUNDED_WITH_CUTOFF: {
        Real const lb = p[0], ub = p[1], sd = p[2], rswitch = p[3];
        Vec<Real, 3> const diff = coords[a[0]] - coords[a[1]];
        Real const dist = diff.norm();
        Real const upper_cut =
            (op == CONSTRAINT_BOUNDED_WITH_CUTOFF && params.size(1) >= 5)
                ? p[4]
                : ub + Real(0.5) * sd;
        Real const rswitch_sq =
            (op == CONSTRAINT_BOUNDED_WITH_CUTOFF && params.size(1) >= 6)
                ? p[5]
                : rswitch * rswitch;
        Real dE_ddist = Real(0);
        if (dist > upper_cut) {
          energy = Real(2) * rswitch * ((dist - ub) / sd) - rswitch_sq;
          dE_ddist = Real(2) * rswitch / sd;
        } else if (dist > ub) {
          Real const z = (dist - ub) / sd;
          energy = z * z;
          dE_ddist = Real(2) * z / sd;
        } else if (dist < lb) {
          Real const z = (lb - dist) / sd;
          energy = z * z;
          dE_ddist = Real(-2) * z / sd;
        }
        if (compute_derivs && dist > Real(0) && dE_ddist != Real(0)) {
          Vec<Real, 3> const g = (dE_ddist * w / dist) * diff;
          accumulate_constraint_grad<D, GradReal, Real>(dV_dx, a[0], g);
          accumulate_constraint_grad<D, GradReal, Real>(dV_dx, a[1], -g);
        }
        break;
      }
      case CONSTRAINT_CIRCULAR_HARMONIC: {
        using Angle = score::common::weighted_dihedral<Real>;
        typename Angle::V_dV_T res;
        if (compute_derivs) {
          res = Angle::V_dV(
              coords[a[0]], coords[a[1]], coords[a[2]], coords[a[3]]);
        } else {
          res.value =
              Angle::V(coords[a[0]], coords[a[1]], coords[a[2]], coords[a[3]]);
        }
        Real const angle = res.value.angle;
        Real const wt = res.value.weight;
        Real const two_pi = Real(2) * tmol::portable::math::pi<Real>();
        Real const delta = angle - p[0];
        Real const turns = delta / two_pi;
        Real const sgn =
            turns > Real(0) ? Real(1) : (turns < Real(0) ? Real(-1) : Real(0));
        Real const shifted = turns + sgn * Real(0.5);
        Real const rounded = shifted >= Real(0)
                                 ? tmol::portable::math::floor(shifted)
                                 : tmol::portable::math::ceil(shifted);
        Real const nearest = angle - rounded * two_pi;
        Real const z = (nearest - p[0]) / p[1];
        Real const term = z * z + p[2];
        energy = wt * term;
        if (compute_derivs) {
          Real const dE_dangle = wt * (Real(2) * z / p[1]) * w;
          Real const dE_dwt = term * w;
          for (int k = 0; k < 4; ++k) {
            accumulate_constraint_grad<D, GradReal, Real>(
                dV_dx,
                a[k],
                dE_dangle * res.dangle[k] + dE_dwt * res.dweight[k]);
          }
        }
        break;
      }
      case CONSTRAINT_COORDINATE_FLATBOTTOM: {
        Vec<Real, 3> const target{p[0], p[1], p[2]};
        Real const k = p[3], tol = p[4];
        Vec<Real, 3> const diff = coords[a[0]] - target;
        Real const dist = diff.norm();
        if (dist > tol) {
          Real const delta = dist - tol;
          energy = Real(0.5) * k * delta * delta;
          if (compute_derivs && dist > Real(0)) {
            Vec<Real, 3> const g = (k * delta * w / dist) * diff;
            accumulate_constraint_grad<D, GradReal, Real>(dV_dx, a[0], g);
          }
        }
        break;
      }
      default:
        break;
    }

    if (energy != Real(0)) {
      score::common::accumulate<D, EnergyReal>::add(
          energy_out[pose], EnergyReal(energy) * EnergyReal(w));
    }
  };
  Ops<D>::template forall<launch_t>(mgr, count, eval);
}
}  // namespace tmol::score::constraint::potentials
