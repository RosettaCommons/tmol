#pragma once

#include <tmol/score/backbone_torsion/potentials/params_types.hh>
#include <tmol/score/backbone_torsion/potentials/potentials.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/rotamer_correlation.hh>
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

// A backward pass supplies only the upstream weight. The fused forward
// pass may share both output channels. Widen sums, never derivative math.
template <typename Real, typename GradReal, Device D>
struct Term {
  Real weight;
  TensorAccessor<Vec<GradReal, 3>, 1, D> gradient;

  TMOL_DEVICE_FUNC void add_gradient(int atom, Vec<GradReal, 3> value) const {
#pragma unroll
    for (int axis = 0; axis < 3; ++axis)
      common::accumulate<D, GradReal>::add(gradient[atom][axis], value[axis]);
  }

  TMOL_DEVICE_FUNC void add_real_gradient(
      int atom, Vec<Real, 3> const& value) const {
#pragma unroll
    for (int axis = 0; axis < 3; ++axis)
      common::accumulate<D, GradReal>::add(
          gradient[atom][axis], GradReal(value[axis]));
  }
};

// Equivalent to common::dihedral_angle<Real>::V, using the identity
// -G . ((F x G) x (H x G)) / |G| = (A . H) * |G| to avoid a cross product
// and division per dihedral while preserving the -0 / NaN conventions.
template <typename Real>
TMOL_DEVICE_FUNC Real dihedral_from_normals(
    Vec<Real, 3> const& A,
    Vec<Real, 3> const& B,
    Vec<Real, 3> const& neg_H,
    Real norm_G) {
  Real sine = -(A.dot(neg_H)) * norm_G;
  if (sine == Real(0)) sine = -Real(0);
  Real const cosine = A.dot(B);
  if (portable::math::isnan(sine) || portable::math::isnan(cosine))
    return Real(0);
  return portable::math::atan2(sine, cosine);
}

template <typename Real>
TMOL_DEVICE_FUNC Real dihedral_v(
    Vec<Real, 3> const& I,
    Vec<Real, 3> const& J,
    Vec<Real, 3> const& K,
    Vec<Real, 3> const& L) {
  auto const F = I - J;
  auto const G = J - K;
  auto const H = L - K;
  return dihedral_from_normals(F.cross(G), H.cross(G), K - L, G.norm());
}

// Warp-coalesced atomic gradient emission for sparse rotamer scoring, where
// consecutive pairs share the same lower/residue-i backbone atoms.
template <typename Real, typename GradReal, Device D>
TMOL_DEVICE_FUNC void add_warp_coalesced_gradient(
    Term<Real, GradReal, D> const& out,
    int dst,
    bool ok,
    Vec<Real, 3> grad,
    bool is_head,
    bool need_reduce,
    int run_rem,
    unsigned warp_mask) {
#ifdef __CUDA_ARCH__
  if (!__any_sync(warp_mask, ok)) return;
  GradReal gx = ok ? GradReal(grad[0]) : GradReal(0);
  GradReal gy = ok ? GradReal(grad[1]) : GradReal(0);
  GradReal gz = ok ? GradReal(grad[2]) : GradReal(0);
  if (need_reduce) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      GradReal const ox = __shfl_down_sync(warp_mask, gx, offset);
      GradReal const oy = __shfl_down_sync(warp_mask, gy, offset);
      GradReal const oz = __shfl_down_sync(warp_mask, gz, offset);
      if (offset < run_rem) {
        gx += ox;
        gy += oy;
        gz += oz;
      }
    }
    if (is_head && dst >= 0
        && (gx != GradReal(0) || gy != GradReal(0) || gz != GradReal(0)))
      out.add_gradient(dst, {gx, gy, gz});
  } else if (ok) {
    out.add_gradient(dst, {gx, gy, gz});
  }
#else
  (void)is_head;
  (void)need_reduce;
  (void)run_rem;
  (void)warp_mask;
  if (ok) out.add_real_gradient(dst, grad);
#endif
}

template <bool Coalesce, typename Output, typename Fn0, typename Fn1>
TMOL_DEVICE_FUNC void emit_atom_gradient_pair(
    int atom,
    Output const& out0,
    bool ok0,
    Fn0&& grad0,
    Output const& out1,
    bool ok1,
    Fn1&& grad1,
    bool merged,
    int lane,
    int warp_n,
    unsigned warp_mask) {
  if constexpr (Coalesce) {
#ifdef __CUDA_ARCH__
    int const dst = (ok0 || (!merged && ok1)) ? atom : -1;
    if (!__any_sync(warp_mask, dst >= 0)) return;
    int const prev = __shfl_up_sync(warp_mask, dst, 1);
    bool const is_head = (lane == 0) || (dst != prev);
    unsigned const heads = __ballot_sync(warp_mask, is_head);
    bool const need_reduce = (heads != warp_mask);
    int run_rem = 1;
    if (need_reduce) {
      unsigned const above = (heads >> lane) >> 1;
      run_rem = above ? __ffs(above) : (warp_n - lane);
    }
    add_warp_coalesced_gradient(
        out0, dst, ok0, grad0(), is_head, need_reduce, run_rem, warp_mask);
    if (!merged) {
      add_warp_coalesced_gradient(
          out1, dst, ok1, grad1(), is_head, need_reduce, run_rem, warp_mask);
    }
#else
    (void)lane;
    (void)warp_n;
    (void)warp_mask;
    if (ok0) out0.add_real_gradient(atom, grad0());
    if (!merged && ok1) out1.add_real_gradient(atom, grad1());
#endif
  } else {
    (void)lane;
    (void)warp_n;
    (void)warp_mask;
    if (ok0) out0.add_real_gradient(atom, grad0());
    if (!merged && ok1) out1.add_real_gradient(atom, grad1());
  }
}

// Blondel/Karplus torsion gradient without recomputing atan2.
template <bool Coalesce, typename Real, typename Int, typename Output, Device D>
TMOL_DEVICE_FUNC void add_dihedral_gradient(
    TView<Vec<Real, 3>, 1, D> coords,
    Vec<Int, 4> const& atoms,
    Output const& out0,
    Real scale0,
    Output const& out1,
    Real scale1,
    bool merged,
    bool lane_active,
    int lane = 0,
    int warp_n = 1,
    unsigned warp_mask = 1u) {
  bool const active = lane_active && (scale0 != Real(0) || scale1 != Real(0));
  Vec<Real, 3> A{}, B{};
  Real norm_G = Real(0), q = Real(0), r = Real(0);
  if (active) {
    auto const I = coords[atoms[0]];
    auto const J = coords[atoms[1]];
    auto const K = coords[atoms[2]];
    auto const L = coords[atoms[3]];
    auto const F = I - J;
    auto const G = J - K;
    auto const H = L - K;
    auto const cA = F.cross(G);
    auto const cB = H.cross(G);
    norm_G = G.norm();
    Real const inv_norm_G = Real(1) / norm_G;
    A = cA * (Real(1) / cA.dot(cA));
    B = cB * (Real(1) / cB.dot(cB));
    q = F.dot(G) * inv_norm_G;
    r = H.dot(G) * inv_norm_G;
  }
  bool const ok0 = active && (scale0 != Real(0));
  bool const ok1 = active && !merged && (scale1 != Real(0));
#pragma unroll 1
  for (int k = 0; k < 4; ++k) {
    int const atom = (k == 0)   ? atoms[0]
                     : (k == 1) ? atoms[1]
                     : (k == 2) ? atoms[2]
                                : atoms[3];
    Vec<Real, 3> d{};
    if (active) {
      if (k == 0)
        d = (-norm_G) * A;
      else if (k == 1)
        d = (norm_G + q) * A - r * B;
      else if (k == 2)
        d = (-q) * A + (r - norm_G) * B;
      else
        d = norm_G * B;
    }
    emit_atom_gradient_pair<Coalesce>(
        atom,
        out0,
        ok0,
        [&]() { return ok0 ? (scale0 * d) : Vec<Real, 3>{}; },
        out1,
        ok1,
        [&]() { return ok1 ? (scale1 * d) : Vec<Real, 3>{}; },
        merged,
        lane,
        warp_n,
        warp_mask);
  }
}

// Coalesced Blondel/Karplus gradient for a canonical 6-atom backbone chain
// (C_{i-1}, N_i, CA_i, C_i, N_{i+1}, CA_{i+1}) shared by phi, psi, and omega.
// Reuses the 4 adjacent bond-plane normals (normalized by 1/|c|^2) and emits
// at most 6 atom updates per output channel instead of 12.
template <bool Coalesce, typename Real, typename Output, Device D>
TMOL_DEVICE_FUNC void add_chain_gradient(
    TView<Vec<Real, 3>, 1, D> coords,
    int a0,
    int a1,
    int a2,
    int a3,
    int a4,
    int a5,
    Output const& out0,
    Real s0_phi,
    Real s0_psi,
    Real s0_om,
    Output const& out1,
    Real s1_phi,
    Real s1_psi,
    Real s1_om,
    bool merged,
    bool lane_active,
    int lane = 0,
    int warp_n = 1,
    unsigned warp_mask = 1u) {
  bool const need_phi = lane_active && (s0_phi != Real(0) || s1_phi != Real(0));
  bool const need_psi = lane_active && (s0_psi != Real(0) || s1_psi != Real(0));
  bool const need_om = lane_active && (s0_om != Real(0) || s1_om != Real(0));
  Vec<Real, 3> u0{}, u1{}, u2{}, u3{};
  Real n1 = Real(0), n2 = Real(0), n3 = Real(0);
  Real q0 = Real(0), r0 = Real(0);
  Real q1 = Real(0), r1 = Real(0);
  Real q2 = Real(0), r2 = Real(0);
  if (need_phi || need_psi || need_om) {
    auto const P0 = coords[a0];
    auto const P1 = coords[a1];
    auto const P2 = coords[a2];
    auto const P3 = coords[a3];
    auto const P4 = coords[a4];
    auto const P5 = coords[a5];
    auto const v0 = P0 - P1;
    auto const v1 = P1 - P2;
    auto const v2 = P2 - P3;
    auto const v3 = P3 - P4;
    auto const v4 = P4 - P5;
    auto const c0 = v0.cross(v1);
    auto const c1 = v1.cross(v2);
    auto const c2 = v2.cross(v3);
    auto const c3 = v3.cross(v4);
    if (need_phi) u0 = c0 * (Real(1) / c0.dot(c0));
    if (need_phi || need_psi) u1 = c1 * (Real(1) / c1.dot(c1));
    if (need_psi || need_om) u2 = c2 * (Real(1) / c2.dot(c2));
    if (need_om) u3 = c3 * (Real(1) / c3.dot(c3));
    Real const d12 = v1.dot(v2);
    Real const d23 = v2.dot(v3);
    if (need_phi) {
      n1 = v1.norm();
      Real const inv_n1 = Real(1) / n1;
      q0 = v0.dot(v1) * inv_n1;
      r0 = -d12 * inv_n1;
    }
    if (need_psi) {
      n2 = v2.norm();
      Real const inv_n2 = Real(1) / n2;
      q1 = d12 * inv_n2;
      r1 = -d23 * inv_n2;
    }
    if (need_om) {
      n3 = v3.norm();
      Real const inv_n3 = Real(1) / n3;
      q2 = d23 * inv_n3;
      r2 = -v3.dot(v4) * inv_n3;
    }
  }
  auto atom_grad = [&](int k, Real sp, Real sq, Real so) -> Vec<Real, 3> {
    if (k == 0) return (-sp * n1) * u0;
    if (k == 1) return (sp * (n1 + q0)) * u0 + (-sp * r0 - sq * n2) * u1;
    if (k == 2)
      return (-sp * q0) * u0 + (sp * (r0 - n1) + sq * (n2 + q1)) * u1
             + (-sq * r1 - so * n3) * u2;
    if (k == 3)
      return (sp * n1 - sq * q1) * u1 + (sq * (r1 - n2) + so * (n3 + q2)) * u2
             + (-so * r2) * u3;
    if (k == 4) return (sq * n2 - so * q2) * u2 + (so * (r2 - n3)) * u3;
    return (so * n3) * u3;
  };
  bool const ch0_any =
      lane_active
      && (s0_phi != Real(0) || s0_psi != Real(0) || s0_om != Real(0));
  bool const ch1_any =
      lane_active && !merged
      && (s1_phi != Real(0) || s1_psi != Real(0) || s1_om != Real(0));
#pragma unroll 1
  for (int k = 0; k < 6; ++k) {
    int const atom = (k == 0)   ? a0
                     : (k == 1) ? a1
                     : (k == 2) ? a2
                     : (k == 3) ? a3
                     : (k == 4) ? a4
                                : a5;
    bool const ok0 = ch0_any
                     && ((k == 0)   ? (s0_phi != Real(0))
                         : (k == 1) ? (s0_phi != Real(0) || s0_psi != Real(0))
                         : (k == 4) ? (s0_psi != Real(0) || s0_om != Real(0))
                         : (k == 5) ? (s0_om != Real(0))
                                    : true);
    bool const ok1 = ch1_any
                     && ((k == 0)   ? (s1_phi != Real(0))
                         : (k == 1) ? (s1_phi != Real(0) || s1_psi != Real(0))
                         : (k == 4) ? (s1_psi != Real(0) || s1_om != Real(0))
                         : (k == 5) ? (s1_om != Real(0))
                                    : true);
    emit_atom_gradient_pair<Coalesce>(
        atom,
        out0,
        ok0,
        [&]() {
          return ok0 ? atom_grad(k, s0_phi, s0_psi, s0_om) : Vec<Real, 3>{};
        },
        out1,
        ok1,
        [&]() {
          return ok1 ? atom_grad(k, s1_phi, s1_psi, s1_om) : Vec<Real, 3>{};
        },
        merged,
        lane,
        warp_n,
        warp_mask);
  }
}

template <typename Int, Device D, bool HasRotamers>
struct LockstepViews {};

template <typename Int, Device D>
struct LockstepViews<Int, D, true> {
  TView<Int, 2, D> groups{};
  TView<Int, 1, D> rotamer_types{};
};

template <typename Real, typename Int, Device D, bool HasRotamers = true>
struct BackboneInputs : LockstepViews<Int, D, HasRotamers> {
  TView<Vec<Real, 3>, 1, D> coords;
  TView<Int, 1, D> offsets;
  TView<Int, 2, D> first_rot, first_type;
  TView<Vec<Int, 2>, 3, D> connections;
  BackboneTables<Real, Int, D> tables;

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

  TMOL_DEVICE_FUNC int resolve_atom(
      int pose,
      Block a,
      Block b,
      int a_offset,
      int b_offset,
      UnresolvedAtomID<Int> uaid) const {
    if (uaid.atom_id != -1) {
      return a_offset >= 0 ? a_offset + uaid.atom_id : -1;
    }
    int const conn = uaid.conn_id;
    if (conn < 0 || conn >= connections.size(2)) return -1;
    auto const& connection = connections[pose][a.index][conn];
    int const other_block = connection[0];
    if (other_block < 0) return -1;
    int const other_conn = connection[1];
    int const sep = uaid.n_bonds_from_conn;
    if (other_conn < 0 || other_conn >= tables.downstream.size(1) || sep < 0
        || sep >= tables.downstream.size(2)) {
      return -1;
    }
    if (other_block == b.index) {
      if (b_offset < 0 || b.type < 0) return -1;
      int const idx = tables.downstream[b.type][other_conn][sep];
      return idx < 0 ? -1 : b_offset + idx;
    }
    int other_rot = first_rot[pose][other_block];
    int other_type = first_type[pose][other_block];
    if (other_rot < 0 || other_type < 0) return -1;
    if constexpr (HasRotamers) {
      int source_block = -1;
      int source_rot = -1;
      if (common::same_rotamer_group(
              this->groups, pose, other_block, a.index)) {
        source_block = a.index;
        source_rot = a.rotamer;
      } else if (
          common::same_rotamer_group(
              this->groups, pose, other_block, b.index)) {
        source_block = b.index;
        source_rot = b.rotamer;
      }
      if (source_block >= 0) {
        other_rot += source_rot - first_rot[pose][source_block];
        other_type = this->rotamer_types[other_rot];
        if (other_type < 0) return -1;
      }
    }
    int const idx = tables.downstream[other_type][other_conn][sep];
    return idx < 0 ? -1 : offsets[other_rot] + idx;
  }

  TMOL_DEVICE_FUNC bool resolve_atoms(
      int pose,
      Block a,
      Block b,
      int a_offset,
      int b_offset,
      int start,
      Vec<Int, 4>& atoms) const {
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
      int const id = resolve_atom(
          pose, a, b, a_offset, b_offset, tables.atoms[a.type][start + i]);
      // Includes the {-1, -1, ...} sentinel for an undefined torsion.
      if (id < 0) return false;
      if (i == 0)
        atoms[0] = id;
      else if (i == 1)
        atoms[1] = id;
      else if (i == 2)
        atoms[2] = id;
      else
        atoms[3] = id;
    }
    return true;
  }

  template <
      bool Backward,
      bool Derivatives,
      bool Coalesce = false,
      typename EnergyReal,
      typename Output>
  TMOL_DEVICE_FUNC void score(
      int pose,
      Block a,
      Block b,
      Output rama,
      Output omega,
      EnergyReal& e_rama,
      EnergyReal& e_omega,
      bool active = true,
      int lane = 0,
      int warp_n = 1,
      unsigned warp_mask = 1u) const {
    int r = -1, o = -1;
    bool eval_rama = false;
    bool eval_omega = false;
    if (active) {
      int const prepro = tables.is_pro[b.type];
      r = tables.rama_index[a.type][prepro];
      o = tables.omega_index[a.type][prepro];
      eval_rama = (r >= 0) && (!Backward || rama.weight != Real(0));
      eval_omega = (o >= 0) && (!Backward || omega.weight != Real(0));
    }
    if constexpr (Coalesce) {
#ifdef __CUDA_ARCH__
      if (!__any_sync(warp_mask, eval_rama || eval_omega)) return;
#else
      if (!eval_rama && !eval_omega) return;
#endif
    } else {
      if (!eval_rama && !eval_omega) return;
    }

    int const a_offset =
        (eval_rama || eval_omega) && a.rotamer >= 0 ? offsets[a.rotamer] : -1;
    int const b_offset =
        (eval_rama || eval_omega) && b.rotamer >= 0 ? offsets[b.rotamer] : -1;

    Vec<Int, 4> phi_atoms{}, psi_atoms{}, om_atoms{};
    bool const valid =
        (eval_rama || eval_omega)
        && resolve_atoms(pose, a, b, a_offset, b_offset, 0, phi_atoms)
        && resolve_atoms(pose, a, b, a_offset, b_offset, 4, psi_atoms);
    bool const has_om =
        eval_omega
        && resolve_atoms(pose, a, b, a_offset, b_offset, 8, om_atoms);
    bool const chain =
        valid && has_om && phi_atoms[1] == psi_atoms[0]
        && phi_atoms[2] == psi_atoms[1] && phi_atoms[3] == psi_atoms[2]
        && psi_atoms[1] == om_atoms[0] && psi_atoms[2] == om_atoms[1]
        && psi_atoms[3] == om_atoms[2];
    Real phi_val = Real(0), psi_val = Real(0), om_val = Real(0);
    if (chain) {
      auto const P0 = coords[phi_atoms[0]];
      auto const P1 = coords[phi_atoms[1]];
      auto const P2 = coords[phi_atoms[2]];
      auto const P3 = coords[phi_atoms[3]];
      auto const P4 = coords[psi_atoms[3]];
      auto const P5 = coords[om_atoms[3]];
      auto const v0 = P0 - P1;
      auto const v1 = P1 - P2;
      auto const v2 = P2 - P3;
      auto const v3 = P3 - P4;
      auto const v4 = P4 - P5;
      auto const c0 = v0.cross(v1);
      auto const c1 = v1.cross(v2);
      auto const c2 = v2.cross(v3);
      auto const c3 = v3.cross(v4);
      phi_val = dihedral_from_normals(c0, c1, v2, v1.norm());
      psi_val = dihedral_from_normals(c1, c2, v3, v2.norm());
      om_val = dihedral_from_normals(c2, c3, v4, v3.norm());
    } else {
      if (valid) {
        phi_val = dihedral_v(
            coords[phi_atoms[0]],
            coords[phi_atoms[1]],
            coords[phi_atoms[2]],
            coords[phi_atoms[3]]);
        psi_val = dihedral_v(
            coords[psi_atoms[0]],
            coords[psi_atoms[1]],
            coords[psi_atoms[2]],
            coords[psi_atoms[3]]);
      }
      if (has_om) {
        om_val = dihedral_v(
            coords[om_atoms[0]],
            coords[om_atoms[1]],
            coords[om_atoms[2]],
            coords[om_atoms[3]]);
      }
    }

    Real dphi_rama = Real(0), dpsi_rama = Real(0);
    Real dphi_omega = Real(0), dpsi_omega = Real(0);
    Vec<Real, 2> dgrid{};
    if (valid && eval_rama) {
      auto const& params = tables.rama_params[r];
      Real const inv_step0 = Real(1) / params.bbsteps[0];
      Real const inv_step1 = Real(1) / params.bbsteps[1];
      Vec<Real, 2> const pos{
          (phi_val - params.bbstarts[0]) * inv_step0,
          (psi_val - params.bbstarts[1]) * inv_step1};
      Real const val =
          sample<Derivatives, !Backward, Int>(tables.rama[r], pos, dgrid);
      if constexpr (!Backward) {
        e_rama += EnergyReal(val) * EnergyReal(rama.weight);
      }
      if constexpr (Derivatives) {
        dphi_rama = (dgrid[0] * inv_step0) * rama.weight;
        dpsi_rama = (dgrid[1] * inv_step1) * rama.weight;
      }
    }

    Real s_om = Real(0);
    if (has_om) {
      Real const pi = portable::math::pi<Real>();
      Real dangle = Real(0);
      Real val;
      if (!valid || (om_val > -Real(0.5) * pi && om_val < Real(0.5) * pi)) {
        val = simple_omega<Derivatives, !Backward>(om_val, dangle);
      } else {
        auto const& params = tables.omega_params[o];
        Real const inv_step0 = Real(1) / params.bbsteps[0];
        Real const inv_step1 = Real(1) / params.bbsteps[1];
        Vec<Real, 2> const pos{
            (phi_val - params.bbstarts[0]) * inv_step0,
            (psi_val - params.bbstarts[1]) * inv_step1};
        val = trans_omega<Derivatives, !Backward, Int>(
            om_val, tables.omega[o], pos, dgrid, dangle);
        if constexpr (Derivatives) {
          dphi_omega = (dgrid[0] * inv_step0) * omega.weight;
          dpsi_omega = (dgrid[1] * inv_step1) * omega.weight;
        }
      }
      if constexpr (!Backward) {
        e_omega += EnergyReal(val) * EnergyReal(omega.weight);
      }
      if constexpr (Derivatives) {
        s_om = dangle * omega.weight;
      }
    }

    if constexpr (Derivatives) {
      bool const merged = (rama.gradient.data() == omega.gradient.data());
      Real const s0_phi =
          valid ? (merged ? (dphi_rama + dphi_omega) : dphi_rama) : Real(0);
      Real const s1_phi = (valid && !merged) ? dphi_omega : Real(0);
      Real const s0_psi =
          valid ? (merged ? (dpsi_rama + dpsi_omega) : dpsi_rama) : Real(0);
      Real const s1_psi = (valid && !merged) ? dpsi_omega : Real(0);
      Real const s0_om = merged ? s_om : Real(0);
      Real const s1_om = merged ? Real(0) : s_om;
      bool const any_grad =
          (s0_phi != Real(0) || s1_phi != Real(0) || s0_psi != Real(0)
           || s1_psi != Real(0) || s0_om != Real(0) || s1_om != Real(0));
      bool const run_chain = chain && any_grad;
      bool const run_fallback = !chain && any_grad;
      bool do_chain = run_chain;
      bool do_fallback = run_fallback;
      if constexpr (Coalesce) {
#ifdef __CUDA_ARCH__
        do_chain = __any_sync(warp_mask, run_chain);
        do_fallback = __any_sync(warp_mask, run_fallback);
#endif
      }
      if (do_chain) {
        add_chain_gradient<Coalesce>(
            coords,
            phi_atoms[0],
            phi_atoms[1],
            phi_atoms[2],
            phi_atoms[3],
            psi_atoms[3],
            om_atoms[3],
            rama,
            s0_phi,
            s0_psi,
            s0_om,
            omega,
            s1_phi,
            s1_psi,
            s1_om,
            merged,
            run_chain,
            lane,
            warp_n,
            warp_mask);
      }
      if (do_fallback) {
#pragma unroll 1
        for (int t = 0; t < 3; ++t) {
          Real const s0 = (t == 0) ? s0_phi : (t == 1) ? s0_psi : s0_om;
          Real const s1 = (t == 0) ? s1_phi : (t == 1) ? s1_psi : s1_om;
          bool const need = run_fallback && (s0 != Real(0) || s1 != Real(0));
          if constexpr (Coalesce) {
#ifdef __CUDA_ARCH__
            if (!__any_sync(warp_mask, need)) continue;
#else
            if (!need) continue;
#endif
          } else {
            if (!need) continue;
          }
          Vec<Int, 4> const atoms = (t == 0)   ? phi_atoms
                                    : (t == 1) ? psi_atoms
                                               : om_atoms;
          add_dihedral_gradient<Coalesce>(
              coords,
              atoms,
              rama,
              s0,
              omega,
              s1,
              merged,
              run_fallback,
              lane,
              warp_n,
              warp_mask);
        }
      }
    }
  }
};

}  // namespace detail
}  // namespace tmol::score::backbone_torsion::potentials
