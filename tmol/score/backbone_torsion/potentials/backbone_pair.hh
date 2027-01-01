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
    add_gradient(
        atom, {GradReal(value[0]), GradReal(value[1]), GradReal(value[2])});
  }
};

template <bool Coalesce>
TMOL_DEVICE_FUNC bool warp_any(bool cond, unsigned warp_mask) {
#ifdef __CUDA_ARCH__
  if constexpr (Coalesce) return __any_sync(warp_mask, cond);
#endif
  (void)warp_mask;
  return cond;
}

template <typename Real>
TMOL_DEVICE_FUNC Vec<Real, 3> inv_norm2_cross(
    Vec<Real, 3> const& a, Vec<Real, 3> const& b) {
  auto const c = a.cross(b);
  return c * (Real(1) / c.dot(c));
}

template <typename Real>
TMOL_DEVICE_FUNC Vec<Real, 2> backbone_grid_pos(
    RamaTableParams<Real> const& params,
    Real phi,
    Real psi,
    Vec<Real, 2>& inv_step) {
  inv_step = {Real(1) / params.bbsteps[0], Real(1) / params.bbsteps[1]};
  return {
      (phi - params.bbstarts[0]) * inv_step[0],
      (psi - params.bbstarts[1]) * inv_step[1]};
}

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

template <typename Real, typename Int, Device D>
TMOL_DEVICE_FUNC Real
dihedral_v(TView<Vec<Real, 3>, 1, D> coords, Vec<Int, 4> const& atoms) {
  return dihedral_v(
      coords[atoms[0]], coords[atoms[1]], coords[atoms[2]], coords[atoms[3]]);
}

struct WarpCtx {
  int lane = 0, warp_n = 1;
  unsigned mask = 1u;
};

template <typename Real>
struct TorsionGeom {
  Real n = Real(0), q = Real(0), r = Real(0);

  TMOL_DEVICE_FUNC static TorsionGeom make(
      Vec<Real, 3> const& g, Real dot_fg, Real dot_hg) {
    Real const n = g.norm();
    Real const inv_n = Real(1) / n;
    return {n, dot_fg * inv_n, dot_hg * inv_n};
  }
};

template <typename Real>
struct ChainGeom {
  Vec<Real, 3> u0{}, u1{}, u2{}, u3{};
  TorsionGeom<Real> t0{}, t1{}, t2{};
};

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
  Vec<GradReal, 3> g =
      ok ? Vec<GradReal,
               3>{GradReal(grad[0]), GradReal(grad[1]), GradReal(grad[2])}
         : Vec<GradReal, 3>{};
  if (need_reduce) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      Vec<GradReal, 3> o;
#pragma unroll
      for (int axis = 0; axis < 3; ++axis)
        o[axis] = __shfl_down_sync(warp_mask, g[axis], offset);
      if (offset < run_rem) g += o;
    }
    if (is_head && dst >= 0 && !g.isZero()) out.add_gradient(dst, g);
  } else if (ok) {
    out.add_gradient(dst, g);
  }
#else
  (void)is_head;
  (void)need_reduce;
  (void)run_rem;
  (void)warp_mask;
  if (ok) out.add_real_gradient(dst, grad);
#endif
}

template <bool Coalesce, typename Real, typename Output>
TMOL_DEVICE_FUNC void emit_atom_gradient_pair(
    int atom,
    Output const& out0,
    bool ok0,
    Vec<Real, 3> const& grad0,
    Output const& out1,
    bool ok1,
    Vec<Real, 3> const& grad1,
    bool merged,
    WarpCtx warp) {
#ifdef __CUDA_ARCH__
  if constexpr (Coalesce) {
    int const dst = (ok0 || (!merged && ok1)) ? atom : -1;
    if (!__any_sync(warp.mask, dst >= 0)) return;
    int const prev = __shfl_up_sync(warp.mask, dst, 1);
    bool const is_head = (warp.lane == 0) || (dst != prev);
    unsigned const heads = __ballot_sync(warp.mask, is_head);
    bool const need_reduce = (heads != warp.mask);
    int run_rem = 1;
    if (need_reduce) {
      unsigned const above = (heads >> warp.lane) >> 1;
      run_rem = above ? __ffs(above) : (warp.warp_n - warp.lane);
    }
    add_warp_coalesced_gradient(
        out0, dst, ok0, grad0, is_head, need_reduce, run_rem, warp.mask);
    if (!merged) {
      add_warp_coalesced_gradient(
          out1, dst, ok1, grad1, is_head, need_reduce, run_rem, warp.mask);
    }
    return;
  }
#endif
  (void)warp;
  if (ok0) out0.add_real_gradient(atom, grad0);
  if (!merged && ok1) out1.add_real_gradient(atom, grad1);
}

// Coordinate derivative at atom i (0..3) of a Blondel/Karplus torsion.
template <typename Real>
TMOL_DEVICE_FUNC Vec<Real, 3> torsion_atom_derivative(
    int i,
    TorsionGeom<Real> const& g,
    Vec<Real, 3> const& a,
    Vec<Real, 3> const& b) {
  if (i == 0) return (-g.n) * a;
  if (i == 1) return (g.n + g.q) * a - g.r * b;
  if (i == 2) return (-g.q) * a + (g.r - g.n) * b;
  return g.n * b;
}

template <typename Real>
TMOL_DEVICE_FUNC bool chain_atom_active(
    int k, bool lane_active, Vec<Real, 3> const& s) {
  return lane_active
         && ((k <= 3 && s[0] != Real(0))
             || (1 <= k && k <= 4 && s[1] != Real(0))
             || (2 <= k && s[2] != Real(0)));
}

template <typename Real>
TMOL_DEVICE_FUNC Vec<Real, 3> chain_atom_gradient(
    int k, Vec<Real, 3> const& s, ChainGeom<Real> const& c) {
  Vec<Real, 3> g{};
  if (k <= 3 && s[0] != Real(0))
    g = s[0] * torsion_atom_derivative(k, c.t0, c.u0, c.u1);
  if (1 <= k && k <= 4 && s[1] != Real(0))
    g += s[1] * torsion_atom_derivative(k - 1, c.t1, c.u1, c.u2);
  if (2 <= k && s[2] != Real(0))
    g += s[2] * torsion_atom_derivative(k - 2, c.t2, c.u2, c.u3);
  return g;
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
    WarpCtx warp) {
  bool const active = lane_active && (scale0 != Real(0) || scale1 != Real(0));
  Vec<Real, 3> A{}, B{};
  TorsionGeom<Real> geom{};
  if (active) {
    auto const F = coords[atoms[0]] - coords[atoms[1]];
    auto const G = coords[atoms[1]] - coords[atoms[2]];
    auto const H = coords[atoms[3]] - coords[atoms[2]];
    geom = TorsionGeom<Real>::make(G, F.dot(G), H.dot(G));
    A = inv_norm2_cross(F, G);
    B = inv_norm2_cross(H, G);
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
    if (active) d = torsion_atom_derivative(k, geom, A, B);
    emit_atom_gradient_pair<Coalesce>(
        atom,
        out0,
        ok0,
        ok0 ? (scale0 * d) : Vec<Real, 3>{},
        out1,
        ok1,
        ok1 ? (scale1 * d) : Vec<Real, 3>{},
        merged,
        warp);
  }
}

// Coalesced Blondel/Karplus gradient for a canonical 6-atom backbone chain
// (C_{i-1}, N_i, CA_i, C_i, N_{i+1}, CA_{i+1}) shared by phi, psi, and omega.
// Reuses the 4 adjacent bond-plane normals (normalized by 1/|c|^2) and emits
// at most 6 atom updates per output channel instead of 12.
template <bool Coalesce, typename Real, typename Int, typename Output, Device D>
TMOL_DEVICE_FUNC void add_chain_gradient(
    TView<Vec<Real, 3>, 1, D> coords,
    Int const (&atoms)[6],
    Output const& out0,
    Vec<Real, 3> const& s0,
    Output const& out1,
    Vec<Real, 3> const& s1,
    bool merged,
    bool lane_active,
    WarpCtx warp) {
  bool const need_phi = lane_active && (s0[0] != Real(0) || s1[0] != Real(0));
  bool const need_psi = lane_active && (s0[1] != Real(0) || s1[1] != Real(0));
  bool const need_om = lane_active && (s0[2] != Real(0) || s1[2] != Real(0));
  ChainGeom<Real> c{};
  if (need_phi || need_psi || need_om) {
    auto P_prev = coords[atoms[0]];
    auto P_cur = coords[atoms[1]];
    auto const v0 = P_prev - P_cur;
    P_prev = coords[atoms[2]];
    auto const v1 = P_cur - P_prev;
    if (need_phi) c.u0 = inv_norm2_cross(v0, v1);
    P_cur = coords[atoms[3]];
    auto const v2 = P_prev - P_cur;
    Real const d12 = v1.dot(v2);
    if (need_phi || need_psi) c.u1 = inv_norm2_cross(v1, v2);
    if (need_phi) c.t0 = TorsionGeom<Real>::make(v1, v0.dot(v1), -d12);
    P_prev = coords[atoms[4]];
    auto const v3 = P_cur - P_prev;
    Real const d23 = v2.dot(v3);
    if (need_psi || need_om) c.u2 = inv_norm2_cross(v2, v3);
    if (need_psi) c.t1 = TorsionGeom<Real>::make(v2, d12, -d23);
    if (need_om) {
      auto const v4 = P_prev - coords[atoms[5]];
      c.u3 = inv_norm2_cross(v3, v4);
      c.t2 = TorsionGeom<Real>::make(v3, d23, -v3.dot(v4));
    }
  }
  // A zero scale must skip the whole derivative, even on atoms shared with
  // a singular torsion in the other channel. Unroll to fold the atom cases.
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    bool const ok0 = chain_atom_active(k, lane_active, s0);
    bool const ok1 = !merged && chain_atom_active(k, lane_active, s1);
    emit_atom_gradient_pair<Coalesce>(
        atoms[k],
        out0,
        ok0,
        ok0 ? chain_atom_gradient(k, s0, c) : Vec<Real, 3>{},
        out1,
        ok1,
        ok1 ? chain_atom_gradient(k, s1, c) : Vec<Real, 3>{},
        merged,
        warp);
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
      bool const match_a =
          common::same_rotamer_group(this->groups, pose, other_block, a.index);
      bool const match_b = !match_a
                           && common::same_rotamer_group(
                               this->groups, pose, other_block, b.index);
      if (match_a || match_b) {
        auto const& src = match_a ? a : b;
        other_rot += src.rotamer - first_rot[pose][src.index];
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
    if (!warp_any<Coalesce>(eval_rama || eval_omega, warp_mask)) return;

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
      auto P_prev = coords[phi_atoms[0]];
      auto P_cur = coords[phi_atoms[1]];
      auto const v0 = P_prev - P_cur;
      P_prev = coords[phi_atoms[2]];
      auto const v1 = P_cur - P_prev;
      auto const c0 = v0.cross(v1);
      P_cur = coords[phi_atoms[3]];
      auto const v2 = P_prev - P_cur;
      auto const c1 = v1.cross(v2);
      phi_val = dihedral_from_normals(c0, c1, v2, v1.norm());
      P_prev = coords[psi_atoms[3]];
      auto const v3 = P_cur - P_prev;
      auto const c2 = v2.cross(v3);
      psi_val = dihedral_from_normals(c1, c2, v3, v2.norm());
      auto const v4 = P_prev - coords[om_atoms[3]];
      auto const c3 = v3.cross(v4);
      om_val = dihedral_from_normals(c2, c3, v4, v3.norm());
    } else {
      if (valid) {
        phi_val = dihedral_v(coords, phi_atoms);
        psi_val = dihedral_v(coords, psi_atoms);
      }
      if (has_om) om_val = dihedral_v(coords, om_atoms);
    }

    Real dphi_rama = Real(0), dpsi_rama = Real(0);
    Real dphi_omega = Real(0), dpsi_omega = Real(0);
    Vec<Real, 2> dgrid{};
    if (valid && eval_rama) {
      Vec<Real, 2> inv_step{};
      auto const pos =
          backbone_grid_pos(tables.rama_params[r], phi_val, psi_val, inv_step);
      Real const val =
          sample<Derivatives, !Backward, Int>(tables.rama[r], pos, dgrid);
      if constexpr (!Backward)
        e_rama += EnergyReal(val) * EnergyReal(rama.weight);
      if constexpr (Derivatives) {
        dphi_rama = (dgrid[0] * inv_step[0]) * rama.weight;
        dpsi_rama = (dgrid[1] * inv_step[1]) * rama.weight;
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
        Vec<Real, 2> inv_step{};
        auto const pos = backbone_grid_pos(
            tables.omega_params[o], phi_val, psi_val, inv_step);
        val = trans_omega<Derivatives, !Backward, Int>(
            om_val, tables.omega[o], pos, dgrid, dangle);
        if constexpr (Derivatives) {
          dphi_omega = (dgrid[0] * inv_step[0]) * omega.weight;
          dpsi_omega = (dgrid[1] * inv_step[1]) * omega.weight;
        }
      }
      if constexpr (!Backward)
        e_omega += EnergyReal(val) * EnergyReal(omega.weight);
      if constexpr (Derivatives) s_om = dangle * omega.weight;
    }

    if constexpr (Derivatives) {
      bool const merged = (rama.gradient.data() == omega.gradient.data());
      Vec<Real, 3> const s0{
          valid ? (merged ? (dphi_rama + dphi_omega) : dphi_rama) : Real(0),
          valid ? (merged ? (dpsi_rama + dpsi_omega) : dpsi_rama) : Real(0),
          merged ? s_om : Real(0)};
      Vec<Real, 3> const s1{
          (valid && !merged) ? dphi_omega : Real(0),
          (valid && !merged) ? dpsi_omega : Real(0),
          merged ? Real(0) : s_om};
      bool const any_grad = !s0.isZero() || !s1.isZero();
      bool const run_chain = chain && any_grad;
      bool const run_fallback = !chain && any_grad;
      WarpCtx const warp{lane, warp_n, warp_mask};
      if (warp_any<Coalesce>(run_chain, warp_mask)) {
        Int const chain_atoms[6] = {
            phi_atoms[0],
            phi_atoms[1],
            phi_atoms[2],
            phi_atoms[3],
            psi_atoms[3],
            om_atoms[3]};
        add_chain_gradient<Coalesce>(
            coords, chain_atoms, rama, s0, omega, s1, merged, run_chain, warp);
      }
      if (warp_any<Coalesce>(run_fallback, warp_mask)) {
#pragma unroll 1
        for (int t = 0; t < 3; ++t) {
          Real const c0 = (t == 0) ? s0[0] : (t == 1) ? s0[1] : s0[2];
          Real const c1 = (t == 0) ? s1[0] : (t == 1) ? s1[1] : s1[2];
          if (!warp_any<Coalesce>(
                  run_fallback && (c0 != Real(0) || c1 != Real(0)), warp_mask))
            continue;
          Vec<Int, 4> const atoms = (t == 0)   ? phi_atoms
                                    : (t == 1) ? psi_atoms
                                               : om_atoms;
          add_dihedral_gradient<Coalesce>(
              coords, atoms, rama, c0, omega, c1, merged, run_fallback, warp);
        }
      }
    }
  }
};

}  // namespace detail
}  // namespace tmol::score::backbone_torsion::potentials
