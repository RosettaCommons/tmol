// Shared WholePosePlan metadata, header binding, and CUDA fast-math boundary.
#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>

#include <tmol/kernels/registry.hh>
#include <tmol/kernels/tensor_ref.hh>

namespace tmol::kernels {

enum PlanTermBit : uint64_t {
  PLAN_LJLK_ELEC = 1ULL << 0,
  PLAN_LK_BALL = 1ULL << 1,
  PLAN_HBOND = 1ULL << 2,
  PLAN_CARTBONDED = 1ULL << 3,
  PLAN_DUNBRACK = 1ULL << 4,
  PLAN_BACKBONE = 1ULL << 5,
  PLAN_GENBONDED = 1ULL << 6,
  PLAN_DISULFIDE = 1ULL << 7,
  PLAN_METAL = 1ULL << 8,
  PLAN_NA_TORSION = 1ULL << 9,
  PLAN_CONSTRAINT = 1ULL << 10,
};

enum PlanFlagBit : uint64_t {
  PLAN_HAS_MOVABLE = 1ULL << 0,
  PLAN_HAS_REF = 1ULL << 1,
  PLAN_HAS_OFFSET = 1ULL << 2,
  PLAN_HAS_ATOM_PATHS = 1ULL << 3,
  PLAN_HAS_DOWNSTREAM = 1ULL << 4,
  PLAN_ALLOW_METAL = 1ULL << 5,
};

// Canonical weight vector layout (length 26):
// [0..3]  fa_ljatr, fa_ljrep, fa_lk, fa_elec
// [4]     hbond
// [5..8]  lk_ball_iso, lk_ball, lk_ball_bridge, lk_ball_bridge_uncpl
// [9..13] cart_lengths, cart_angles, cart_torsions, cart_impropers, cart_hxyl
// [14..16] dunbrack_rot, dunbrack_rotdev, dunbrack_semi
// [17..18] rama, omega
// [19]    genbonded
// [20]    ref
// [21]    disulfide
// [22]    metal_coordination
// [23..24] na_torsion, na_torsion_well
// [25]    constraint
inline constexpr int kPlanWeightCount = 26;

// Keep operand offsets identical for workspace queries and execution.
// Slots 0 through 10 are mandatory. Zero denotes an absent optional group.
struct PlanLayout {
  size_t movable, ref, offset, paths, downstream;
  size_t ljlk, lk, hb, cart, dun, backbone, gen;
  size_t disulfide, metal, na_torsion, constraint;
  int64_t dun_dihedrals;
};

inline PlanLayout plan_layout(TensorSpan a, uint64_t terms, uint64_t flags) {
  size_t cursor = 11;
  auto take = [&](uint64_t enabled, size_t count = 1) -> size_t {
    return enabled ? std::exchange(cursor, cursor + count) : 0;
  };
  PlanLayout layout{
      take(flags & PLAN_HAS_MOVABLE),
      take(flags & PLAN_HAS_REF),
      take(flags & PLAN_HAS_OFFSET),
      take(flags & PLAN_HAS_ATOM_PATHS),
      take(flags & PLAN_HAS_DOWNSTREAM),
      take(terms & PLAN_LJLK_ELEC, 11),
      take(terms & PLAN_LK_BALL, 24),
      take(terms & PLAN_HBOND, 18),
      take(terms & PLAN_CARTBONDED, 15),
      take(terms & PLAN_DUNBRACK, 30),
      take(terms & PLAN_BACKBONE, 10),
      take(terms & PLAN_GENBONDED, 13),
      take(terms & PLAN_DISULFIDE, 2),
      take(terms & PLAN_METAL, 10),
      take(terms & PLAN_NA_TORSION, 23),
      take(terms & PLAN_CONSTRAINT, 4),
      0};
  check(a.size() == cursor, "WholePosePlan operand count mismatch");
  if (layout.dun) {
    auto const& table = a[layout.dun + 19];
    check(table.ndim >= 2, "WholePosePlan Dunbrack table rank");
    layout.dun_dihedrals = table.shape[1];
  }
  return layout;
}

template <Device D, typename Real>
struct PlanHeader : WholePoseViews<D, Real> {
  using I = int32_t;
  int64_t rots, natoms, types, slots;
  TView<Real, 1, D> weights;
  TView<I, 1, D> block_ind, pose_ind, type_ind, type_n_atoms;
  TView<I, 4, D> near_blocks;
  TView<int8_t, 5, D> bondsep;
  TView<Real, 1, D> ref_energies, frozen_offset;
  TView<Vec<I, 3>, 3, D> atom_paths;
  TView<I, 3, D> atom_downstream;
  PlanLayout layout;
};

template <Device D, typename Real>
PlanHeader<D, Real> bind_plan_header(
    TensorSpan a, uint64_t term_mask, uint64_t flags) {
  using I = int32_t;
  check(a.size() >= 11, "WholePosePlan requires at least 11 header operands");
  Views<D> in{a};
  PlanHeader<D, Real> h{};
  h.layout = plan_layout(a, term_mask, flags);
  auto coords = in.template v<Vec<Real, 3>, 2>(0, {-1, -1});
  h.poses = coords.size(0);
  h.atoms = coords.size(1);
  h.weights = in.template v<Real, 1>(1, {kPlanWeightCount});
  h.block_offset = in.template v<I, 2>(3, {h.poses, -1});
  h.blocks = h.block_offset.size(1);
  h.block_type = in.template v<I, 2>(4, {h.poses, h.blocks});
  h.rots = score::common::checked_dispatch_product(
      h.poses, h.blocks, "WholePosePlan blocks");
  h.natoms = score::common::checked_dispatch_product(
      h.poses, h.atoms, "WholePosePlan atoms");
  h.xyz = contiguous_view<Vec<Real, 3>, 1, D>(a[0].data, {h.natoms});
  h.coord_offset = in.template v<I, 1>(2, {h.rots});
  h.conns = in.template v<Vec<I, 2>, 3>(5, {h.poses, h.blocks, -1});
  h.ports = h.conns.size(2);
  h.block_ind = in.template v<I, 1>(6, {h.rots});
  h.pose_ind = in.template v<I, 1>(7, {h.rots});
  h.type_ind = contiguous_view<I, 1, D>(a[4].data, {h.rots});
  h.near_blocks = in.template v<I, 4>(8, {h.poses, h.blocks, -1, 2});
  h.slots = h.near_blocks.size(2);
  h.bondsep = in.template v<int8_t, 5>(
      9, {h.poses, h.blocks, h.slots, h.ports, h.ports});
  h.type_n_atoms = in.template v<I, 1>(10, {-1});
  h.types = h.type_n_atoms.size(0);

  auto const& layout = h.layout;
  if (layout.movable)
    h.movable = in.template v<I, 2>(layout.movable, {h.poses, h.blocks});
  if (layout.ref)
    h.ref_energies = in.template v<Real, 1>(layout.ref, {h.poses});
  if (layout.offset)
    h.frozen_offset = in.template v<Real, 1>(layout.offset, {h.poses});
  if (layout.paths)
    h.atom_paths =
        in.template v<Vec<I, 3>, 3>(layout.paths, {h.types, h.ports, 13});
  if (layout.downstream)
    h.atom_downstream =
        in.template v<I, 3>(layout.downstream, {h.types, h.ports, -1});

  if (term_mask & (PLAN_CARTBONDED | PLAN_GENBONDED))
    check(
        (flags & PLAN_HAS_ATOM_PATHS) != 0,
        "WholePosePlan requires PLAN_HAS_ATOM_PATHS for bonded terms");
  if (term_mask & (PLAN_DUNBRACK | PLAN_BACKBONE | PLAN_DISULFIDE))
    check(
        (flags & PLAN_HAS_DOWNSTREAM) != 0,
        "WholePosePlan requires PLAN_HAS_DOWNSTREAM for "
        "dunbrack/backbone/disulfide");
  return h;
}

template <class Score, class Header>
void bind_pair_inputs(Score& c, const Header& h) {
  c.rot_coords = h.xyz;
  c.rot_coord_offset = h.coord_offset;
  c.rot_offset_for_block = h.block_offset;
  c.max_n_blocks = h.blocks;
  c.block_ind_for_rot = h.block_ind;
  c.block_type_ind_for_rot = h.type_ind;
  c.pose_stack_near_blocks = h.near_blocks;
  c.pose_stack_inter_block_bondsep = h.bondsep;
  c.block_type_n_atoms = h.type_n_atoms;
}

template <typename Real, typename AccumReal>
struct PlanLKBallScratch {
  Real* waters;
  AccumReal* water_grad;
  double* channels;
  int32_t* lockstep;

  TMOL_HOST_DEVICE_FUNC double energy(
      const Real* weights, int64_t poses, int64_t p) const {
    double sum = 0.0;
    for (int c = 0; c < 4; ++c)
      sum += double(weights[c]) * channels[c * poses + p];
    return sum;
  }
};

#ifdef __CUDACC__
// Defined in the nonbonded CUDA translation units compiled with fast math.
template <typename Real, typename AccumReal>
struct PlanNonbondedCuda {
  static constexpr Device D = Device::CUDA;
  const PlanHeader<D, Real>& h;
  TensorSpan inputs;
  const TView<int32_t, 1, D>& neighbors;
  const Real* block_bounds;
  PlanLKBallScratch<Real, AccumReal> lk;
  double* energy;
  TView<Vec<AccumReal, 3>, 2, D> grad;
  bool deriv;

  void ljlk_elec() const;
  void generate_waters() const;
  void lk_ball(bool generate);
  void hbond() const;
};
#endif

}  // namespace tmol::kernels
