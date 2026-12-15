// Shared WholePosePlan metadata and nonbonded runners.
// Compiled in nonbonded_cuda.cu (--use_fast_math) on CUDA and directly on CPU.
#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>

#include <tmol/kernels/ops.hh>
#include <tmol/kernels/registry.hh>
#include <tmol/kernels/tensor_ref.hh>
#include <tmol/score/common/sphere_overlap_dispatch.hh>
#include <tmol/score/elec/potentials/elec_pose_kernels.hh>
#include <tmol/score/hbond/potentials/native_hbond_bases.hh>
#include <tmol/score/hbond/potentials/native_hbond_pose.hh>
#include <tmol/score/ljlk/potentials/ljlk_elec_pose_kernels.hh>
#include <tmol/score/lk_ball/potentials/native_lk_ball_score_water.hh>

namespace tmol::kernels {

TMOL_KERNEL_ELEM_T(score::ljlk::potentials::LJLKTypeParams, 13);
TMOL_KERNEL_ELEM_T(score::ljlk::potentials::LJGlobalParams, 5);
TMOL_KERNEL_ELEM_T(score::elec::potentials::ElecGlobalParams, 11);
TMOL_KERNEL_ELEM_T(score::lk_ball::potentials::LKBallTypeParams, 9);
TMOL_KERNEL_ELEM_T(score::lk_ball::potentials::LKBallGlobalParams, 5);
TMOL_KERNEL_ELEM_T(score::lk_ball::potentials::LKBallWaterGenGlobalParams, 4);
TMOL_KERNEL_ELEM_T(score::hbond::potentials::HBondPairParams, 3);
TMOL_KERNEL_ELEM_T(score::hbond::potentials::HBondGlobalParams, 6);

template <>
struct IsDualPoly<score::hbond::potentials::HBondPolynomials<double>>
    : std::true_type {};

enum PlanTermBit : uint64_t {
  PLAN_LJLK_ELEC = 1ULL << 0,
  PLAN_LK_BALL = 1ULL << 1,
  PLAN_HBOND = 1ULL << 2,
  PLAN_CARTBONDED = 1ULL << 3,
  PLAN_DUNBRACK = 1ULL << 4,
  PLAN_BACKBONE = 1ULL << 5,
  PLAN_GENBONDED = 1ULL << 6,
};

enum PlanFlagBit : uint64_t {
  PLAN_HAS_MOVABLE = 1ULL << 0,
  PLAN_HAS_REF = 1ULL << 1,
  PLAN_HAS_OFFSET = 1ULL << 2,
  PLAN_HAS_ATOM_PATHS = 1ULL << 3,
  PLAN_HAS_DOWNSTREAM = 1ULL << 4,
};

// Canonical weight vector layout (length 21):
// [0..3]  fa_ljatr, fa_ljrep, fa_lk, fa_elec
// [4]     hbond
// [5..8]  lk_ball_iso, lk_ball, lk_ball_bridge, lk_ball_bridge_uncpl
// [9..13] cart_lengths, cart_angles, cart_torsions, cart_impropers, cart_hxyl
// [14..16] dunbrack_rot, dunbrack_rotdev, dunbrack_semi
// [17..18] rama, omega
// [19]    genbonded
// [20]    ref
inline constexpr int kPlanWeightCount = 21;

// Keep operand offsets identical for workspace queries and execution.
// Slots 0 through 10 are mandatory. Zero denotes an absent optional group.
struct PlanLayout {
  size_t movable, ref, offset, paths, downstream;
  size_t ljlk, lk, hb, cart, dun, backbone, gen;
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
  if (term_mask & (PLAN_DUNBRACK | PLAN_BACKBONE))
    check(
        (flags & PLAN_HAS_DOWNSTREAM) != 0,
        "WholePosePlan requires PLAN_HAS_DOWNSTREAM for dunbrack/backbone");
  return h;
}

template <
    template <Device> class Ops,
    Device D,
    typename Real,
    typename GradReal>
void plan_run_ljlk_elec_impl(
    const PlanHeader<D, Real>& h,
    TensorSpan a,
    TView<int32_t, 1, D> neighbors,
    double* accum_energy,
    TView<Vec<GradReal, 3>, 2, D> accum_grad,
    bool deriv,
    score::common::sphere_overlap::CpuNeighborShard shard = {}) {
  using I = int32_t;
  using LJType = score::ljlk::potentials::LJLKTypeParams<Real>;
  using LJGlobal = score::ljlk::potentials::LJGlobalParams<Real>;
  using ElecGlobal = score::elec::potentials::ElecGlobalParams<Real>;
  Views<D> in{a};
  size_t t0 = h.layout.ljlk;
  auto atom_types = in.template v<I, 2>(t0, {h.types, -1});
  auto w = atom_types.size(1);
  auto n_ib = in.template v<I, 1>(t0 + 1, {h.types});
  auto conn_at = in.template v<I, 2>(t0 + 2, {h.types, h.ports});
  auto path_d = in.template v<I, 3>(t0 + 3, {h.types, w, w});
  auto is_rep = in.template v<I, 1>(t0 + 4, {h.types});
  auto lj_tp = in.template v<LJType, 1>(t0 + 5, {-1});
  auto lj_gp = in.template v<LJGlobal, 1>(t0 + 6, {1});
  auto q = in.template v<Real, 2>(t0 + 7, {h.types, w});
  auto sep_a = in.template v<I, 3>(t0 + 8, {h.types, w, w});
  auto sep_b = in.template v<I, 3>(t0 + 9, {h.types, w, w});
  auto el_gp = in.template v<ElecGlobal, 1>(t0 + 10, {1});
  auto w4 =
      contiguous_view<Real, 1, D>(const_cast<Real*>(h.weights.data()), {4});
  auto empty_e = contiguous_view<Real, 4, D>(nullptr, {0, 0, 0, 0});
  auto empty_idx = contiguous_view<I, 2, D>(nullptr, {0, 0});
  auto empty_ew = contiguous_view<Real, 1, D>(nullptr, {0});
  bool const allow_split = h.movable.size(0) == 0;
  ContextManager ctx;
  auto launch = [&](auto gradient) {
    score::ljlk::potentials::ljlk_elec_native_forward<
        decltype(gradient)::value,
        true,
        false,
        Ops,
        D,
        Real,
        I,
        GradReal>(
        ctx,
        h.xyz,
        h.coord_offset,
        h.block_offset,
        h.block_ind,
        h.type_ind,
        h.block_offset,
        h.near_blocks,
        h.bondsep,
        h.type_n_atoms,
        atom_types,
        n_ib,
        conn_at,
        path_d,
        is_rep,
        lj_tp,
        lj_gp,
        q,
        sep_a,
        sep_b,
        el_gp,
        neighbors,
        empty_idx,
        w4,
        empty_ew,
        I(h.rots),
        empty_e,
        accum_grad,
        accum_energy,
        allow_split,
        shard);
  };
  if (deriv)
    launch(std::true_type{});
  else
    launch(std::false_type{});
}

template <Device D, typename Real>
score::lk_ball::potentials::WaterGenCtx<Real, int32_t, D>
plan_bind_lk_ball_water_ctx(
    const PlanHeader<D, Real>& h,
    TensorSpan a,
    Real* lk_waters,
    int32_t* lk_lockstep,
    int64_t& ta_out,
    int64_t& tiles_out) {
  using I = int32_t;
  using namespace score::lk_ball::potentials;
  Views<D> in{a};
  size_t t0 = h.layout.lk;
  WaterGenCtx<Real, I, D> water{};
  water.rot_coords = h.xyz;
  water.rot_coord_offset = h.coord_offset;
  water.pose_ind_for_rot = h.pose_ind;
  water.block_ind_for_rot = h.block_ind;
  water.block_type_ind_for_rot = h.type_ind;
  water.first_rot_for_block = h.block_offset;
  water.rot_offset_for_block = h.block_offset;
  water.first_rot_block_type = h.block_type;
  water.pose_stack_inter_residue_connections = h.conns;
  water.block_type_n_atoms = h.type_n_atoms;
  water.block_type_n_interblock_bonds = in.template v<I, 1>(t0 + 0, {h.types});
  water.block_type_atoms_forming_chemical_bonds =
      in.template v<I, 2>(t0 + 1, {h.types, h.ports});
  water.block_type_n_all_bonds = in.template v<I, 1>(t0 + 2, {h.types});
  water.block_type_all_bonds =
      in.template v<Vec<I, 3>, 2>(t0 + 3, {h.types, -1});
  water.block_type_atom_all_bond_ranges =
      in.template v<Vec<I, 2>, 2>(t0 + 4, {h.types, -1});
  ta_out = water.block_type_atom_all_bond_ranges.size(1);
  water.block_type_atom_is_hydrogen =
      in.template v<I, 2>(t0 + 5, {h.types, ta_out});
  water.block_type_tile_n_donH = in.template v<I, 2>(t0 + 6, {h.types, -1});
  tiles_out = water.block_type_tile_n_donH.size(1);
  water.block_type_tile_n_acc =
      in.template v<I, 2>(t0 + 7, {h.types, tiles_out});
  water.block_type_tile_donH_inds =
      in.template v<I, 3>(t0 + 8, {h.types, tiles_out, 32});
  water.block_type_tile_don_hvy_inds =
      in.template v<I, 3>(t0 + 9, {h.types, tiles_out, 32});
  water.block_type_tile_which_donH_for_hvy =
      in.template v<I, 3>(t0 + 10, {h.types, tiles_out, 32});
  water.block_type_tile_acc_inds =
      in.template v<I, 3>(t0 + 11, {h.types, tiles_out, 32});
  water.block_type_tile_hybridization =
      in.template v<I, 3>(t0 + 12, {h.types, tiles_out, 32});
  water.block_type_tile_acc_n_attached_H =
      in.template v<I, 3>(t0 + 13, {h.types, tiles_out, 32});
  water.global_params =
      in.template v<LKBallWaterGenGlobalParams<Real>, 1>(t0 + 14, {1});
  water.sp2_water_tors = in.template v<Real, 1>(t0 + 15, {-1});
  water.sp3_water_tors = in.template v<Real, 1>(t0 + 16, {-1});
  water.ring_water_tors = in.template v<Real, 1>(t0 + 17, {-1});
  water.n_rots_total = I(h.rots);
  int64_t ls_shape[2] = {h.poses, h.blocks}, ls_strides[2] = {0, 0};
  water.lockstep_group_for_block =
      TView<I, 2, D>(lk_lockstep, ls_shape, ls_strides);
  water.water_coords = contiguous_view<Vec<Real, 3>, 2, D>(
      lk_waters, {h.natoms, lk_max_n_water});
  return water;
}

template <template <Device> class Ops, Device D, typename Real>
void plan_run_lk_ball_water_gen_impl(
    const PlanHeader<D, Real>& h,
    TensorSpan a,
    Real* lk_waters,
    int32_t* lk_lockstep) {
  int64_t ta = 0, tiles = 0;
  auto water = plan_bind_lk_ball_water_ctx<D, Real>(
      h, a, lk_waters, lk_lockstep, ta, tiles);
  ContextManager ctx;
  score::lk_ball::potentials::water_gen_forward<Ops, D, Real, int32_t>(
      ctx, water);
}

template <
    template <Device> class Ops,
    Device D,
    typename Real,
    typename AccumReal>
void plan_run_lk_ball_water_bwd_impl(
    const PlanHeader<D, Real>& h,
    TensorSpan a,
    Real* lk_waters,
    AccumReal* lk_water_grad,
    int32_t* lk_lockstep,
    TView<Vec<AccumReal, 3>, 1, D> accum_grad) {
  using I = int32_t;
  int64_t ta = 0, tiles = 0;
  auto water = plan_bind_lk_ball_water_ctx<D, Real>(
      h, a, lk_waters, lk_lockstep, ta, tiles);
  auto wg = contiguous_view<Vec<AccumReal, 3>, 2, D>(
      lk_water_grad, {h.natoms, score::lk_ball::potentials::lk_max_n_water});
  ContextManager ctx;
  score::lk_ball::potentials::water_gen_backward<Ops, D, Real, I>(
      ctx, water, wg, accum_grad);
}

template <
    template <Device> class Ops,
    Device D,
    typename Real,
    typename AccumReal>
void plan_run_lk_ball_score_impl(
    const PlanHeader<D, Real>& h,
    TensorSpan a,
    TView<int32_t, 1, D> neighbors,
    Real* lk_waters,
    AccumReal* lk_water_grad,
    Real* lk_weights,
    double* lk_channel_energy,
    int32_t* lk_lockstep,
    double* accum_energy,
    TView<Vec<AccumReal, 3>, 1, D> accum_grad,
    bool deriv,
    bool run_water_gen = true,
    score::common::sphere_overlap::CpuNeighborShard shard = {}) {
  using I = int32_t;
  using namespace score::lk_ball::potentials;
  Views<D> in{a};
  size_t t0 = h.layout.lk;
  int64_t ta = 0, tiles = 0;
  auto water = plan_bind_lk_ball_water_ctx<D, Real>(
      h, a, lk_waters, lk_lockstep, ta, tiles);

  LKBallCtx<Real, I, D, 4, AccumReal, double> score{};
  score.rot_coords = h.xyz;
  score.rot_coord_offset = h.coord_offset;
  score.rot_offset_for_block = h.block_offset;
  score.block_type_ind_for_rot = h.type_ind;
  score.block_ind_for_rot = h.block_ind;
  score.pose_stack_inter_residue_connections = h.conns;
  score.pose_stack_near_blocks = h.near_blocks;
  score.pose_stack_inter_block_bondsep = h.bondsep;
  score.block_type_n_atoms = h.type_n_atoms;
  score.block_type_n_interblock_bonds = water.block_type_n_interblock_bonds;
  score.block_type_atoms_forming_chemical_bonds =
      water.block_type_atoms_forming_chemical_bonds;
  score.block_type_path_distance =
      in.template v<I, 3>(t0 + 18, {h.types, ta, ta});
  score.block_type_tile_n_polar_atoms =
      in.template v<I, 2>(t0 + 19, {h.types, tiles});
  score.block_type_tile_n_occluder_atoms =
      in.template v<I, 2>(t0 + 20, {h.types, tiles});
  score.block_type_tile_pol_occ_inds =
      in.template v<I, 3>(t0 + 21, {h.types, tiles, 32});
  score.block_type_tile_lk_ball_params =
      in.template v<LKBallTypeParams<Real>, 3>(t0 + 22, {h.types, tiles, 32});
  score.global_params =
      in.template v<LKBallGlobalParams<Real>, 1>(t0 + 23, {1});
  score.max_n_blocks = I(h.blocks);
  score.water_coords = water.water_coords;
  score.n_block_pairs = score::common::checked_triangular_size(
      h.blocks, true, "LKBall Plan block pairs");

  bool const allow_split = h.movable.size(0) == 0;
  ContextManager ctx;
  if (run_water_gen) water_gen_forward<Ops, D, Real, I>(ctx, water);

  if (deriv) {
    // Single-pass fused weighted energy + coordinate/water gradient.
    score.output =
        contiguous_view<double, 4, D>(accum_energy, {1, h.poses, 1, 1});
    score.dTdV = contiguous_view<Real, 4, D>(lk_weights, {4, h.poses, 1, 1});
    score.dV_d_water_coords = contiguous_view<Vec<AccumReal, 3>, 2, D>(
        lk_water_grad, {h.natoms, lk_max_n_water});
    score.dV_d_pose_coords = accum_grad;
    if (shard.count == 1) {
      lk_ball_score_water_backward<
          false,
          Ops,
          D,
          Real,
          I,
          4,
          AccumReal,
          double,
          true>(ctx, score, water, neighbors, I(h.poses), allow_split);
    } else {
      lk_ball_pose_native<true, Ops, D, Real, I, AccumReal, double, true>(
          ctx, score, neighbors, I(h.poses), allow_split, shard);
    }
    return;
  }

  score.output =
      contiguous_view<double, 4, D>(lk_channel_energy, {4, h.poses, 1, 1});
  lk_ball_pose_native<false, Ops, D, Real, I>(
      ctx, score, neighbors, I(h.poses), allow_split, shard);

  // Fold 4 LKBall energy channels into shared accum_energy.
  auto w_ptr = h.weights.data() + 5;
  auto poses = h.poses;
  LAUNCH_BOX_128;
  Ops<D>::template forall_independent<launch_t>(
      ctx, int(poses), [=] TMOL_DEVICE_FUNC(int p) {
        double sum = 0.0;
        for (int c = 0; c < 4; ++c)
          sum += double(w_ptr[c]) * lk_channel_energy[c * poses + p];
        if (sum != 0.0)
          score::common::accumulate<D, double>::add(accum_energy[p], sum);
      });
}

template <
    template <Device> class Ops,
    Device D,
    typename Real,
    typename AccumReal>
void plan_run_hbond_impl(
    const PlanHeader<D, Real>& h,
    TensorSpan a,
    TView<int32_t, 1, D> neighbors,
    double* accum_energy,
    TView<Vec<AccumReal, 3>, 2, D> accum_grad,
    bool deriv,
    score::common::sphere_overlap::CpuNeighborShard shard = {}) {
  using I = int32_t;
  using namespace score::hbond::potentials;
  Views<D> in{a};
  size_t t0 = h.layout.hb;
  auto bond_ranges = in.template v<Vec<I, 2>, 2>(t0 + 4, {h.types, -1});
  auto ta = bond_ranges.size(1);
  auto tile_n_donH = in.template v<I, 2>(t0 + 7, {h.types, -1});
  auto tiles = tile_n_donH.size(1);

  HBondCtx<Real, I, D, 4, 3, 2, double, AccumReal> score{};
  score.rot_coords = h.xyz;
  score.rot_coord_offset = h.coord_offset;
  score.block_ind_for_rot = h.block_ind;
  score.block_type_ind_for_rot = h.type_ind;
  score.rot_offset_for_block = h.block_offset;
  score.pose_stack_near_blocks = h.near_blocks;
  score.pose_stack_inter_block_bondsep = h.bondsep;
  score.block_type_n_atoms = h.type_n_atoms;
  score.block_type_n_interblock_bonds = in.template v<I, 1>(t0 + 0, {h.types});
  score.block_type_atoms_forming_chemical_bonds =
      in.template v<I, 2>(t0 + 1, {h.types, h.ports});
  score.block_type_path_distance =
      in.template v<I, 3>(t0 + 6, {h.types, ta, ta});
  score.block_type_tile_n_donH = tile_n_donH;
  score.block_type_tile_n_acc = in.template v<I, 2>(t0 + 8, {h.types, tiles});
  score.block_type_tile_donH_inds =
      in.template v<I, 3>(t0 + 9, {h.types, tiles, 32});
  score.block_type_tile_acc_inds =
      in.template v<I, 3>(t0 + 10, {h.types, tiles, 32});
  score.block_type_tile_donor_type =
      in.template v<I, 3>(t0 + 11, {h.types, tiles, 32});
  score.block_type_tile_acceptor_type =
      in.template v<I, 3>(t0 + 12, {h.types, tiles, 32});
  score.block_type_tile_hybridization =
      in.template v<I, 3>(t0 + 13, {h.types, tiles, 32});
  score.pair_params =
      in.template v<HBondPairParams<Real>, 2>(t0 + 14, {-1, -1});
  score.pair_polynomials = in.template v<HBondPolynomials<double>, 2>(
      t0 + 15, {score.pair_params.size(0), score.pair_params.size(1)});
  score.global_params = in.template v<HBondGlobalParams<Real>, 1>(t0 + 16, {1});
  score.derived_atom_inds = in.template v<I, 2>(t0 + 17, {h.natoms, 3});
  score.derived_coords = TView<Vec<Real, 3>, 2, D>{};
  score.output =
      contiguous_view<double, 4, D>(accum_energy, {1, h.poses, 1, 1});
  score.dV_dcoords = accum_grad;
  score.max_n_blocks = I(h.blocks);
  score.output_block_pair_energies = false;
  score.accumulate_derivs = deriv;
  score.max_n_upper_triangle_inds = score::common::checked_triangular_size(
      h.blocks, true, "HBond Plan upper triangle");
  score.score_weight = h.weights.data() + 4;

  bool const allow_split = h.movable.size(0) == 0;
  ContextManager ctx;
  LAUNCH_BOX_32;
  launch_hbond_pose<Ops, D, Real, I>(
      score,
      I(h.poses),
      I(h.rots),
      I(neighbors.size(0)) - 1,
      allow_split,
      [&](auto eval) {
        score::common::sphere_overlap::
            launch_precomputed_block_neighbors<Ops, D, launch_t, I>(
                ctx, neighbors, I(h.poses), I(h.blocks), eval, shard);
      });
}

#ifdef __CUDACC__
// Extern CUDA launchers compiled in nonbonded_cuda.cu with --use_fast_math.
template <typename Real, typename AccumReal>
void plan_run_ljlk_elec_cuda(
    void* stream,
    const PlanHeader<Device::CUDA, Real>& h,
    TensorSpan a,
    TView<int32_t, 1, Device::CUDA> neighbors,
    double* accum_energy,
    TView<Vec<AccumReal, 3>, 2, Device::CUDA> accum_grad,
    bool deriv);

template <typename Real>
void plan_run_lk_ball_water_gen_cuda(
    void* stream,
    const PlanHeader<Device::CUDA, Real>& h,
    TensorSpan a,
    Real* lk_waters,
    int32_t* lk_lockstep);

template <typename Real, typename AccumReal>
void plan_run_lk_ball_score_cuda(
    void* stream,
    const PlanHeader<Device::CUDA, Real>& h,
    TensorSpan a,
    TView<int32_t, 1, Device::CUDA> neighbors,
    Real* lk_waters,
    AccumReal* lk_water_grad,
    Real* lk_weights,
    double* lk_channel_energy,
    int32_t* lk_lockstep,
    double* accum_energy,
    TView<Vec<AccumReal, 3>, 1, Device::CUDA> accum_grad,
    bool deriv,
    bool run_water_gen);

template <typename Real, typename AccumReal>
void plan_run_hbond_cuda(
    void* stream,
    const PlanHeader<Device::CUDA, Real>& h,
    TensorSpan a,
    TView<int32_t, 1, Device::CUDA> neighbors,
    double* accum_energy,
    TView<Vec<AccumReal, 3>, 2, Device::CUDA> accum_grad,
    bool deriv);
#endif

}  // namespace tmol::kernels
