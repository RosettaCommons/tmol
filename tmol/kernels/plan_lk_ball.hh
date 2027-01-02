// WholePosePlan LK-Ball nonbonded runners.
#pragma once

#include <cstdint>

#include <tmol/kernels/nonbonded_tables.hh>
#include <tmol/kernels/ops.hh>
#include <tmol/kernels/plan_layout.hh>
#include <tmol/score/common/sphere_overlap_dispatch.hh>
#include <tmol/score/lk_ball/potentials/native_lk_ball_score_water.hh>

namespace tmol::kernels {

// A weight is shared by every pose. Only the channel index advances.
template <Device D, typename Real>
TView<Real, 4, D> lk_ball_weights(const Real* weights, int64_t poses) {
  int64_t shape[] = {4, poses, 1, 1}, strides[] = {1, 0, 0, 0};
  return {const_cast<Real*>(weights), shape, strides};
}

template <Device D, typename Real>
score::lk_ball::potentials::WaterGenInputs<Real, int32_t, D>
plan_bind_lk_ball_water_inputs(
    const PlanHeader<D, Real>& h, TensorSpan a, int32_t* lk_lockstep) {
  using I = int32_t;
  using namespace score::lk_ball::potentials;
  Views<D> in{a};
  size_t t0 = h.layout.lk;
  WaterGenInputs<Real, I, D> water{};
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
  bind_water_tables<Real>(water, in.tail(t0 + 1));
  int64_t ls_shape[2] = {h.poses, h.blocks}, ls_strides[2] = {0, 0};
  water.lockstep_group_for_block =
      TView<I, 2, D>(lk_lockstep, ls_shape, ls_strides);
  return water;
}

template <template <Device> class Ops, Device D, typename Real>
void plan_run_lk_ball_water_gen_impl(
    const PlanHeader<D, Real>& h,
    TensorSpan a,
    Real* lk_waters,
    int32_t* lk_lockstep) {
  auto water = plan_bind_lk_ball_water_inputs<D, Real>(h, a, lk_lockstep);
  ContextManager ctx;
  score::lk_ball::potentials::water_gen_forward<Ops, D, Real, int32_t>(
      ctx,
      water,
      contiguous_view<Vec<Real, 3>, 2, D>(
          lk_waters, {h.natoms, score::lk_ball::potentials::lk_max_n_water}));
}

template <
    template <Device> class Ops,
    Device D,
    typename Real,
    typename AccumReal>
void plan_run_lk_ball_water_bwd_impl(
    const PlanHeader<D, Real>& h,
    TensorSpan a,
    AccumReal* lk_water_grad,
    int32_t* lk_lockstep,
    TView<Vec<AccumReal, 3>, 1, D> accum_grad) {
  using I = int32_t;
  auto water = plan_bind_lk_ball_water_inputs<D, Real>(h, a, lk_lockstep);
  auto wg = contiguous_view<Vec<AccumReal, 3>, 2, D>(
      lk_water_grad, {h.natoms, score::lk_ball::potentials::lk_max_n_water});
  ContextManager ctx;
  score::lk_ball::potentials::water_gen_backward<Ops, D, Real, I>(
      ctx, water, wg, accum_grad);
}

template <Device D, typename Real, class Score>
void bind_plan_lk_ball(
    Score& score,
    const PlanHeader<D, Real>& h,
    TensorSpan a,
    const score::lk_ball::potentials::WaterGenInputs<Real, int32_t, D>& water) {
  Views<D> in{a};
  size_t t0 = h.layout.lk;
  bind_pair_inputs(score, h);
  score.pose_stack_inter_residue_connections = h.conns;
  score.block_type_n_interblock_bonds =
      in.template v<int32_t, 1>(t0, {h.types});
  score.block_type_atoms_forming_chemical_bonds =
      water.block_type_atoms_forming_chemical_bonds;
  bind_lk_ball_tables<Real>(
      score,
      in.tail(t0 + 18),
      water.block_type_atom_all_bond_ranges.size(1),
      water.block_type_tile_n_donH.size(1));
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
    PlanLKBallScratch<Real, AccumReal> lk,
    double* accum_energy,
    TView<Vec<AccumReal, 3>, 1, D> accum_grad,
    bool deriv,
    bool run_water_gen = true,
    score::common::sphere_overlap::CpuNeighborShard shard = {}) {
  using I = int32_t;
  using namespace score::lk_ball::potentials;
  auto water = plan_bind_lk_ball_water_inputs<D, Real>(h, a, lk.lockstep);
  LKBallCtx<Real, I, D, 4, AccumReal, double> score{};
  bind_plan_lk_ball(score, h, a, water);
  score.water_coords = contiguous_view<Vec<Real, 3>, 2, D>(
      lk.waters, {h.natoms, lk_max_n_water});

  bool const allow_split = h.movable.size(0) == 0;
  ContextManager ctx;
  using Potential = lk_ball_score<Real, lk_max_n_water>;
  if (run_water_gen)
    water_gen_forward<Ops, D, Real, I>(ctx, water, score.water_coords);

  if (deriv) {
    // Single-pass fused weighted energy + coordinate/water gradient.
    score.output =
        contiguous_view<double, 4, D>(accum_energy, {1, h.poses, 1, 1});
    score.dTdV = lk_ball_weights<D>(h.weights.data() + 5, h.poses);
    score.dV_d_water_coords = contiguous_view<Vec<AccumReal, 3>, 2, D>(
        lk.water_grad, {h.natoms, lk_max_n_water});
    score.dV_d_pose_coords = accum_grad;
    if (shard.count == 1) {
      lk_ball_score_water_backward<Potential, Ops, true>(
          ctx, score, water, neighbors, I(h.poses), allow_split);
    } else {
      lk_ball_pose_native<Potential, true, Ops, true>(
          ctx, score, neighbors, I(h.poses), allow_split, shard);
    }
    return;
  }

  score.output = contiguous_view<double, 4, D>(lk.channels, {4, h.poses, 1, 1});
  lk_ball_pose_native<Potential, false, Ops>(
      ctx, score, neighbors, I(h.poses), allow_split, shard);

  // CPU tasks reduce private channels before the shard sum. CUDA folds
  // channels once in the final output kernel after all streams have joined.
  if constexpr (D == Device::CPU) {
    for (int64_t p = 0; p < h.poses; ++p)
      accum_energy[p] += lk.energy(h.weights.data() + 5, h.poses, p);
  }
}

#if defined(__CUDACC__) && defined(TMOL_FAST_MATH_TU)
template <typename Real, typename AccumReal>
void PlanNonbondedCuda<Real, AccumReal>::generate_waters() const {
  plan_run_lk_ball_water_gen_impl<KernelOps, D, Real>(
      h, inputs, lk.waters, lk.lockstep);
}

template <typename Real, typename AccumReal>
void PlanNonbondedCuda<Real, AccumReal>::lk_ball(bool generate) {
  plan_run_lk_ball_score_impl<KernelOps, D, Real, AccumReal>(
      h,
      inputs,
      neighbors,
      lk,
      energy,
      contiguous_view<Vec<AccumReal, 3>, 1, D>(grad.data(), {grad.size(1)}),
      deriv,
      generate);
}
#endif

}  // namespace tmol::kernels
