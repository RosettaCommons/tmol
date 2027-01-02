// WholePosePlan HBond nonbonded runner.
#pragma once

#include <cstdint>
#include <type_traits>

#include <tmol/kernels/nonbonded_tables.hh>
#include <tmol/kernels/ops.hh>
#include <tmol/kernels/plan_layout.hh>
#include <tmol/score/common/sphere_overlap_dispatch.hh>
#include <tmol/score/hbond/potentials/native_hbond_bases.hh>
#include <tmol/score/hbond/potentials/native_hbond_pose.hh>

namespace tmol::kernels {

template <>
struct IsDualPoly<score::hbond::potentials::HBondPolynomials<double>>
    : std::true_type {};

template <Device D, typename Real, class Score>
void bind_plan_hbond(Score& score, const PlanHeader<D, Real>& h, TensorSpan a) {
  using I = int32_t;
  Views<D> in{a};
  size_t t0 = h.layout.hb;
  auto bond_ranges = in.template v<Vec<I, 2>, 2>(t0 + 4, {h.types, -1});
  bind_pair_inputs(score, h);
  score.block_type_n_interblock_bonds = in.template v<I, 1>(t0, {h.types});
  score.block_type_atoms_forming_chemical_bonds =
      in.template v<I, 2>(t0 + 1, {h.types, h.ports});
  bind_hbond_tables<D, Real>(score, in.tail(t0 + 6), bond_ranges.size(1));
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
    score::common::sphere_overlap::CpuNeighborShard shard = {},
    const Real* block_bounds = nullptr) {
  using I = int32_t;
  using namespace score::hbond::potentials;
  HBondCtx<Real, I, D, 4, 3, 2, double, AccumReal> score{};
  bind_plan_hbond(score, h, a);
  score.output =
      contiguous_view<double, 4, D>(accum_energy, {1, h.poses, 1, 1});
  score.dV_dcoords = accum_grad;
  score.output_block_pair_energies = false;
  score.accumulate_derivs = deriv;
  score.score_weight = h.weights.data() + 4;
  score.block_bounds = block_bounds;
  ContextManager ctx;
  launch_hbond_pose<hbond_score<Real, I>, Ops, D>(
      ctx, score, neighbors, h.movable.size(0) == 0, shard);
}

#if defined(__CUDACC__) && defined(TMOL_FAST_MATH_TU)
template <typename Real, typename AccumReal>
void PlanNonbondedCuda<Real, AccumReal>::hbond() const {
  plan_run_hbond_impl<KernelOps, D, Real, AccumReal>(
      h, inputs, neighbors, energy, grad, deriv, {}, block_bounds);
}
#endif

}  // namespace tmol::kernels
