// WholePosePlan LJLK+Elec nonbonded runner.
#pragma once

#include <cstdint>

#include <tmol/kernels/atom_pair.hh>
#include <tmol/kernels/nonbonded_tables.hh>
#include <tmol/kernels/ops.hh>
#include <tmol/kernels/plan_layout.hh>
#include <tmol/score/common/sphere_overlap_dispatch.hh>

namespace tmol::kernels {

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
  FusedPairContext<D, Real> c{};
  bind_pair_inputs(c, h);
  bind_fused_tables<D, Real>(c, Views<D>{a}.tail(h.layout.ljlk));
  c.score_weights =
      contiguous_view<Real, 1, D>(const_cast<Real*>(h.weights.data()), {4});
  ContextManager ctx;
  FusedPairKernel<true>::pose<Ops, D>(
      ctx,
      c,
      neighbors,
      I(h.rots),
      deriv,
      accum_grad,
      accum_energy,
      h.movable.size(0) == 0,
      shard);
}

#if defined(__CUDACC__) && defined(TMOL_FAST_MATH_TU)
template <typename Real, typename AccumReal>
void PlanNonbondedCuda<Real, AccumReal>::ljlk_elec() const {
  plan_run_ljlk_elec_impl<KernelOps, D, Real, AccumReal>(
      h, inputs, neighbors, energy, grad, deriv);
}
#endif

}  // namespace tmol::kernels
