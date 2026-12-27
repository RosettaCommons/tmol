// Fused LJLK+Elec nonbonded Torch dispatch implementations (compiled WITH
// --use_fast_math on CUDA).
#pragma once

#include <cstdint>
#include <type_traits>
#include <vector>

#include <tmol/backends/torch/nonbonded_inputs.hh>
#include <tmol/backends/torch/torch_common.hh>
#include <tmol/backends/torch/torch_dispatch_decls.hh>
#include <tmol/kernels/atom_pair.hh>
#include <tmol/score/ljlk/potentials/ljlk_elec_pose_kernels.hh>

namespace tmol::torch_bridge {

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::ljlk_elec_pose_fwd(
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& score_weights,
    bool weighted,
    bool require_grad,
    int64_t n_valid_rots) {
  return dispatch_float_ret<D>(rot_coords, [&](auto real) {
    using Real = decltype(real);
    using Grad = std::conditional_t<D == Device::CUDA, double, Real>;
    auto& mgr = shared_ctx_mgr();
    auto c = detail::bind_fused_pair<D, Real, 4>(rot_coords, a);
    TView<int32_t, 1, D> neighbors = TCAST(a[25]);
    if (weighted) c.score_weights = TCAST(score_weights);
    auto run = [&](auto tag) {
      using Pair = kernels::FusedPairKernel<decltype(tag)::value>;
      constexpr int channels = Pair::channels;
      int64_t const poses = c.rot_offset_for_block.size(0);
      auto scores = TPack<Real, 4, D>::empty({channels, poses, 1, 1});
      c.output = scores.view;
      auto deriv =
          require_grad
              ? TPack<Vec<Grad, 3>, 2, D>::zeros({channels, rot_coords.size(0)})
              : TPack<Vec<Grad, 3>, 2, D>::empty({channels, 0});
      std::vector<double> cpu_totals;
      TPack<double, 1, D> cuda_totals;
      double* totals;
      if constexpr (D == Device::CPU) {
        cpu_totals.resize(channels * poses, 0.0);
        totals = cpu_totals.data();
      } else {
        cuda_totals = TPack<double, 1, D>::zeros({channels * poses});
        totals = cuda_totals.view.data();
      }
      Pair::template pose<KernelOps, D>(
          mgr,
          c,
          neighbors,
          int32_t(n_valid_rots),
          require_grad,
          deriv.view,
          totals);
      return std::vector<Tensor>{
          scores.tensor.reshape({channels, poses}),
          deriv.template cast<Vec<Real, 3>>().tensor};
    };
    return weighted ? run(std::true_type{}) : run(std::false_type{});
  });
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::ljlk_elec_weighted_rot(
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    const Tensor& score_weights,
    const Tensor& output_gradients,
    const Tensor& shared_dispatch_indices) {
  return dispatch_float_ret<D>(rot_coords, [&](auto real) {
    using Real = decltype(real);
    using Grad = std::conditional_t<D == Device::CUDA, double, Real>;
    auto& mgr = shared_ctx_mgr();
    auto disp = detail::resolve_rot_dispatch<D, Real>(
        mgr, rot_coords, a, a[14], shared_dispatch_indices, Real(max_dis));
    auto c = detail::bind_fused_pair<D, Real, 2>(rot_coords, a);
    c.dispatch_indices = disp.view;
    c.score_weights = TCAST(score_weights);
    TView<Real, 1, D> upstream = TCAST(output_gradients);
    bool const bwd =
        shared_dispatch_indices.size(0) == 3 && upstream.size(0) != 0;
    auto scores =
        TPack<Real, 4, D>::empty({1, 1, 1, bwd ? 0 : disp.view.size(1)});
    c.output = scores.view;
    auto deriv = bwd ? TPack<Vec<Grad, 3>, 2, D>::zeros({1, rot_coords.size(0)})
                     : TPack<Vec<Grad, 3>, 2, D>::empty({1, 0});
    auto run = [&](auto backward) {
      score::ljlk::potentials::ljlk_elec_native_forward<
          decltype(backward)::value,
          true,
          true,
          KernelOps,
          D>(mgr, c, {}, upstream, -1, deriv.view, nullptr);
    };
    if (bwd)
      run(std::true_type{});
    else
      run(std::false_type{});
    return std::vector<Tensor>{
        scores.tensor.squeeze(1).squeeze(1),
        disp.tensor,
        deriv.template cast<Vec<Real, 3>>().tensor.squeeze(0)};
  });
}

}  // namespace tmol::torch_bridge
