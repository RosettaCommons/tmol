#pragma once
// Standalone HBond pose forward Torch dispatch (compiled WITH --use_fast_math
// on CUDA).

#include <cstdint>
#include <tuple>
#include <type_traits>
#include <vector>

#include <tmol/backends/torch/nonbonded_inputs.hh>
#include <tmol/backends/torch/torch_common.hh>
#include <tmol/backends/torch/torch_dispatch_decls.hh>
#include <tmol/native_scores.hh>
#include <tmol/score/common/pose_energy_accumulation.hh>
#include <tmol/score/hbond/potentials/native_hbond_pose.hh>

namespace tmol::torch_bridge::detail {

template <Device D>
std::vector<Tensor> nb_hbond_pose_fwd(
    int64_t op_id,
    const Tensor& coords,
    TensorArgs a,
    double max_dis,
    bool pair_output,
    bool derivs,
    bool split) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    int64_t n_atoms = coords.size(0);
    int64_t n_poses = a[2].size(0), max_blocks = a[2].size(1);
    bool accum_derivs = derivs && !pair_output;
    auto nb =
        detail::resolve_pose_nb<D, Real>(mgr, coords, a, a[13], Real(max_dis));
    auto run_hbond = [&](auto potential) {
      using namespace score::hbond::potentials;
      auto tup = score::common::with_pose_energy_accumulation<D, Real>(
          pair_output, [&](auto prec) {
            using EReal = decltype(prec);
            auto dV =
                detail::pair_derivatives<D, EReal>(accum_derivs, 1, n_atoms);
            auto sc = detail::pose_scores<D, EReal>(
                1, n_poses, max_blocks, pair_output);
            auto c = detail::bind_hbond_ctx<D, Real, 4, 1, 2, EReal, EReal>(
                coords, a);
            c.dispatch_indices = nb.view;
            c.output = sc.view;
            c.dV_dcoords = dV.view;
            if constexpr (std::is_same_v<EReal, Real>) c.dTdV = sc.view;
            c.output_block_pair_energies = pair_output;
            c.accumulate_derivs = accum_derivs;
            launch_hbond_pose<decltype(potential), KernelOps, D>(
                mgr, c, nb.view, split && a.back().size(0) == 0);
            return std::make_tuple(
                sc.template cast<Real>().tensor,
                dV.template cast<Vec<Real, 3>>().tensor);
          });
      out = {std::get<0>(tup), std::get<1>(tup), nb.tensor};
    };
    switch (op_id) {
#define TMOL_HBOND_CASE(name, type, id) \
  case id:                              \
    return run_hbond(type<Real, int32_t>{});
      TMOL_HBOND_SCORES(TMOL_HBOND_CASE)
#undef TMOL_HBOND_CASE
      default:
        TORCH_CHECK(false, "unknown hbond score op_id");
    }
  });
  return out;
}

}  // namespace tmol::torch_bridge::detail
