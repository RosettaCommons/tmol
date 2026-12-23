// Standalone HBond pose forward Torch dispatch (compiled WITH --use_fast_math
// on CUDA).
#pragma once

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
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair,
    bool compute_derivs,
    bool allow_split_pairs) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    int64_t n_atoms = rot_coords.size(0);
    int64_t n_poses = a[2].size(0), max_blocks = a[2].size(1);
    bool accum_derivs = compute_derivs && !output_block_pair;
    auto nb = detail::resolve_pose_nb<D, Real>(
        mgr, rot_coords, a, a[13], Real(max_dis));
    auto run_hbond = [&](auto potential) {
      using namespace score::hbond::potentials;
      auto tup = score::common::with_pose_energy_accumulation<D, Real>(
          output_block_pair, [&](auto prec) {
            using EReal = decltype(prec);
            auto dV = accum_derivs
                          ? TPack<Vec<EReal, 3>, 2, D>::zeros({1, n_atoms})
                          : TPack<Vec<EReal, 3>, 2, D>::empty({1, 0});
            auto sc = output_block_pair
                          ? TPack<EReal, 4, D>::zeros(
                                {1, n_poses, max_blocks, max_blocks})
                          : TPack<EReal, 4, D>::zeros({1, n_poses, 1, 1});
            auto c = detail::bind_hbond_ctx<D, Real, 4, 1, 2, EReal, EReal>(
                rot_coords, a);
            c.dispatch_indices = nb.view;
            c.output = sc.view;
            c.dV_dcoords = dV.view;
            if constexpr (std::is_same_v<EReal, Real>) c.dTdV = sc.view;
            c.output_block_pair_energies = output_block_pair;
            c.accumulate_derivs = accum_derivs;
            launch_hbond_pose<decltype(potential), KernelOps, D>(
                mgr,
                c,
                nb.view,
                allow_split_pairs && a.back().size(0) == 0);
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
