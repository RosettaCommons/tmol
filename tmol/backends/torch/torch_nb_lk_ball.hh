// LK-Ball nonbonded Torch dispatch implementations (compiled WITH
// --use_fast_math on CUDA).
#pragma once

#include <cstdint>
#include <type_traits>
#include <vector>

#include <tmol/backends/torch/nonbonded_inputs.hh>
#include <tmol/backends/torch/torch_common.hh>
#include <tmol/backends/torch/torch_dispatch_decls.hh>
#include <tmol/backends/torch/water_gen.hh>
#include <tmol/score/common/pose_energy_accumulation.hh>
#include <tmol/score/lk_ball/potentials/constants.hh>
#include <tmol/score/lk_ball/potentials/lk_ball_pose_kernels.hh>
#include <tmol/score/lk_ball/potentials/native_lk_ball_score_water.hh>

namespace tmol::torch_bridge {

namespace detail {
template <Device D, int Rank, bool Backward, class Run>
std::vector<Tensor> dispatch_water_pair(
    WaterScore op,
    const Tensor& coords,
    const Tensor& waters,
    const std::vector<Tensor>& args,
    Run run,
    bool output_block_pair = false) {
  using namespace score::lk_ball::potentials;
  auto& mgr = shared_ctx_mgr();
  std::vector<Tensor> out;
  dispatch_float_dev<D>(coords, [&](auto real) {
    using Real = decltype(real);
    using Accum = std::conditional_t<
        D == Device::CUDA && std::is_same_v<Real, float>,
        double,
        Real>;
    auto launch = [&](auto potential) {
      if constexpr (Backward) {
        auto c = bind_lk_ball_ctx<D, Real, Rank, Accum>(coords, waters, args);
        auto atoms = Rank == 4 ? waters.size(0) : coords.size(0);
        auto dP = TPack<Vec<Accum, 3>, 1, D>::zeros({atoms});
        auto dW = TPack<Vec<Accum, 3>, 2, D>::zeros({atoms, lk_max_n_water});
        c.dV_d_pose_coords = dP.view;
        c.dV_d_water_coords = dW.view;
        // A joint backward already propagated water derivatives to atoms.
        bool joint = run(mgr, potential, c, real);
        out = {
            dP.template cast<Vec<Real, 3>>().tensor,
            joint ? Tensor() : dW.template cast<Vec<Real, 3>>().tensor};
      } else {
        score::common::with_pose_energy_accumulation<D, Real>(
            output_block_pair, [&](auto energy_prec) {
              using EReal = decltype(energy_prec);
              auto c = bind_lk_ball_ctx<D, Real, Rank, Real, EReal>(
                  coords, waters, args);
              out = run(mgr, potential, c, real, energy_prec);
            });
      }
    };
    switch (op) {
#define TMOL_WATER_CASE(name, type) \
  case WaterScore::name:            \
    return launch(type<Real, lk_max_n_water>{});
      TMOL_WATER_PAIR_SCORES(TMOL_WATER_CASE)
#undef TMOL_WATER_CASE
    }
  });
  return out;
}
}  // namespace detail

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::lk_ball_pose_fwd(
    WaterScore op,
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair) {
  return detail::dispatch_water_pair<D, 4, false>(
      op,
      rot_coords,
      water_coords,
      a,
      [&](auto& mgr, auto potential, auto& c, auto real, auto accum)
          -> std::vector<Tensor> {
        using Real = decltype(real);
        using Accum = decltype(accum);
        using namespace score::lk_ball::potentials;
        int64_t n_poses = a[7].size(0), max_blocks = a[2].size(1);
        auto nb = detail::resolve_pose_nb<D, Real>(
            mgr, rot_coords, a, a[14], Real(max_dis));
        auto width = output_block_pair ? max_blocks : 1;
        auto sc = TPack<Accum, 4, D>::zeros(
            {n_lk_ball_score_types, n_poses, width, width});
        c.output = sc.view;
        c.output_block_pair_energies = output_block_pair;
        lk_ball_pose_native<decltype(potential), false, KernelOps>(
            mgr,
            c,
            nb.view,
            int(n_poses),
            !output_block_pair && a.back().size(0) == 0);
        return {sc.template cast<Real>().tensor, nb.tensor};
      },
      output_block_pair);
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::lk_ball_pose_bwd(
    WaterScore op,
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    const Tensor& block_neighbors,
    const Tensor& dTdV,
    bool block_pair_scoring,
    bool allow_split_pairs,
    const std::vector<Tensor>& water_meta) {
  return detail::dispatch_water_pair<D, 4, true>(
      op,
      rot_coords,
      water_coords,
      a,
      [&](auto& mgr, auto potential, auto& c, auto real) {
        using Real = decltype(real);
        using namespace score::lk_ball::potentials;
        int64_t n_poses = a[7].size(0);
        TView<int32_t, 1, D> nb = TCAST(block_neighbors);
        c.dTdV = TCAST(dTdV);
        c.block_pair_scoring = block_pair_scoring;
        allow_split_pairs = allow_split_pairs && a.back().size(0) == 0;
        if constexpr (D == Device::CUDA && std::is_same_v<Real, float>) {
          if (!water_meta.empty()) {
            auto wctx = torch_bridge::detail::bind_water_inputs<D, Real>(
                rot_coords, water_meta);
            lk_ball_score_water_backward<decltype(potential), KernelOps>(
                mgr, c, wctx, nb, int(n_poses), allow_split_pairs);
            return true;
          }
        }
        lk_ball_pose_native<decltype(potential), true, KernelOps>(
            mgr, c, nb, int(n_poses), allow_split_pairs);
        return false;
      });
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::lk_ball_rot_fwd(
    WaterScore op,
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair) {
  return detail::dispatch_water_pair<D, 2, false>(
      op,
      rot_coords,
      water_coords,
      a,
      [&](auto& mgr, auto potential, auto& c, auto real, auto accum)
          -> std::vector<Tensor> {
        using Real = decltype(real);
        using Accum = decltype(accum);
        using namespace score::lk_ball::potentials;
        int64_t n_poses = a[7].size(0);
        auto disp = detail::resolve_rot_dispatch<D, Real>(
            mgr, rot_coords, a, a[15], a.back(), Real(max_dis));
        auto sc = TPack<Accum, 2, D>::zeros(
            {n_lk_ball_score_types,
             output_block_pair ? disp.view.size(1) : n_poses});
        c.dispatch_indices = disp.view;
        c.output = sc.view;
        c.output_block_pair_energies = output_block_pair;
        lk_ball_rotamer_native<decltype(potential), false, KernelOps, D>(
            mgr, c);
        return {sc.template cast<Real>().tensor, disp.tensor};
      },
      output_block_pair);
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::lk_ball_rot_bwd(
    WaterScore op,
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    const Tensor& dispatch_indices,
    const Tensor& dTdV) {
  return detail::dispatch_water_pair<D, 2, true>(
      op,
      rot_coords,
      water_coords,
      a,
      [&](auto& mgr, auto potential, auto& c, auto real) {
        using Real = decltype(real);
        using namespace score::lk_ball::potentials;
        c.dispatch_indices = TCAST(dispatch_indices);
        TView<Real, 2, D> dv = TCAST(dTdV);
        int64_t ws[] = {4, dv.size(1), 1, 1},
                wst[] = {dv.stride(0), dv.stride(1), 1, 1};
        c.dTdV = TView<Real, 4, D>(dv.data(), ws, wst);
        lk_ball_rotamer_native<decltype(potential), true, KernelOps, D>(mgr, c);
        return false;
      });
}

}  // namespace tmol::torch_bridge
