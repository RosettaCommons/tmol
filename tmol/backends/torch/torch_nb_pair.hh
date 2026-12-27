// Standalone atom-pair, HBond, and weighted fused sum nonbonded Torch
// dispatch implementations (compiled WITH --use_fast_math on CUDA).
#pragma once

#include <cstdint>
#include <tuple>
#include <type_traits>
#include <vector>

#include <tmol/backends/torch/nonbonded_inputs.hh>
#include <tmol/backends/torch/torch_common.hh>
#include <tmol/backends/torch/torch_dispatch_decls.hh>
#include <tmol/kernels/atom_pair_kernel.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/pose_energy_accumulation.hh>
#include <tmol/score/common/sphere_overlap_dispatch.hh>
#include <tmol/score/hbond/potentials/native_hbond_pose.hh>

namespace tmol::torch_bridge {

namespace detail {
template <Device D>
std::vector<Tensor> nb_hbond_pose_fwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair,
    bool compute_derivs,
    bool allow_split_pairs);

template <class Real, class HBond, class Pair>
void dispatch_nonbonded(int64_t id, HBond hbond, Pair pair) {
  switch (id) {
#define TMOL_PAIR_CASE(name, type, id, layout) \
  case id:                                     \
    return pair(kernels::AtomPairKernel<type, layout>{});
    TMOL_PAIR_SCORES(TMOL_PAIR_CASE)
#undef TMOL_PAIR_CASE
#define TMOL_HBOND_CASE(name, type, id) \
  case id:                              \
    return hbond(type<Real, int32_t>{});
    TMOL_HBOND_SCORES(TMOL_HBOND_CASE)
#undef TMOL_HBOND_CASE
    default:
      TORCH_CHECK(false, "unknown nonbonded score op_id");
  }
}
}  // namespace detail

template <Device D, typename Real>
inline Tensor nb_pose_bwd_typed(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& block_neighbors,
    const Tensor& dTdV) {
  auto& mgr = shared_ctx_mgr();
  using Int = int32_t;
  int64_t n_atoms = rot_coords.size(0);
  int64_t n_poses = a[2].size(0), max_blocks = a[2].size(1);
  TView<Int, 1, D> nb = TCAST(block_neighbors);
  auto dV = TPack<Vec<Real, 3>, 1, D>::zeros({n_atoms});
  auto const triangle = score::common::checked_triangular_size(
      max_blocks, true, "nonbonded derivative dispatch");
  detail::dispatch_nonbonded<Real>(
      op_id,
      [&](auto potential) {
        using namespace score::hbond::potentials;
        auto c = detail::bind_hbond_ctx<D, Real, 4, 1, 1>(rot_coords, a);
        c.dispatch_indices = nb;
        c.output = TCAST(dTdV);
        c.dTdV = c.output;
        c.dV_dcoords = dV.view;
        c.max_n_upper_triangle_inds = triangle;
        c.output_block_pair_energies = true;
        c.accumulate_derivs = true;
        LAUNCH_BOX_128_OCC(4);
        HBondEvaluator<
            decltype(potential),
            PairEvaluationMode::Backward,
            KernelOps,
            D,
            launch_t,
            decltype(c)>
            eval{c};
        score::common::sphere_overlap::
            launch_precomputed_block_neighbors<KernelOps, D, launch_t, Int>(
                mgr, nb, int(n_poses), int(max_blocks), eval);
      },
      [&](auto pair) {
        using Pair = decltype(pair);
        auto c = detail::bind_atom_pair<typename Pair::Layout, D, Real, 4>(
            rot_coords, a);
        c.dTdV = TCAST(dTdV);
        int64_t gs[] = {1, n_atoms}, st[] = {n_atoms, 1};
        c.dV_dcoords = TView<Vec<Real, 3>, 2, D>(dV.view.data(), gs, st);
        c.max_n_upper_triangle_inds = triangle;
        Pair::template backward<KernelOps, D>(mgr, c, int(n_poses), nb);
      });
  return dV.tensor;
}

template <Device D, typename Real>
inline Tensor weighted_fused_sum_fwd_typed(
    const Tensor& lanes,
    const Tensor& weights,
    int64_t f_begin,
    int64_t f_width) {
  auto& mgr = shared_ctx_mgr();
  TView<Real, 2, D> sl = TCAST(lanes), sw = TCAST(weights);
  int nl = int(sl.size(0)), np = int(sl.size(1));
  int fb = int(f_begin), fw = int(f_width);
  auto res = TPack<Real, 1, D>::empty({np});
  auto rv = res.view;
  LAUNCH_BOX_32_OCC_AS(launch_t, 32);
  KernelOps<D>::template forall<launch_t>(mgr, np, [=] TMOL_DEVICE_FUNC(int p) {
    Real tot = 0;
    for (int l = 0; l < nl; ++l) {
      if (l == fb) {
        tot += sl[l][p];
      } else {
        int wi = l > fb ? l + fw - 1 : l;
        tot += sw[wi][0] * sl[l][p];
      }
    }
    rv[p] = tot;
  });
  return res.tensor;
}

template <Device D, typename Real>
inline Tensor weighted_fused_sum_bwd_typed(
    const Tensor& out_grad,
    const Tensor& weights,
    int64_t n_lanes,
    int64_t f_begin,
    int64_t f_width) {
  auto& mgr = shared_ctx_mgr();
  TView<Real, 1, D> og = TCAST(out_grad);
  TView<Real, 2, D> sw = TCAST(weights);
  int nl = int(n_lanes), np = int(og.size(0));
  int fb = int(f_begin), fw = int(f_width);
  auto res = TPack<Real, 2, D>::empty({nl, np});
  auto rv = res.view;
  LAUNCH_BOX_32_OCC_AS(launch_t, 32);
  KernelOps<D>::template forall<launch_t>(
      mgr, nl * np, [=] TMOL_DEVICE_FUNC(int idx) {
        int l = idx / np, p = idx - l * np;
        Real mul = 1;
        if (l != fb) mul = sw[l > fb ? l + fw - 1 : l][0];
        rv[l][p] = mul * og[p];
      });
  return res.tensor;
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::nb_pose_fwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair,
    bool compute_derivs,
    bool allow_split_pairs) {
  switch (op_id) {
#define TMOL_HBOND_CASE(name, type, id)  \
  case id:                               \
    return detail::nb_hbond_pose_fwd<D>( \
        op_id,                           \
        rot_coords,                      \
        a,                               \
        max_dis,                         \
        output_block_pair,               \
        compute_derivs,                  \
        allow_split_pairs);
    TMOL_HBOND_SCORES(TMOL_HBOND_CASE)
#undef TMOL_HBOND_CASE
    default:
      break;
  }
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    int64_t n_atoms = rot_coords.size(0);
    int64_t n_poses = a[2].size(0), max_blocks = a[2].size(1);
    bool accum_derivs = compute_derivs && !output_block_pair;
    auto nb = detail::resolve_pose_nb<D, Real>(
        mgr, rot_coords, a, a[13], Real(max_dis));
    auto run_pair = [&](auto pair) {
      using Pair = decltype(pair);
      auto dV =
          accum_derivs
              ? TPack<Vec<Real, 3>, 2, D>::zeros({Pair::channels, n_atoms})
              : TPack<Vec<Real, 3>, 2, D>::empty({Pair::channels, 0});
      auto sc = output_block_pair
                    ? TPack<Real, 4, D>::zeros(
                          {Pair::channels, n_poses, max_blocks, max_blocks})
                    : TPack<Real, 4, D>::zeros({Pair::channels, n_poses, 1, 1});
      std::vector<double> cpu_tot;
      if constexpr (D == Device::CPU && !Pair::charged)
        if (!output_block_pair)
          cpu_tot.resize(size_t(Pair::channels) * n_poses, 0.0);
      auto c = detail::bind_atom_pair<typename Pair::Layout, D, Real, 4>(
          rot_coords, a);
      c.output = sc.view;
      c.dV_dcoords = dV.view;
      c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
          max_blocks, true, "atom-pair dispatch");
      c.output_block_pair_energies = output_block_pair;
      Pair::template pose<KernelOps, D>(
          mgr, c, nb.view, int(n_poses), compute_derivs, cpu_tot.data());
      out = {sc.tensor, dV.tensor, nb.tensor};
    };
    switch (op_id) {
#define TMOL_PAIR_CASE(name, type, id, layout) \
  case id:                                     \
    return run_pair(kernels::AtomPairKernel<type, layout>{});
      TMOL_PAIR_SCORES(TMOL_PAIR_CASE)
#undef TMOL_PAIR_CASE
      default:
        TORCH_CHECK(false, "unknown nonbonded score op_id");
    }
  });
  return out;
}

template <Device D>
Tensor NonbondedDispatch<D>::nb_pose_bwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& block_neighbors,
    const Tensor& dTdV) {
  return dispatch_float_ret<D>(rot_coords, [&](auto r) {
    return nb_pose_bwd_typed<D, decltype(r)>(
        op_id, rot_coords, a, block_neighbors, dTdV);
  });
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::nb_rot_fwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair,
    bool compute_derivs) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    int64_t n_atoms = rot_coords.size(0), n_poses = a[2].size(0);
    detail::dispatch_nonbonded<Real>(
        op_id,
        [&](auto potential) {
          using namespace score::hbond::potentials;
          auto disp = detail::resolve_rot_dispatch<D, Real>(
              mgr, rot_coords, a, a[14], a.back(), Real(max_dis));
          auto dV = compute_derivs
                        ? TPack<Vec<Real, 3>, 2, D>::zeros({1, n_atoms})
                        : TPack<Vec<Real, 3>, 2, D>::empty({1, 0});
          auto sc = output_block_pair
                        ? TPack<Real, 2, D>::zeros({1, disp.view.size(1)})
                        : TPack<Real, 2, D>::zeros({1, n_poses});
          auto c = detail::bind_hbond_ctx<D, Real, 2, 2, 2>(rot_coords, a);
          c.dispatch_indices = disp.view;
          c.output = sc.view;
          c.dV_dcoords = dV.view;
          c.dTdV = sc.view;
          c.output_block_pair_energies = output_block_pair;
          c.accumulate_derivs = compute_derivs;
          launch_hbond_rotamer<decltype(potential), false, KernelOps, D>(
              mgr, c);
          out = {sc.tensor, dV.tensor, disp.tensor};
        },
        [&](auto pair) {
          using Pair = decltype(pair);
          auto disp = detail::resolve_rot_dispatch<D, Real>(
              mgr,
              rot_coords,
              a,
              a[14],
              Pair::charged ? a.back() : Tensor(),
              Real(max_dis));
          auto dV = TPack<Vec<Real, 3>, 2, D>::empty({Pair::channels, 0});
          auto sc = output_block_pair
                        ? TPack<Real, 2, D>::zeros(
                              {Pair::channels, disp.view.size(1)})
                        : TPack<Real, 2, D>::zeros({Pair::channels, n_poses});
          auto c = detail::bind_atom_pair<typename Pair::Layout, D, Real, 2>(
              rot_coords, a);
          c.dispatch_indices = disp.view;
          c.output = sc.view;
          c.output_block_pair_energies = true;
          Pair::template rotamers<KernelOps, D>(mgr, c);
          out = {sc.tensor, dV.tensor, disp.tensor};
        });
  });
  return out;
}

template <Device D>
Tensor NonbondedDispatch<D>::nb_rot_bwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& dispatch_indices,
    const Tensor& dTdV) {
  Tensor out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    int64_t n_atoms = rot_coords.size(0), n_poses = a[2].size(0);
    detail::dispatch_nonbonded<Real>(
        op_id,
        [&](auto potential) {
          using namespace score::hbond::potentials;
          auto dV = TPack<Vec<Real, 3>, 1, D>::zeros({n_atoms});
          auto c = detail::bind_hbond_ctx<D, Real, 2, 2, 1>(rot_coords, a);
          c.dispatch_indices = TCAST(dispatch_indices);
          c.output = TCAST(dTdV);
          c.dTdV = c.output;
          c.dV_dcoords = dV.view;
          c.output_block_pair_energies = true;
          c.accumulate_derivs = true;
          launch_hbond_rotamer<decltype(potential), true, KernelOps, D>(mgr, c);
          out = dV.tensor;
        },
        [&](auto pair) {
          using Pair = decltype(pair);
          using Grad = std::conditional_t<
              Pair::charged && D == Device::CUDA && std::is_same_v<Real, float>,
              double,
              Real>;
          auto dV = TPack<Vec<Grad, 3>, 2, D>::zeros({1, n_atoms});
          auto c =
              detail::bind_atom_pair<typename Pair::Layout, D, Real, 2, Grad>(
                  rot_coords, a);
          c.dispatch_indices = TCAST(dispatch_indices);
          c.dTdV = TCAST(dTdV);
          c.dV_dcoords = dV.view;
          Pair::template backward<KernelOps, D>(mgr, c, int(n_poses));
          out = dV.template cast<Vec<Real, 3>>().tensor;
        });
  });
  return out;
}

template <Device D>
Tensor NonbondedDispatch<D>::weighted_fused_sum_fwd(
    const Tensor& lanes,
    const Tensor& weights,
    int64_t f_begin,
    int64_t f_width) {
  return dispatch_float_ret<D>(lanes, [&](auto r) {
    return weighted_fused_sum_fwd_typed<D, decltype(r)>(
        lanes, weights, f_begin, f_width);
  });
}

template <Device D>
Tensor NonbondedDispatch<D>::weighted_fused_sum_bwd(
    const Tensor& out_grad,
    const Tensor& weights,
    int64_t n_lanes,
    int64_t f_begin,
    int64_t f_width) {
  return dispatch_float_ret<D>(out_grad, [&](auto r) {
    return weighted_fused_sum_bwd_typed<D, decltype(r)>(
        out_grad, weights, n_lanes, f_begin, f_width);
  });
}

}  // namespace tmol::torch_bridge
