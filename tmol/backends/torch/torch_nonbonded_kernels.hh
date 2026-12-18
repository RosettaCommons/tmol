// Shared CPU/CUDA nonbonded Torch kernel dispatch (compiled WITH
// --use_fast_math on CUDA).
#pragma once

#include <cstdint>
#include <type_traits>
#include <vector>

#include <tmol/backends/torch/neighbor_dispatch.hh>
#include <tmol/backends/torch/nonbonded_inputs.hh>
#include <tmol/backends/torch/torch_common.hh>
#include <tmol/backends/torch/water_gen.hh>

#include <tmol/score/common/counting.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/pose_energy_accumulation.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/kernels/atom_pair.hh>
#include <tmol/score/hbond/potentials/native_hbond_pose.hh>
#include <tmol/score/ljlk/potentials/ljlk_elec_ctx.hh>
#include <tmol/score/ljlk/potentials/ljlk_elec_pose_kernels.hh>
#include <tmol/score/lk_ball/potentials/constants.hh>
#include <tmol/score/lk_ball/potentials/lk_ball_pose_kernels.hh>
#include <tmol/score/lk_ball/potentials/native_lk_ball_score_water.hh>

namespace tmol::torch_bridge {

namespace detail {
template <class Real, class HBond, class Pair>
void dispatch_nonbonded(int64_t id, HBond hbond, Pair pair) {
  switch (id) {
#define TMOL_PAIR_CASE(name, type, id, charged) \
  case id:                                      \
    return pair(kernels::AtomPairKernel<type, charged>{});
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
template <
    class Pair,
    Device D,
    typename Real,
    int Rank,
    typename GradReal = Real>
auto bind_atom_pair(const Tensor& xyz, const std::vector<Tensor>& args) {
  if constexpr (Pair::charged)
    return bind_elec_ctx<D, Real, Rank, GradReal>(xyz, args);
  else
    return bind_ljlk_ctx<D, Real, Rank>(xyz, args);
}
}  // namespace detail

template <
    bool RequireGrad,
    bool Weighted,
    bool RotPairs,
    Device D,
    typename Real>
std::tuple<Tensor, Tensor> run_ljlk_elec_typed(
    ContextManager& mgr,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    size_t o,
    TView<int32_t, 1, D> compact_nb,
    TView<int32_t, 2, D> rot_disp,
    TView<Real, 1, D> weights,
    TView<Real, 1, D> out_grads,
    int32_t n_valid_rots) {
  constexpr bool compute_scores = !RequireGrad || !RotPairs;
  constexpr int n_scores = Weighted ? 1 : 4;
  int64_t n_atoms = rot_coords.size(0);
  int64_t n_poses = a[2].size(0);
  int64_t n_outputs = RotPairs ? rot_disp.size(1) : n_poses;
  auto output_t = RotPairs
                      ? TPack<Real, 4, D>::empty(
                            {n_scores, 1, 1, compute_scores ? n_outputs : 0})
                      : TPack<Real, 4, D>::zeros({n_scores, n_outputs, 1, 1});
  std::vector<double> cpu_tot;
  TPack<double, 1, D> cuda_tot;
  double* pose_accum = nullptr;
  if constexpr (!RotPairs) {
    if constexpr (D == Device::CPU) {
      cpu_tot.resize(size_t(n_scores) * n_outputs, 0.0);
      pose_accum = cpu_tot.data();
    } else {
      cuda_tot = TPack<double, 1, D>::zeros({n_scores * n_outputs});
      pose_accum = cuda_tot.view.data();
    }
  }
  constexpr bool wide_grad =
      RequireGrad && D == Device::CUDA && std::is_same_v<Real, float>;
  using GradReal = std::conditional_t<wide_grad, double, Real>;
  auto dV_t =
      RequireGrad
          ? (wide_grad ? TPack<Vec<Real, 3>, 2, D>::empty({n_scores, n_atoms})
                       : TPack<Vec<Real, 3>, 2, D>::zeros({n_scores, n_atoms}))
          : TPack<Vec<Real, 3>, 2, D>::empty({n_scores, 0});
  TPack<Vec<GradReal, 3>, 2, D> wide_t;
  auto grad_v = [&]() {
    if constexpr (wide_grad) {
      wide_t = TPack<Vec<GradReal, 3>, 2, D>::zeros({n_scores, n_atoms});
      return wide_t.view;
    } else {
      return dV_t.view;
    }
  }();

  score::ljlk::potentials::ljlk_elec_native_forward<
      RequireGrad,
      Weighted,
      RotPairs,
      KernelOps,
      D,
      Real,
      int32_t>(
      mgr,
      TCAST(rot_coords),
      TCAST(a[0]),
      TCAST(a[2]),
      TCAST(a[4]),
      TCAST(a[6]),
      TCAST(a[10]),
      TCAST(a[o]),
      TCAST(a[o + 1]),
      TCAST(a[o + 2]),
      TCAST(a[o + 3]),
      TCAST(a[o + 4]),
      TCAST(a[o + 5]),
      TCAST(a[o + 6]),
      TCAST(a[o + 7]),
      TCAST(a[o + 8]),
      TCAST(a[o + 9]),
      TCAST(a[o + 10]),
      TCAST(a[o + 11]),
      TCAST(a[o + 12]),
      TCAST(a[o + 13]),
      compact_nb,
      rot_disp,
      weights,
      out_grads,
      n_valid_rots,
      output_t.view,
      grad_v,
      pose_accum);
  if constexpr (wide_grad) {
    auto dst = dV_t.view;
    int na = int(n_atoms);
    LAUNCH_BOX_32;
    KernelOps<D>::template forall<launch_t>(
        mgr, n_scores * na, [=] TMOL_DEVICE_FUNC(int idx) {
          int t = idx / na, at = idx % na;
          for (int k = 0; k < 3; ++k) dst[t][at][k] = Real(grad_v[t][at][k]);
        });
  }
  return {output_t.tensor, dV_t.tensor};
}

template <Device D, typename Real>
inline Tensor nb_pose_bwd_typed(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& block_neighbors,
    const Tensor& dTdV) {
  Tensor out;
  auto& mgr = shared_ctx_mgr();
  using Int = int32_t;
  int64_t n_atoms = rot_coords.size(0);
  int64_t n_poses = a[2].size(0), max_blocks = a[2].size(1);
  TView<Int, 1, D> nb = TCAST(block_neighbors);
  detail::dispatch_nonbonded<Real>(
      op_id,
      [&](auto potential) {
        using namespace score::hbond::potentials;
        auto dV = TPack<Vec<Real, 3>, 1, D>::zeros({n_atoms});
        auto c = detail::bind_hbond_ctx<D, Real, 4, 1, 1>(rot_coords, a);
        c.dispatch_indices = nb;
        c.output = TCAST(dTdV);
        c.dTdV = c.output;
        c.dV_dcoords = dV.view;
        c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
            max_blocks, true, "hydrogen-bond derivative block-pair dispatch");
        c.output_block_pair_energies = true;
        c.accumulate_derivs = true;
        LAUNCH_BOX_32;
        HBondEvaluator<
            decltype(potential),
            PairEvaluationMode::Backward,
            KernelOps,
            D,
            decltype(c)>
            eval{c};
        score::common::sphere_overlap::
            launch_precomputed_block_neighbors<KernelOps, D, launch_t, Int>(
                mgr, nb, int(n_poses), int(max_blocks), eval);
        out = dV.tensor;
      },
      [&](auto pair) {
        using Pair = decltype(pair);
        auto dV = TPack<Vec<Real, 3>, 1, D>::zeros({n_atoms});
        auto c = detail::bind_atom_pair<Pair, D, Real, 4>(rot_coords, a);
        c.dTdV = TCAST(dTdV);
        int64_t gs[] = {1, n_atoms}, st[] = {n_atoms, 1};
        c.dV_dcoords = TView<Vec<Real, 3>, 2, D>(dV.view.data(), gs, st);
        c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
            max_blocks, true, "atom-pair derivative dispatch");
        Pair::template backward<KernelOps, D>(mgr, c, int(n_poses), nb);
        out = dV.tensor;
      });
  return out;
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
struct NonbondedDispatch {
  static std::vector<Tensor> nb_pose_fwd(
      int64_t op_id,
      const Tensor& rot_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      bool output_block_pair,
      bool compute_derivs,
      bool allow_split_pairs);
  static Tensor nb_pose_bwd(
      int64_t op_id,
      const Tensor& rot_coords,
      const std::vector<Tensor>& a,
      const Tensor& block_neighbors,
      const Tensor& dTdV);
  static std::vector<Tensor> nb_rot_fwd(
      int64_t op_id,
      const Tensor& rot_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      bool output_block_pair,
      bool compute_derivs);
  static Tensor nb_rot_bwd(
      int64_t op_id,
      const Tensor& rot_coords,
      const std::vector<Tensor>& a,
      const Tensor& dispatch_indices,
      const Tensor& dTdV);
  static std::vector<Tensor> ljlk_elec_pose_fwd(
      const Tensor& rot_coords,
      const std::vector<Tensor>& a,
      const Tensor& score_weights,
      bool weighted,
      bool require_grad,
      int64_t n_valid_rots);
  static std::vector<Tensor> ljlk_elec_weighted_rot(
      const Tensor& rot_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      const Tensor& score_weights,
      const Tensor& output_gradients,
      const Tensor& shared_dispatch_indices);
  static Tensor weighted_fused_sum_fwd(
      const Tensor& lanes,
      const Tensor& weights,
      int64_t f_begin,
      int64_t f_width);
  static Tensor weighted_fused_sum_bwd(
      const Tensor& out_grad,
      const Tensor& weights,
      int64_t n_lanes,
      int64_t f_begin,
      int64_t f_width);
  static std::vector<Tensor> lk_ball_pose_fwd(
      WaterScore op,
      const Tensor& rot_coords,
      const Tensor& water_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      bool output_block_pair);
  static std::vector<Tensor> lk_ball_pose_bwd(
      WaterScore op,
      const Tensor& rot_coords,
      const Tensor& water_coords,
      const std::vector<Tensor>& a,
      const Tensor& block_neighbors,
      const Tensor& dTdV,
      bool block_pair_scoring,
      bool allow_split_pairs,
      const std::vector<Tensor>& water_meta);
  static std::vector<Tensor> lk_ball_rot_fwd(
      WaterScore op,
      const Tensor& rot_coords,
      const Tensor& water_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      bool output_block_pair);
  static std::vector<Tensor> lk_ball_rot_bwd(
      WaterScore op,
      const Tensor& rot_coords,
      const Tensor& water_coords,
      const std::vector<Tensor>& a,
      const Tensor& dispatch_indices,
      const Tensor& dTdV);
};

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::nb_pose_fwd(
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
    using Int = int32_t;
    int64_t n_atoms = rot_coords.size(0);
    int64_t n_poses = a[2].size(0), max_blocks = a[2].size(1);
    bool accum_derivs = compute_derivs && !output_block_pair;
    detail::dispatch_nonbonded<Real>(
        op_id,
        [&](auto potential) {
          using namespace score::hbond::potentials;
          auto nb = detail::resolve_pose_nb<D, Real>(
              mgr, rot_coords, a, a[14], a[34], Real(hbond_neighbor_reach()));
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
                c.max_n_upper_triangle_inds =
                    score::common::checked_triangular_size(
                        max_blocks, true, "hydrogen-bond block-pair dispatch");
                c.output_block_pair_energies = output_block_pair;
                c.accumulate_derivs = accum_derivs;
                LAUNCH_BOX_32;
                auto launch = [&](auto eval) {
                  score::common::sphere_overlap::
                      launch_precomputed_block_neighbors<
                          KernelOps,
                          D,
                          launch_t,
                          Int>(
                          mgr, nb.view, int(n_poses), int(max_blocks), eval);
                };
                launch_hbond_pose<decltype(potential), KernelOps, D>(
                    c,
                    int(n_poses),
                    int(nb.view.size(0) - 1),
                    allow_split_pairs && a[34].size(0) == 0,
                    launch);
                return std::make_tuple(
                    sc.template cast<Real>().tensor,
                    dV.template cast<Vec<Real, 3>>().tensor);
              });
          out = {std::get<0>(tup), std::get<1>(tup), nb.tensor};
        },
        [&](auto pair) {
          using Pair = decltype(pair);
          auto nb = detail::resolve_pose_nb<D, Real>(
              mgr,
              rot_coords,
              a,
              a[13],
              a[Pair::charged ? 21 : 23],
              Real(max_dis));
          auto dV =
              accum_derivs
                  ? TPack<Vec<Real, 3>, 2, D>::zeros({Pair::channels, n_atoms})
                  : TPack<Vec<Real, 3>, 2, D>::empty({Pair::channels, 0});
          auto sc =
              output_block_pair
                  ? TPack<Real, 4, D>::zeros(
                        {Pair::channels, n_poses, max_blocks, max_blocks})
                  : TPack<Real, 4, D>::zeros({Pair::channels, n_poses, 1, 1});
          std::vector<double> cpu_tot;
          if constexpr (D == Device::CPU && !Pair::charged)
            if (!output_block_pair)
              cpu_tot.resize(size_t(Pair::channels) * n_poses, 0.0);
          auto c = detail::bind_atom_pair<Pair, D, Real, 4>(rot_coords, a);
          c.output = sc.view;
          c.dV_dcoords = dV.view;
          c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
              max_blocks, true, "atom-pair dispatch");
          c.output_block_pair_energies = output_block_pair;
          Pair::template pose<KernelOps, D>(
              mgr, c, nb.view, int(n_poses), compute_derivs, cpu_tot.data());
          out = {sc.tensor, dV.tensor, nb.tensor};
        });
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
    using Int = int32_t;
    int64_t n_atoms = rot_coords.size(0), n_poses = a[2].size(0);
    detail::dispatch_nonbonded<Real>(
        op_id,
        [&](auto potential) {
          using namespace score::hbond::potentials;
          auto disp = detail::resolve_rot_dispatch<D, Real>(
              mgr, rot_coords, a, a[15], a[35], Real(hbond_neighbor_reach()));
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
              mgr, c, compute_derivs);
          out = {sc.tensor, dV.tensor, disp.tensor};
        },
        [&](auto pair) {
          using Pair = decltype(pair);
          auto disp = detail::resolve_rot_dispatch<D, Real>(
              mgr,
              rot_coords,
              a,
              a[14],
              Pair::charged ? a[22] : Tensor(),
              Real(max_dis));
          auto dV = TPack<Vec<Real, 3>, 2, D>::empty({Pair::channels, 0});
          auto sc = output_block_pair
                        ? TPack<Real, 2, D>::zeros(
                              {Pair::channels, disp.view.size(1)})
                        : TPack<Real, 2, D>::zeros({Pair::channels, n_poses});
          auto c = detail::bind_atom_pair<Pair, D, Real, 2>(rot_coords, a);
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
    using Int = int32_t;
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
              detail::bind_atom_pair<Pair, D, Real, 2, Grad>(rot_coords, a);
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
std::vector<Tensor> NonbondedDispatch<D>::ljlk_elec_pose_fwd(
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& score_weights,
    bool weighted,
    bool require_grad,
    int64_t n_valid_rots) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    auto empty_d = TPack<int32_t, 2, D>::empty({0, 0});
    auto empty_w = TPack<Real, 1, D>::empty({0});
    TView<int32_t, 1, D> nb = TCAST(a[25]);
    TView<Real, 1, D> wv =
        weighted ? TView<Real, 1, D>(TCAST(score_weights)) : empty_w.view;
    auto run = [&](auto rg_tag, auto w_tag) {
      return run_ljlk_elec_typed<
          decltype(rg_tag)::value,
          decltype(w_tag)::value,
          false,
          D,
          Real>(
          mgr,
          rot_coords,
          a,
          11,
          nb,
          empty_d.view,
          wv,
          empty_w.view,
          int32_t(n_valid_rots));
    };
    std::tuple<Tensor, Tensor> res;
    if (weighted) {
      res = require_grad ? run(std::true_type{}, std::true_type{})
                         : run(std::false_type{}, std::true_type{});
    } else {
      res = require_grad ? run(std::true_type{}, std::false_type{})
                         : run(std::false_type{}, std::false_type{});
    }
    Tensor sc = std::get<0>(res);
    sc = sc.reshape({sc.size(0), sc.size(1)});
    out = {sc, std::get<1>(res)};
  });
  return out;
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::ljlk_elec_weighted_rot(
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    const Tensor& score_weights,
    const Tensor& output_gradients,
    const Tensor& shared_dispatch_indices) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    auto disp = detail::resolve_rot_dispatch<D, Real>(
        mgr, rot_coords, a, a[14], shared_dispatch_indices, Real(max_dis));
    auto empty_nb = TPack<int32_t, 1, D>::empty({0});
    TView<Real, 1, D> wv = TCAST(score_weights);
    TView<Real, 1, D> og = TCAST(output_gradients);
    bool bwd = shared_dispatch_indices.size(0) == 3 && og.size(0) != 0;
    auto res =
        bwd ? run_ljlk_elec_typed<true, true, true, D, Real>(
                  mgr, rot_coords, a, 12, empty_nb.view, disp.view, wv, og, -1)
            : run_ljlk_elec_typed<false, true, true, D, Real>(
                  mgr, rot_coords, a, 12, empty_nb.view, disp.view, wv, og, -1);
    Tensor sc = std::get<0>(res).squeeze(1).squeeze(1);
    Tensor dV = std::get<1>(res).squeeze(0);
    out = {sc, disp.tensor, dV};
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

namespace detail {
template <Device D, class Run>
void dispatch_water_pair(WaterScore op, const Tensor& coords, Run run) {
  dispatch_float_dev<D>(coords, [&](auto real) {
    using Real = decltype(real);
    using Accum = std::conditional_t<
        D == Device::CUDA && std::is_same_v<Real, float>,
        double,
        Real>;
    switch (op) {
#define TMOL_WATER_CASE(name, type) \
  case WaterScore::name:            \
    return run(                     \
        real,                       \
        Accum{},                    \
        type<Real, score::lk_ball::potentials::lk_max_n_water>{});
      TMOL_WATER_PAIR_SCORES(TMOL_WATER_CASE)
#undef TMOL_WATER_CASE
    }
  });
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
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  detail::dispatch_water_pair<
      D>(op, rot_coords, [&](auto real, auto accum, auto potential) {
    using Real = decltype(real);
    using Accum = decltype(accum);
    using Int = int32_t;
    using namespace score::lk_ball::potentials;
    int64_t n_poses = a[7].size(0), max_blocks = a[2].size(1);
    auto nb = detail::resolve_pose_nb<D, Real>(
        mgr, rot_coords, a, a[14], a[23], Real(max_dis));
    auto sc =
        output_block_pair
            ? TPack<Accum, 4, D>::zeros(
                  {n_lk_ball_score_types, n_poses, max_blocks, max_blocks})
            : TPack<Accum, 4, D>::zeros({n_lk_ball_score_types, n_poses, 1, 1});
    auto c = detail::bind_lk_ball_ctx<D, Real, 4, Real, Accum>(
        rot_coords, water_coords, a);
    c.output = sc.view;
    c.n_block_pairs = score::common::checked_triangular_size(
        max_blocks, true, "LK-ball block-pair dispatch");
    c.output_block_pair_energies = output_block_pair;
    c.block_neighbors = nb.view;
    lk_ball_pose_native<decltype(potential), false, KernelOps, D, Real, Int>(
        mgr,
        c,
        nb.view,
        int(n_poses),
        !output_block_pair && a[23].size(0) == 0);
    out = {sc.template cast<Real>().tensor, nb.tensor};
  });
  return out;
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
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  detail::dispatch_water_pair<D>(
      op, rot_coords, [&](auto real, auto accum, auto potential) {
        using Real = decltype(real);
        using Accum = decltype(accum);
        using Int = int32_t;
        using namespace score::lk_ball::potentials;
        int64_t n_poses = a[7].size(0), max_blocks = a[2].size(1);
        int64_t n_atoms = water_coords.size(0);
        auto dP = TPack<Vec<Accum, 3>, 1, D>::zeros({n_atoms});
        auto dW = TPack<Vec<Accum, 3>, 2, D>::zeros({n_atoms, lk_max_n_water});
        TView<Int, 1, D> nb = TCAST(block_neighbors);
        auto c = detail::bind_lk_ball_ctx<D, Real, 4, Accum>(
            rot_coords, water_coords, a);
        c.block_neighbors = nb;
        c.dTdV = TCAST(dTdV);
        c.dV_d_pose_coords = dP.view;
        c.dV_d_water_coords = dW.view;
        c.n_block_pairs = score::common::checked_triangular_size(
            max_blocks, true, "LK-ball derivative block-pair dispatch");
        c.block_pair_scoring = block_pair_scoring;
        c.output_block_pair_energies = false;
        allow_split_pairs = allow_split_pairs && a[23].size(0) == 0;
        if constexpr (D == Device::CUDA && std::is_same_v<Real, float>) {
          if (!water_meta.empty()) {
            auto wctx = torch_bridge::detail::bind_water_inputs<D, Real>(
                water_meta[0], water_meta, 1);
            lk_ball_score_water_backward<
                decltype(potential),
                false,
                KernelOps,
                D,
                Real,
                Int>(mgr, c, wctx, nb, int(n_poses), allow_split_pairs);
            out = {dP.template cast<Vec<Real, 3>>().tensor, Tensor()};
            return;
          }
        }
        lk_ball_pose_native<decltype(potential), true, KernelOps, D, Real, Int>(
            mgr, c, nb, int(n_poses), allow_split_pairs);
        out = {
            dP.template cast<Vec<Real, 3>>().tensor,
            dW.template cast<Vec<Real, 3>>().tensor};
      });
  return out;
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::lk_ball_rot_fwd(
    WaterScore op,
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  detail::dispatch_water_pair<
      D>(op, rot_coords, [&](auto real, auto accum, auto potential) {
    using Real = decltype(real);
    using Accum = decltype(accum);
    using Int = int32_t;
    using namespace score::lk_ball::potentials;
    int64_t n_poses = a[7].size(0);
    auto disp = detail::resolve_rot_dispatch<D, Real>(
        mgr, rot_coords, a, a[15], a[24], Real(max_dis));
    auto sc = output_block_pair
                  ? TPack<Accum, 2, D>::zeros(
                        {n_lk_ball_score_types, disp.view.size(1)})
                  : TPack<Accum, 2, D>::zeros({n_lk_ball_score_types, n_poses});
    auto c = detail::bind_lk_ball_ctx<D, Real, 2, Real, Accum>(
        rot_coords, water_coords, a);
    c.dispatch_indices = disp.view;
    c.output = sc.view;
    c.output_block_pair_energies = output_block_pair;
    lk_ball_rotamer_native<decltype(potential), false, KernelOps, D, Real, Int>(
        mgr, c);
    out = {sc.template cast<Real>().tensor, disp.tensor};
  });
  return out;
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::lk_ball_rot_bwd(
    WaterScore op,
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    const Tensor& dispatch_indices,
    const Tensor& dTdV) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  detail::dispatch_water_pair<
      D>(op, rot_coords, [&](auto real, auto accum, auto potential) {
    using Real = decltype(real);
    using Accum = decltype(accum);
    using Int = int32_t;
    using namespace score::lk_ball::potentials;
    int64_t n_atoms = rot_coords.size(0);
    auto dP = TPack<Vec<Accum, 3>, 1, D>::zeros({n_atoms});
    auto dW = TPack<Vec<Accum, 3>, 2, D>::zeros({n_atoms, lk_max_n_water});
    auto c = detail::bind_lk_ball_ctx<D, Real, 2, Accum>(
        rot_coords, water_coords, a);
    c.dispatch_indices = TCAST(dispatch_indices);
    TView<Real, 2, D> dv = TCAST(dTdV);
    int64_t ws[] = {4, dv.size(1), 1, 1},
            wst[] = {dv.stride(0), dv.stride(1), 1, 1};
    c.dTdV = TView<Real, 4, D>(dv.data(), ws, wst);
    c.dV_d_pose_coords = dP.view;
    c.dV_d_water_coords = dW.view;
    lk_ball_rotamer_native<decltype(potential), true, KernelOps, D, Real, Int>(
        mgr, c);
    out = {
        dP.template cast<Vec<Real, 3>>().tensor,
        dW.template cast<Vec<Real, 3>>().tensor};
  });
  return out;
}

}  // namespace tmol::torch_bridge
