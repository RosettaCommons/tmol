#pragma once

#include <tmol/score/common/sphere_overlap_dispatch.hh>
#include <tmol/score/hbond/potentials/hbond_ctx_tensor.hh>
#include <tmol/score/hbond/potentials/hbond_kernels.hh>

namespace tmol::score::hbond::potentials {

inline constexpr double hbond_neighbor_reach() { return 5.5; }

template <
    class Score,
    PairEvaluationMode Mode,
    template <Device> class Ops,
    Device D,
    typename Launch,
    typename Ctx>
struct HBondEvaluator {
  Ctx ctx;
#ifdef __CUDACC__
  __forceinline__
#endif
      TMOL_DEVICE_FUNC void operator()(int cta) const {
    using WG = common::WarpGroupConfig<D, Launch>;
    LAUNCH_BOX_32;
    struct Reduction {
      enum { nt = launch_t::sm_ptx::nt };
    };
    Reduction reduction;
    hbond_evaluate_pair<Score, Mode, Ops, D>(ctx, reduction, cta, WG::lane());
  }
};

template <class Score, PairEvaluationMode Mode, typename Ctx>
struct HBondPoseScalarEvaluator {
  Ctx ctx;
  TView<int32_t, 1, Device::CUDA> neighbors;
  int64_t n_candidates;
  int64_t n_threads;
  TMOL_DEVICE_FUNC void operator()(int tid) const {
#ifdef __CUDACC__
    int64_t const n_neighbors = static_cast<int64_t>(neighbors[0]);
    int64_t const limit =
        n_neighbors < n_candidates ? n_neighbors : n_candidates;
    for (int64_t index = static_cast<int64_t>(tid); index < limit;
         index += n_threads) {
      hbond_evaluate_pair_scalar<Score, Mode>(ctx, neighbors[index + 1]);
    }
#else
    (void)tid;
#endif
  }
};

namespace detail {

template <PairEvaluationMode M, typename L>
struct ModeLaunch {
  static constexpr PairEvaluationMode mode = M;
  using launch = L;
};

template <bool Backward, typename ELaunch, typename DLaunch, typename Fn>
void dispatch_hbond_mode(bool accumulate_derivs, Fn&& fn) {
  using Mode = PairEvaluationMode;
  if constexpr (Backward)
    fn(ModeLaunch<Mode::Backward, DLaunch>{});
  else if (accumulate_derivs)
    fn(ModeLaunch<Mode::EnergyAndDerivatives, DLaunch>{});
  else
    fn(ModeLaunch<Mode::Energy, ELaunch>{});
}

template <bool Backward, bool F32, typename Fn>
void dispatch_hbond_scalar(bool accumulate_derivs, Fn&& fn) {
  LAUNCH_BOX_64_OCC_AS(e_t, (F32 ? 8 : 6));
  LAUNCH_BOX_64_OCC_AS(d_t, (F32 ? 6 : 4));
  dispatch_hbond_mode<Backward, e_t, d_t>(accumulate_derivs, fn);
}

template <bool Backward, Device D, bool F32, typename Fn>
void dispatch_hbond_warp(bool accumulate_derivs, Fn&& fn) {
  LAUNCH_BOX_128_OCC_AS(
      e_t, (D == Device::CUDA ? (F32 ? 5 : 4) : (F32 ? 5 : 3)));
  LAUNCH_BOX_128_OCC_AS(
      d_t, (D == Device::CUDA ? (F32 ? 4 : 2) : (F32 ? 5 : 3)));
  dispatch_hbond_mode<Backward, e_t, d_t>(accumulate_derivs, fn);
}

}  // namespace detail

template <class Score, template <Device> class Ops, Device D, typename Ctx>
void launch_hbond_pose(
    ContextManager& mgr,
    Ctx& ctx,
    TView<int32_t, 1, D> neighbors,
    bool /*allow_split_pairs*/,
    common::sphere_overlap::CpuNeighborShard shard = {}) {
  constexpr bool f32 = sizeof(typename Ctx::Scalar) == 4;
  int const n_poses = ctx.rot_offset_for_block.size(0);
  ctx.max_n_upper_triangle_inds = common::checked_triangular_size(
      ctx.max_n_blocks, true, "hydrogen-bond block-pair dispatch");
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    if (int64_t(n_poses) * int64_t(ctx.max_n_blocks) >= 2048) {
      int64_t const n_candidates = int64_t(neighbors.size(0)) - 1;
      if (n_candidates <= 0) return;
      constexpr int64_t max_threads = 1 << 17;
      int const n_threads = static_cast<int>(
          n_candidates < max_threads ? n_candidates : max_threads);
      detail::dispatch_hbond_scalar<false, f32>(
          static_cast<bool>(ctx.accumulate_derivs), [&](auto tag) {
            using Tag = decltype(tag);
            Ops<D>::template forall<typename Tag::launch>(
                mgr,
                n_threads,
                HBondPoseScalarEvaluator<Score, Tag::mode, Ctx>{
                    ctx, neighbors, n_candidates, int64_t(n_threads)});
          });
      return;
    }
  }
#endif
  detail::dispatch_hbond_warp<false, D, f32>(
      static_cast<bool>(ctx.accumulate_derivs), [&](auto tag) {
        using Tag = decltype(tag);
        using L = typename Tag::launch;
        common::sphere_overlap::
            launch_precomputed_block_neighbors<Ops, D, L, int32_t>(
                mgr,
                neighbors,
                n_poses,
                ctx.max_n_blocks,
                HBondEvaluator<Score, Tag::mode, Ops, D, L, Ctx>{ctx},
                shard);
      });
}

template <class Score, PairEvaluationMode Mode, typename Ctx>
struct HBondRotamerScalarEvaluator {
  Ctx ctx;
  TMOL_DEVICE_FUNC void operator()(int cta) const {
#ifdef __CUDACC__
    hbond_evaluate_pair_scalar<Score, Mode>(ctx, cta);
#else
    (void)cta;
#endif
  }
};

// Block-pair autograd may request a separate backward. Keep its scheduling
// independent of whether the forward pass accumulates derivatives.
template <
    class Score,
    bool Backward,
    template <Device> class Ops,
    Device D,
    typename Context,
    typename Ctx>
void launch_hbond_rotamer(Context& mgr, Ctx ctx) {
  constexpr bool f32 = sizeof(typename Ctx::Scalar) == 4;
  int const n = ctx.dispatch_indices.size(1);
  bool accum = false;
  if constexpr (!Backward) accum = static_cast<bool>(ctx.accumulate_derivs);
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    if (n >= 4096) {
      detail::dispatch_hbond_scalar<Backward, f32>(accum, [&](auto tag) {
        using Tag = decltype(tag);
        Ops<D>::template forall<typename Tag::launch>(
            mgr, n, HBondRotamerScalarEvaluator<Score, Tag::mode, Ctx>{ctx});
      });
      return;
    }
  }
#endif
  detail::dispatch_hbond_warp<Backward, D, f32>(accum, [&](auto tag) {
    using Tag = decltype(tag);
    using L = typename Tag::launch;
    if constexpr (Tag::mode == PairEvaluationMode::Energy) {
      Ops<D>::template foreach_independent_warp_workgroup<L>(
          mgr, n, HBondEvaluator<Score, Tag::mode, Ops, D, L, Ctx>{ctx});
    } else {
      Ops<D>::template foreach_warp_workgroup<L>(
          mgr, n, HBondEvaluator<Score, Tag::mode, Ops, D, L, Ctx>{ctx});
    }
  });
}

}  // namespace tmol::score::hbond::potentials
