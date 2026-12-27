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

template <class Score, template <Device> class Ops, Device D, typename Ctx>
void launch_hbond_pose(
    ContextManager& mgr,
    Ctx& ctx,
    TView<int32_t, 1, D> neighbors,
    bool /*allow_split_pairs*/,
    common::sphere_overlap::CpuNeighborShard shard = {}) {
  using Mode = PairEvaluationMode;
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
      LAUNCH_BOX_64_OCC_AS(
          e_launch_t, (sizeof(typename Ctx::Scalar) == 4 ? 8 : 6));
      LAUNCH_BOX_64_OCC_AS(
          d_launch_t, (sizeof(typename Ctx::Scalar) == 4 ? 6 : 4));
      if (ctx.accumulate_derivs) {
        Ops<D>::template forall<d_launch_t>(
            mgr,
            n_threads,
            HBondPoseScalarEvaluator<Score, Mode::EnergyAndDerivatives, Ctx>{
                ctx, neighbors, n_candidates, int64_t(n_threads)});
      } else {
        Ops<D>::template forall<e_launch_t>(
            mgr,
            n_threads,
            HBondPoseScalarEvaluator<Score, Mode::Energy, Ctx>{
                ctx, neighbors, n_candidates, int64_t(n_threads)});
      }
      return;
    }
    LAUNCH_BOX_128_OCC_AS(
        e_warp_t, (sizeof(typename Ctx::Scalar) == 4 ? 5 : 4));
    LAUNCH_BOX_128_OCC_AS(
        d_warp_t, (sizeof(typename Ctx::Scalar) == 4 ? 4 : 2));
    if (ctx.accumulate_derivs) {
      common::sphere_overlap::
          launch_precomputed_block_neighbors<Ops, D, d_warp_t, int32_t>(
              mgr,
              neighbors,
              n_poses,
              ctx.max_n_blocks,
              HBondEvaluator<
                  Score,
                  Mode::EnergyAndDerivatives,
                  Ops,
                  D,
                  d_warp_t,
                  Ctx>{ctx},
              shard);
    } else {
      common::sphere_overlap::
          launch_precomputed_block_neighbors<Ops, D, e_warp_t, int32_t>(
              mgr,
              neighbors,
              n_poses,
              ctx.max_n_blocks,
              HBondEvaluator<Score, Mode::Energy, Ops, D, e_warp_t, Ctx>{ctx},
              shard);
    }
  } else
#endif
  {
    LAUNCH_BOX_128_OCC((sizeof(typename Ctx::Scalar) == 4 ? 5 : 3));
    auto launch = [&](auto eval) {
      common::sphere_overlap::
          launch_precomputed_block_neighbors<Ops, D, launch_t, int32_t>(
              mgr, neighbors, n_poses, ctx.max_n_blocks, eval, shard);
    };
    if (ctx.accumulate_derivs)
      launch(
          HBondEvaluator<
              Score,
              Mode::EnergyAndDerivatives,
              Ops,
              D,
              launch_t,
              Ctx>{ctx});
    else
      launch(HBondEvaluator<Score, Mode::Energy, Ops, D, launch_t, Ctx>{ctx});
  }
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
  using Mode = PairEvaluationMode;
  int const n = ctx.dispatch_indices.size(1);
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    if (n >= 4096) {
      LAUNCH_BOX_64_OCC_AS(
          e_launch_t, (sizeof(typename Ctx::Scalar) == 4 ? 8 : 6));
      LAUNCH_BOX_64_OCC_AS(
          d_launch_t, (sizeof(typename Ctx::Scalar) == 4 ? 6 : 4));
      if constexpr (Backward) {
        Ops<D>::template forall<d_launch_t>(
            mgr,
            n,
            HBondRotamerScalarEvaluator<Score, Mode::Backward, Ctx>{ctx});
      } else if (ctx.accumulate_derivs) {
        Ops<D>::template forall<d_launch_t>(
            mgr,
            n,
            HBondRotamerScalarEvaluator<Score, Mode::EnergyAndDerivatives, Ctx>{
                ctx});
      } else {
        Ops<D>::template forall<e_launch_t>(
            mgr, n, HBondRotamerScalarEvaluator<Score, Mode::Energy, Ctx>{ctx});
      }
      return;
    }
    LAUNCH_BOX_128_OCC_AS(
        e_warp_t, (sizeof(typename Ctx::Scalar) == 4 ? 5 : 4));
    LAUNCH_BOX_128_OCC_AS(
        d_warp_t, (sizeof(typename Ctx::Scalar) == 4 ? 4 : 2));
    if constexpr (Backward)
      Ops<D>::template foreach_warp_workgroup<d_warp_t>(
          mgr,
          n,
          HBondEvaluator<Score, Mode::Backward, Ops, D, d_warp_t, Ctx>{ctx});
    else if (ctx.accumulate_derivs)
      Ops<D>::template foreach_warp_workgroup<d_warp_t>(
          mgr,
          n,
          HBondEvaluator<
              Score,
              Mode::EnergyAndDerivatives,
              Ops,
              D,
              d_warp_t,
              Ctx>{ctx});
    else
      Ops<D>::template foreach_independent_warp_workgroup<e_warp_t>(
          mgr,
          n,
          HBondEvaluator<Score, Mode::Energy, Ops, D, e_warp_t, Ctx>{ctx});
  } else
#endif
  {
    LAUNCH_BOX_128_OCC((sizeof(typename Ctx::Scalar) == 4 ? 5 : 3));
    if constexpr (Backward)
      Ops<D>::template foreach_warp_workgroup<launch_t>(
          mgr,
          n,
          HBondEvaluator<Score, Mode::Backward, Ops, D, launch_t, Ctx>{ctx});
    else if (ctx.accumulate_derivs)
      Ops<D>::template foreach_warp_workgroup<launch_t>(
          mgr,
          n,
          HBondEvaluator<
              Score,
              Mode::EnergyAndDerivatives,
              Ops,
              D,
              launch_t,
              Ctx>{ctx});
    else
      Ops<D>::template foreach_independent_warp_workgroup<launch_t>(
          mgr,
          n,
          HBondEvaluator<Score, Mode::Energy, Ops, D, launch_t, Ctx>{ctx});
  }
}

}  // namespace tmol::score::hbond::potentials
