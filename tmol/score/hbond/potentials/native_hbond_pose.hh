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
    typename Ctx,
    TilePairMode Pairs = TilePairMode::InterAndIntra>
struct HBondEvaluator {
  Ctx ctx;
  TMOL_DEVICE_FUNC void operator()(int cta) const {
    using WG = common::WarpGroupConfig<D, Launch>;
    LAUNCH_BOX_32;
    SHARED_MEMORY
    common::AtomPairSharedMem<typename Ctx::Scalar, launch_t> shared[WG::warps];
    hbond_evaluate_pair<Score, Mode, Ops, D, Pairs>(
        ctx, shared[WG::warp_id()], cta, WG::lane());
  }
};

// Split the diagonal only for large CUDA derivative workloads.
template <class Score, template <Device> class Ops, Device D, typename Ctx>
void launch_hbond_pose(
    ContextManager& mgr,
    Ctx& ctx,
    TView<int32_t, 1, D> neighbors,
    bool allow_split_pairs,
    common::sphere_overlap::CpuNeighborShard shard = {}) {
  using Mode = PairEvaluationMode;
  LAUNCH_BOX_128_OCC_AS(fwd_launch_t, 5);
  LAUNCH_BOX_128_OCC_AS(bwd_launch_t, 4);
  int const n_poses = ctx.rot_offset_for_block.size(0);
  ctx.max_n_upper_triangle_inds = common::checked_triangular_size(
      ctx.max_n_blocks, true, "hydrogen-bond block-pair dispatch");
  auto launch = [&](auto launch_tag, auto eval) {
    using Launch = decltype(launch_tag);
    common::sphere_overlap::
        launch_precomputed_block_neighbors<Ops, D, Launch, int32_t>(
            mgr, neighbors, n_poses, ctx.max_n_blocks, eval, shard);
  };
  if (!ctx.accumulate_derivs) {
    launch(
        fwd_launch_t{},
        HBondEvaluator<Score, Mode::Energy, Ops, D, fwd_launch_t, Ctx>{ctx});
    return;
  }
  constexpr auto deriv = Mode::EnergyAndDerivatives;
#ifdef __CUDACC__
  if (allow_split_pairs && !ctx.output_block_pair_energies
      && ctx.max_n_blocks > 1 && int64_t(n_poses) * ctx.max_n_blocks >= 4096
      && neighbors.size(0) - 1 >= (1 << 15)) {
    launch(
        bwd_launch_t{},
        HBondEvaluator<
            Score,
            deriv,
            Ops,
            D,
            bwd_launch_t,
            Ctx,
            TilePairMode::Inter>{ctx});
    Ops<D>::template foreach_pose_warp_workgroup<bwd_launch_t>(
        mgr,
        n_poses,
        ctx.max_n_blocks,
        HBondEvaluator<
            Score,
            deriv,
            Ops,
            D,
            bwd_launch_t,
            Ctx,
            TilePairMode::Intra>{ctx});
    return;
  }
#endif
  launch(
      bwd_launch_t{},
      HBondEvaluator<Score, deriv, Ops, D, bwd_launch_t, Ctx>{ctx});
}

template <class Score, typename Ctx>
struct HBondRotamerEnergyEvaluator {
  Ctx ctx;
  TMOL_DEVICE_FUNC void operator()(int cta) const {
#ifdef __CUDACC__
    hbond_evaluate_rotamer_energy<Score>(ctx, cta);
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
  // One warp per rotamer pair, four warps per CTA. Four CTAs per SM keep
  // float energy scoring spill-free.
  LAUNCH_BOX_128_OCC(4);
  using Mode = PairEvaluationMode;
  int const n = ctx.dispatch_indices.size(1);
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
  else {
#ifdef __CUDACC__
    if constexpr (D == Device::CUDA) {
      LAUNCH_BOX_128_OCC_AS(rot_energy_launch_t, 4);
      Ops<D>::template forall<rot_energy_launch_t>(
          mgr, n, HBondRotamerEnergyEvaluator<Score, Ctx>{ctx});
      return;
    }
#endif
    Ops<D>::template foreach_independent_warp_workgroup<launch_t>(
        mgr,
        n,
        HBondEvaluator<Score, Mode::Energy, Ops, D, launch_t, Ctx>{ctx});
  }
}

}  // namespace tmol::score::hbond::potentials
