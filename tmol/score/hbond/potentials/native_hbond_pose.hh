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
    typename Ctx,
    TilePairMode Pairs = TilePairMode::InterAndIntra>
struct HBondEvaluator {
  Ctx ctx;
  TMOL_DEVICE_FUNC void operator()(int cta) const {
    LAUNCH_BOX_32;
    SHARED_MEMORY
    common::AtomPairSharedMem<typename Ctx::Scalar, launch_t> shared;
    hbond_evaluate_pair<Score, Mode, Ops, D, Pairs>(ctx, shared, cta);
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
  LAUNCH_BOX_32;
  int const n_poses = ctx.rot_offset_for_block.size(0);
  ctx.max_n_upper_triangle_inds = common::checked_triangular_size(
      ctx.max_n_blocks, true, "hydrogen-bond block-pair dispatch");
  auto launch = [&](auto eval) {
    common::sphere_overlap::
        launch_precomputed_block_neighbors<Ops, D, launch_t, int32_t>(
            mgr, neighbors, n_poses, ctx.max_n_blocks, eval, shard);
  };
  if (!ctx.accumulate_derivs) {
    launch(HBondEvaluator<Score, Mode::Energy, Ops, D, Ctx>{ctx});
    return;
  }
  constexpr auto deriv = Mode::EnergyAndDerivatives;
#ifdef __CUDACC__
  if (allow_split_pairs && !ctx.output_block_pair_energies
      && ctx.max_n_blocks > 1 && int64_t(n_poses) * ctx.max_n_blocks >= 4096
      && neighbors.size(0) - 1 >= (1 << 15)) {
    launch(HBondEvaluator<Score, deriv, Ops, D, Ctx, TilePairMode::Inter>{ctx});
    Ops<D>::template foreach_pose_workgroup<launch_t>(
        mgr,
        n_poses,
        ctx.max_n_blocks,
        HBondEvaluator<Score, deriv, Ops, D, Ctx, TilePairMode::Intra>{ctx});
    return;
  }
#endif
  launch(HBondEvaluator<Score, deriv, Ops, D, Ctx>{ctx});
}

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
  LAUNCH_BOX_32;
  using Mode = PairEvaluationMode;
  auto launch = [&](auto evaluate) {
    if (Backward || ctx.accumulate_derivs)
      Ops<D>::template foreach_workgroup<launch_t>(
          mgr, ctx.dispatch_indices.size(1), evaluate);
    else
      Ops<D>::template foreach_independent_workgroup<launch_t>(
          mgr, ctx.dispatch_indices.size(1), evaluate);
  };
  if constexpr (Backward)
    launch(HBondEvaluator<Score, Mode::Backward, Ops, D, Ctx>{ctx});
  else if (ctx.accumulate_derivs)
    launch(HBondEvaluator<Score, Mode::EnergyAndDerivatives, Ops, D, Ctx>{ctx});
  else
    launch(HBondEvaluator<Score, Mode::Energy, Ops, D, Ctx>{ctx});
}

}  // namespace tmol::score::hbond::potentials
