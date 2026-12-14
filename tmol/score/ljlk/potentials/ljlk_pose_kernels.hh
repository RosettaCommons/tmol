#pragma once
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/common/sphere_overlap_dispatch.hh>
#include <tmol/score/ljlk/potentials/ljlk_kernels.hh>

// Independent LJ/LK scoring shares the complete native physics without
// requiring electrostatic parameters. Bindings supply zeroed
// outputs/derivatives and, on CPU, zeroed double scratch of size [n_poses, 3]
// for reproducible accumulation.
namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {
template <
    typename Real,
    typename Int,
    tmol::Device D,
    int OutRank = 4,
    typename GradReal = Real>
using LJLKCtx = LJLKCtxT<
    tmol::score::common::TViewBinder<D>::template View,
    Real,
    Int,
    OutRank,
    GradReal>;

template <
    PairEvaluationMode Mode,
    template <tmol::Device> class Ops,
    tmol::Device D,
    typename Launch,
    typename Ctx>
struct LJLKPoseEvaluator {
  Ctx ctx;
  double* cpu_pose_accum = nullptr;
  TMOL_DEVICE_FUNC void operator()(
      int cta, int shard = 0, int partitions = 1) const {
    using Real = typename Ctx::Scalar;
    SHARED_MEMORY LJLKSharedMem<Real, ljlk_tile_size, ljlk_max_n_conn, Launch>
        shared;
    ljlk_evaluate_pair<Mode, Ops, D>(
        ctx, shared, cta, cpu_pose_accum, {}, shard, partitions);
  }
};

template <
    template <tmol::Device> class Ops,
    tmol::Device D,
    typename Real,
    typename Int,
    typename GradReal = Real>
void ljlk_pose_forward_native(
    ContextManager& mgr,
    LJLKCtx<Real, Int, D, 4, GradReal> ctx,
    TView<Int, 1, D> neighbors,
    int n_poses,
    double* cpu_pose_accum) {
  LAUNCH_BOX_32;
  LAUNCH_BOX_32_OCC_AS(launch_high, 32);
  bool const gradients =
      ctx.require_gradient && !ctx.output_block_pair_energies;
  auto launch = [&](auto const& evaluate) {
    common::sphere_overlap::launch_pose_pairs<Ops, D, launch_t, launch_high>(
        mgr, neighbors, n_poses, ctx.block_type_atom_types.size(1), evaluate);
  };
  using Mode = PairEvaluationMode;
  if (gradients)
    launch(
        LJLKPoseEvaluator<
            Mode::EnergyAndDerivatives,
            Ops,
            D,
            launch_t,
            decltype(ctx)>{ctx, cpu_pose_accum});
  else
    launch(
        LJLKPoseEvaluator<Mode::Energy, Ops, D, launch_t, decltype(ctx)>{
            ctx, cpu_pose_accum});
  if constexpr (D == tmol::Device::CPU) {
    if (!ctx.output_block_pair_energies)
      for (int p = 0; p < n_poses; ++p)
        for (int term = 0; term < 3; ++term)
          ctx.output[term][p][0][0] = cpu_pose_accum[3 * p + term];
  }
}

// ctx.dV_dcoords is zeroed [1, n_atoms]; ctx.dTdV contains arbitrary
// per-term upper-triangle block-pair weights, or [3, n_pairs] for rotamers.
template <
    bool Rotamer,
    template <tmol::Device> class Ops,
    tmol::Device D,
    typename Real,
    typename Int,
    typename GradReal = Real>
void ljlk_backward_native(
    ContextManager& mgr,
    LJLKCtx<Real, Int, D, Rotamer ? 2 : 4, GradReal> ctx,
    int n_poses,
    TView<Int, 1, D> neighbors = {}) {
  LAUNCH_BOX_32;
  LJLKPoseEvaluator<
      PairEvaluationMode::Backward,
      Ops,
      D,
      launch_t,
      decltype(ctx)>
      evaluate{ctx};
  if constexpr (Rotamer)
    Ops<D>::template foreach_workgroup<launch_t>(
        mgr, ctx.dispatch_indices.size(1), evaluate);
  else if (neighbors.size(0) > 0)
    common::sphere_overlap::
        launch_precomputed_block_neighbors<Ops, D, launch_t, Int>(
            mgr, neighbors, n_poses, ctx.max_n_blocks, evaluate);
  else
    Ops<D>::template foreach_pose_workgroup<launch_t>(
        mgr, n_poses, ctx.max_n_upper_triangle_inds, evaluate);
}

// Caller owns sparse candidates and zeroed [3, n_pairs] output. The same
// chemistry/count-pair kernel is used by Torch and other native bindings.
template <
    template <tmol::Device> class Ops,
    tmol::Device D,
    typename Real,
    typename Int,
    typename GradReal = Real>
void ljlk_rotamer_forward_native(
    ContextManager& mgr, LJLKCtx<Real, Int, D, 2, GradReal> ctx) {
  LAUNCH_BOX_32;
  LJLKPoseEvaluator<PairEvaluationMode::Energy, Ops, D, launch_t, decltype(ctx)>
      energy{ctx};
  Ops<D>::template foreach_independent_workgroup<launch_t>(
      mgr, ctx.dispatch_indices.size(1), energy);
}

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
