#pragma once
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/common/sphere_overlap_dispatch.hh>
#include <tmol/score/elec/potentials/elec_kernels.hh>

// Independent electrostatics needs only electrostatic parameters. Bindings
// own zeroed outputs/derivatives and current-coordinate neighbor preparation.
namespace tmol {
namespace score {
namespace elec {
namespace potentials {
template <
    typename Real,
    typename Int,
    tmol::Device D,
    int OutRank = 4,
    typename GradReal = Real>
using ElecCtx = ElecCtxT<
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
struct ElecPoseEvaluator {
  Ctx ctx;
  TMOL_DEVICE_FUNC void operator()(
      int cta, int shard = 0, int partitions = 1) const {
    using Real = typename Ctx::Scalar;
    SHARED_MEMORY ElecSharedMem<Real, elec_tile_size, elec_max_n_conn, Launch>
        shared;
    elec_evaluate_pair<Mode, Ops, D>(ctx, shared, cta, {}, shard, partitions);
  }
};

template <
    template <tmol::Device> class Ops,
    tmol::Device D,
    typename Real,
    typename Int>
void elec_pose_forward_native(
    ContextManager& mgr,
    ElecCtx<Real, Int, D> ctx,
    TView<Int, 1, D> neighbors,
    int n_poses,
    bool compute_derivs) {
  LAUNCH_BOX_32_OCC(32);
  bool const gradients = compute_derivs && !ctx.output_block_pair_energies;
  auto launch = [&](auto const& evaluate) {
    common::sphere_overlap::launch_pose_pairs<Ops, D, launch_t, launch_t>(
        mgr,
        neighbors,
        n_poses,
        ctx.block_type_partial_charge.size(1),
        evaluate);
  };
  using Mode = PairEvaluationMode;
  if (gradients)
    launch(
        ElecPoseEvaluator<
            Mode::EnergyAndDerivatives,
            Ops,
            D,
            launch_t,
            decltype(ctx)>{ctx});
  else
    launch(
        ElecPoseEvaluator<Mode::Energy, Ops, D, launch_t, decltype(ctx)>{ctx});
}

template <
    template <tmol::Device> class Ops,
    tmol::Device D,
    typename Real,
    typename Int>
void elec_pose_backward_native(
    ContextManager& mgr,
    ElecCtx<Real, Int, D> ctx,
    TView<Int, 1, D> neighbors,
    int n_poses) {
  LAUNCH_BOX_32;
  ElecPoseEvaluator<
      PairEvaluationMode::Backward,
      Ops,
      D,
      launch_t,
      decltype(ctx)>
      deriv{ctx};
  if (neighbors.size(0) > 0) {
    common::sphere_overlap::
        launch_precomputed_block_neighbors<Ops, D, launch_t, Int>(
            mgr, neighbors, n_poses, ctx.max_n_blocks, deriv);
  } else {
    Ops<D>::template foreach_pose_workgroup<launch_t>(
        mgr, n_poses, ctx.max_n_upper_triangle_inds, deriv);
  }
}

// Caller supplies sparse candidates, chemical charge overrides and zeroed
// output/coordinate derivatives. No allocation or framework runtime is used.
template <
    template <tmol::Device> class Ops,
    tmol::Device D,
    typename Real,
    typename Int>
void elec_rotamer_forward_native(
    ContextManager& mgr, ElecCtx<Real, Int, D, 2> ctx) {
  LAUNCH_BOX_32;
  ElecPoseEvaluator<PairEvaluationMode::Energy, Ops, D, launch_t, decltype(ctx)>
      energy{ctx};
  Ops<D>::template foreach_independent_workgroup<launch_t>(
      mgr, ctx.dispatch_indices.size(1), energy);
}
template <
    template <tmol::Device> class Ops,
    tmol::Device D,
    typename Real,
    typename Int,
    typename GradReal = Real>
void elec_rotamer_backward_native(
    ContextManager& mgr, ElecCtx<Real, Int, D, 2, GradReal> ctx) {
  LAUNCH_BOX_32;
  ElecPoseEvaluator<
      PairEvaluationMode::Backward,
      Ops,
      D,
      launch_t,
      decltype(ctx)>
      deriv{ctx};
  Ops<D>::template foreach_workgroup<launch_t>(
      mgr, ctx.dispatch_indices.size(1), deriv);
}

}  // namespace potentials
}  // namespace elec
}  // namespace score
}  // namespace tmol
