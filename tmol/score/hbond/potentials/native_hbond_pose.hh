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
#if defined(__CUDA_ARCH__) && __CUDACC_VER_MAJOR__ >= 13 \
    && !defined(__CUDACC_DEBUG__) && !defined(__CUDACC_RDC__)
    // CUDA 13 can use spare CTA shared memory before spilling to local memory.
    asm volatile(".pragma \"enable_smem_spilling\";");
#endif
    using WG = common::WarpGroupConfig<D, Launch>;
    LAUNCH_BOX_32;
    struct Reduction {
      enum { nt = launch_t::sm_ptx::nt };
    };
    Reduction reduction;
    hbond_evaluate_pair<Score, Mode, Ops, D>(ctx, reduction, cta, WG::lane());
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
  LAUNCH_BOX_128_OCC((sizeof(typename Ctx::Scalar) == 4 ? 5 : 3));
  int const n_poses = ctx.rot_offset_for_block.size(0);
  ctx.max_n_upper_triangle_inds = common::checked_triangular_size(
      ctx.max_n_blocks, true, "hydrogen-bond block-pair dispatch");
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
  // Each warp scores one sparse rotamer pair.
  LAUNCH_BOX_128_OCC((sizeof(typename Ctx::Scalar) == 4 ? 5 : 3));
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
