#pragma once

#include <type_traits>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/score/common/sphere_overlap_dispatch.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/common/atom_pair_ctx.hh>
#include <tmol/kernels/nonbonded_tables.hh>
#include <tmol/score/ljlk/potentials/ljlk_elec_pose_kernels.hh>

namespace tmol::kernels {

// A pair score uses either the block charge rows or the atom-type table.
// Keep per-layout precision, scratch space and launch choices here so the
// frontends only supply the views and own the buffers.
template <class Potential, bool Charged>
struct AtomPairKernel {
  static constexpr bool fused = false;
  static constexpr bool charged = Charged;
  static constexpr int table_count = 7;
  static constexpr int channels = Potential::channels;
  static constexpr int accum_channels = charged ? 0 : channels;
  using Mode = score::common::PairEvaluationMode;

  template <
      Mode M,
      template <Device> class Ops,
      Device D,
      class Launch,
      class Ctx>
  struct Evaluate {
    Ctx ctx;
    double* cpu_totals = nullptr;

    TMOL_DEVICE_FUNC void operator()(
        int cta, int shard = 0, int partitions = 1) const {
      SHARED_MEMORY
      score::common::AtomPairSharedMem<typename Ctx::Scalar, Launch> shared;
      score::common::evaluate_atom_pair_block<M, Ops, D, Potential>(
          ctx, shared, cta, cpu_totals, {}, shard, partitions);
    }
  };

  template <template <Device> class Ops, Device D, class Ctx>
  static void pose(
      ContextManager& mgr,
      Ctx c,
      TView<int32_t, 1, D> neighbors,
      int poses,
      bool gradients,
      double* cpu_totals) {
    LAUNCH_BOX_32;
    LAUNCH_BOX_32_OCC_AS(high, 32);
    using Launch = std::conditional_t<charged, high, launch_t>;
    int max_atoms;
    if constexpr (charged)
      max_atoms = c.params.charges.size(1);
    else
      max_atoms = c.params.atom_types.size(1);
    auto launch = [&](auto const& evaluate) {
      score::common::sphere_overlap::launch_pose_pairs<Ops, D, Launch, high>(
          mgr, neighbors, poses, max_atoms, evaluate);
    };
    if (gradients && !c.output_block_pair_energies)
      launch(
          Evaluate<Mode::EnergyAndDerivatives, Ops, D, Launch, Ctx>{
              c, cpu_totals});
    else
      launch(Evaluate<Mode::Energy, Ops, D, Launch, Ctx>{c, cpu_totals});

    if constexpr (!charged && D == Device::CPU) {
      if (!c.output_block_pair_energies)
        for (int p = 0; p < poses; ++p)
          for (int t = 0; t < channels; ++t)
            c.output[t][p][0][0] = cpu_totals[channels * p + t];
    }
  }

  template <template <Device> class Ops, Device D, class Ctx>
  static void rotamers(ContextManager& mgr, Ctx c) {
    LAUNCH_BOX_32;
    Evaluate<Mode::Energy, Ops, D, launch_t, Ctx> evaluate{c};
    Ops<D>::template foreach_independent_workgroup<launch_t>(
        mgr, c.dispatch_indices.size(1), evaluate);
  }

  template <template <Device> class Ops, Device D, class Ctx>
  static void backward(
      ContextManager& mgr,
      Ctx c,
      int poses,
      TView<int32_t, 1, D> neighbors = {}) {
    LAUNCH_BOX_32;
    Evaluate<Mode::Backward, Ops, D, launch_t, Ctx> evaluate{c};
    if constexpr (Ctx::is_rotamer)
      Ops<D>::template foreach_workgroup<launch_t>(
          mgr, c.dispatch_indices.size(1), evaluate);
    else if (neighbors.size(0) > 0)
      score::common::sphere_overlap::
          launch_precomputed_block_neighbors<Ops, D, launch_t, int32_t>(
              mgr, neighbors, poses, c.max_n_blocks, evaluate);
    else
      Ops<D>::template foreach_pose_workgroup<launch_t>(
          mgr, poses, c.max_n_upper_triangle_inds, evaluate);
  }
};

// The combined traversal shares the pose and sparse input layouts with
// standalone pair scores, but always reduces pose energies in double.
template <bool Weighted>
struct FusedPairKernel {
  static constexpr bool fused = true;
  static constexpr int channels = Weighted ? 1 : 4;
  static constexpr int accum_channels = channels;
  static constexpr int table_count = Weighted ? 12 : 11;

  template <template <Device> class Ops, Device D, class Real, class GradReal>
  static void pose(
      ContextManager& mgr,
      const FusedPairContext<D, Real>& c,
      TView<int32_t, 1, D> neighbors,
      int rots,
      bool gradients,
      TView<tmol::portable::Vec<GradReal, 3>, 2, D> deriv,
      double* totals,
      bool allow_split = false,
      score::common::sphere_overlap::CpuNeighborShard shard = {}) {
    auto launch = [&](auto grad) {
      score::ljlk::potentials::ljlk_elec_native_forward<
          decltype(grad)::value,
          Weighted,
          false,
          Ops,
          D>(mgr, c, neighbors, {}, rots, deriv, totals, allow_split, shard);
    };
    if (gradients)
      launch(std::true_type{});
    else
      launch(std::false_type{});
  }
};

}  // namespace tmol::kernels
