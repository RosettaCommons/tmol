#pragma once

#include <tmol/kernels/atom_pair_kernel.hh>
#include <tmol/score/ljlk/potentials/ljlk_elec_pose_kernels.hh>

namespace tmol::kernels {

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
