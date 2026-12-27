#pragma once

#include <tmol/score/common/connection.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>

#include "params_types.hh"
#include "potentials.hh"

namespace tmol::score::disulfide::potentials {

using tmol::portable::Vec;

// Forward adds to zeroed pose or block-pair energies. Backward reads
// block-pair weights from the same view and adds only to the gradients.
template <
    bool Backward,
    template <Device> class Ops,
    Device D,
    typename Real,
    typename Int,
    typename EnergyReal = Real,
    typename GradReal = Real>
void disulfide_pose(
    ContextManager& mgr,
    TView<Vec<Real, 3>, 1, D> coords,
    TView<Int, 1, D> offsets,
    TView<Int, 2, D> first_rot,
    TView<Int, 2, D> block_types,
    TView<Vec<Int, 2>, 3, D> connections,
    TView<bool, 2, D> disulfide_conns,
    TView<Int, 3, D> downstream,
    TView<DisulfideGlobalParams<Real>, 1, D> params,
    bool block_pair,
    TView<EnergyReal, 4, D> energy,
    TView<Vec<GradReal, 3>, 2, D> gradient,
    bool compute_derivs = true,
    TView<Int, 2, D> movable_blocks = {},
    TView<Real, 1, D> weights = {}) {
  int const blocks = first_rot.size(1);
  LAUNCH_BOX_128;
  auto evaluate = [=] TMOL_DEVICE_FUNC(int index) {
    bool const has_weight = weights.size(0) > 0;
    Real const plan_w = has_weight ? weights[0] : Real(1);
    if (has_weight && plan_w == Real(0)) return;
    int const pose = index / blocks, first = index % blocks;
    int const rot1 = first_rot[pose][first], type1 = block_types[pose][first];
    if (rot1 < 0 || type1 < 0) return;
    bool const has_movable = movable_blocks.size(0) > 0;
    bool const first_movable = !has_movable || movable_blocks[pose][first] != 0;

    for (int c1 = 0; c1 < disulfide_conns.size(1); ++c1) {
      if (!disulfide_conns[type1][c1]) continue;
      auto const partner = connections[pose][first][c1];
      int const second = partner[0], c2 = partner[1];
      if (second < first) continue;  // Missing or already counted.
      if (c2 < 0) continue;
      if (!first_movable && movable_blocks[pose][second] == 0) continue;
      int const rot2 = first_rot[pose][second],
                type2 = block_types[pose][second];
      if (rot2 < 0 || type2 < 0) continue;
      if (!disulfide_conns[type2][c2]) continue;
      auto const out =
          has_weight
              ? common::ConnectionOutput<
                    EnergyReal>{EnergyReal(plan_w), &energy[0][pose][0][0]}
              : common::connection_output<Backward>(
                    energy, block_pair, pose, first, second);
      if (out.weight == 0) continue;
      accumulate_disulfide<Real, D, Int, EnergyReal, GradReal>(
          coords,
          {type1, c1, offsets[rot1]},
          {type2, c2, offsets[rot2]},
          downstream,
          params,
          gradient,
          Real(out.weight),
          out.energy,
          Backward || compute_derivs);
    }
  };
  Ops<D>::template forall_grouped<launch_t>(
      mgr, first_rot.size(0), blocks, evaluate);
}

}  // namespace tmol::score::disulfide::potentials
