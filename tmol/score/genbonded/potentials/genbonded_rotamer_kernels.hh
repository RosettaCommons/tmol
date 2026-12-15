#pragma once

#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/genbonded/potentials/genbonded_pair.hh>
#include <tmol/utility/tensor/context_manager.hh>

namespace tmol::score::genbonded::potentials {

template <
    bool Backward,
    template <Device> class Ops,
    Device D,
    typename Real,
    typename Int>
void genbonded_rotamer_score_native(
    ContextManager& mgr,
    TView<Vec<Real, 3>, 1, D> coords,
    TView<Int, 1, D> offsets,
    TView<Int, 1, D> blocks,
    TView<Int, 1, D> poses,
    TView<Int, 1, D> types,
    TView<Vec<Int, 2>, 3, D> connections,
    GenBondedTables<Real, Int, D> tables,
    TView<Int, 1, D> owners,
    TView<Int, 2, D> indices,
    TView<Real, 2, D> energy,
    TView<Vec<Real, 3>, 2, D> gradient,
    TView<Real, 2, D> upstream,
    bool block_pairs,
    bool compute_derivs) {
  int const ports = connections.size(2);
  auto score = [=] TMOL_DEVICE_FUNC(int entry) {
    int const owner = owners[entry];
    int const i = owner / (ports + 1);
    int const conn = owner % (ports + 1);
    detail::Endpoint a{types[i], conn == ports ? -1 : conn, offsets[i]};
    detail::Endpoint b{};
    if (conn != ports) {
      // Respect the selected lockstep partner from sparse dispatch.
      int const j = indices[2][entry];
      b = {types[j], connections[poses[i]][blocks[i]][conn][1], offsets[j]};
    }
    auto& value = Backward ? upstream[0][entry]
                           : energy[0][block_pairs ? entry : indices[0][entry]];
    detail::score_interaction<Backward, Ops>(
        tables,
        coords,
        a,
        b,
        Backward ? value : Real(1),
        Backward || compute_derivs,
        value,
        gradient);
  };
  LAUNCH_BOX_32;
  if (!Backward && block_pairs)
    Ops<D>::template foreach_independent_workgroup<launch_t>(
        mgr, indices.size(1), score);
  else
    Ops<D>::template foreach_workgroup<launch_t>(mgr, indices.size(1), score);
}

}  // namespace tmol::score::genbonded::potentials
