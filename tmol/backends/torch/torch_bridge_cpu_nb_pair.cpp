// CPU standalone nonbonded pair, HBond, weighted sum, and neighbor dispatch
// instantiations for the PyTorch bridge.
#include <tmol/backends/torch/neighbor_dispatch.hh>
#include <tmol/backends/torch/torch_nb_hbond_pose.hh>
#include <tmol/backends/torch/torch_nb_pair.hh>
#include <tmol/backends/torch/torch_instantiations.hh>

namespace tmol::torch_bridge {

namespace detail {
TMOL_RESOLVE(CPU, float);
TMOL_RESOLVE(CPU, double);
}  // namespace detail

double hbond_neighbor_reach_op() {
  return score::hbond::potentials::hbond_neighbor_reach();
}

template struct NeighborDispatch<Device::CPU>;

TMOL_NONBONDED(CPU, nb_pose_fwd);
TMOL_NONBONDED(CPU, nb_pose_bwd);
TMOL_NB_PAIR_ROT(CPU);

}  // namespace tmol::torch_bridge
