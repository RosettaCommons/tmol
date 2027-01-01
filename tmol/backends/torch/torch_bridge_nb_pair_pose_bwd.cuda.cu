// Nonbonded CUDA Torch bridge: standalone pose pair/HBond backward scoring and
// neighbor dispatch (compiled WITH --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/backends/torch/neighbor_dispatch.hh>
#include <tmol/backends/torch/torch_nb_pair.hh>
#include <tmol/backends/torch/torch_instantiations.hh>

namespace tmol::torch_bridge {

namespace detail {
TMOL_RESOLVE(CUDA, float);
TMOL_RESOLVE(CUDA, double);
}  // namespace detail

template struct NeighborDispatch<Device::CUDA>;

TMOL_NONBONDED(CUDA, nb_pose_bwd);

}  // namespace tmol::torch_bridge
