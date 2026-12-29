// Nonbonded CUDA Torch bridge: fused LJLK+Elec pose scoring (compiled WITH
// --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/backends/torch/torch_nb_ljlk_elec.hh>
#include <tmol/backends/torch/torch_instantiations.hh>

TMOL_NONBONDED(CUDA, ljlk_elec_pose_fwd);
