// Nonbonded CUDA Torch bridge: standalone pose pair/HBond forward scoring
// (compiled WITH --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/backends/torch/torch_nb_pair.hh>
#include <tmol/backends/torch/torch_instantiations.hh>

TMOL_NONBONDED(CUDA, nb_pose_fwd);
