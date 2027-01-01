// Exact-math CUDA Torch bridge: pose forward scoring (compiled WITHOUT
// --use_fast_math).
#include <tmol/backends/torch/torch_exact_score.hh>
#include <tmol/backends/torch/torch_instantiations.hh>

TMOL_EXACT(CUDA, pose_fwd);
