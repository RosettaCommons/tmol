// Exact-math CUDA Torch bridge: NA torsion, torsion angle, and constraint
// expansion (compiled WITHOUT --use_fast_math).
#include <tmol/backends/torch/torch_exact_score.hh>
#include <tmol/backends/torch/torch_instantiations.hh>

TMOL_EXACT(CUDA, na_score);
TMOL_EXACT(CUDA, na_bwd);
TMOL_EXACT(CUDA, na_topo);
TMOL_EXACT(CUDA, torsion_angle);
TMOL_EXACT(CUDA, expand_constraint);
