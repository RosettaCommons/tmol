// Nonbonded CUDA Torch bridge: standalone rotamer pair/HBond scoring and
// weighted fused sum (compiled WITH --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/backends/torch/torch_nb_pair.hh>
#include <tmol/backends/torch/torch_instantiations.hh>

TMOL_NB_PAIR_ROT(CUDA);
