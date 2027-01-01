// Exact-math CUDA Torch bridge: kinematics, conformer, Dunbrack sampling,
// HBond bases, and LK-Ball water generation (compiled WITHOUT --use_fast_math).
#include <tmol/backends/torch/torch_exact_kin.hh>
#include <tmol/backends/torch/torch_instantiations.hh>

TMOL_EXACT_KIN(CUDA);
