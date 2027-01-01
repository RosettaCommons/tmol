// Exact-math CUDA Torch bridge: packing, L-BFGS, Armijo, IO, and leaf atoms
// (compiled WITHOUT --use_fast_math).
#include <tmol/backends/torch/torch_exact_pack_opt.hh>
#include <tmol/backends/torch/torch_instantiations.hh>

TMOL_EXACT_PACK(CUDA);
