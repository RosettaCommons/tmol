// CPU exact-math kinematics, conformer, packing, and optimizer dispatch
// instantiations for the PyTorch bridge.
#include <tmol/backends/torch/torch_exact_kin.hh>
#include <tmol/backends/torch/torch_exact_pack_opt.hh>
#include <tmol/backends/torch/torch_instantiations.hh>

TMOL_EXACT_PACK(CPU);
TMOL_EXACT_KIN(CPU);
