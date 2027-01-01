// CPU exact-math score dispatch instantiations for the PyTorch bridge.
#include <tmol/backends/torch/torch_exact_score.hh>
#include <tmol/backends/torch/torch_instantiations.hh>

TMOL_EXACT(CPU, pose_fwd);
TMOL_EXACT(CPU, pose_bwd);
TMOL_EXACT(CPU, rot_fwd);
TMOL_EXACT(CPU, rot_bwd);
TMOL_EXACT(CPU, na_score);
TMOL_EXACT(CPU, na_bwd);
TMOL_EXACT(CPU, na_topo);
TMOL_EXACT(CPU, torsion_angle);
TMOL_EXACT(CPU, expand_constraint);
