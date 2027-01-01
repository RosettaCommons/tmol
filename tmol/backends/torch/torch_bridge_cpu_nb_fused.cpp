// CPU fused LJLK+Elec and LK-Ball nonbonded dispatch instantiations for the
// PyTorch bridge.
#include <tmol/backends/torch/torch_nb_ljlk_elec.hh>
#include <tmol/backends/torch/torch_nb_lk_ball.hh>
#include <tmol/backends/torch/torch_instantiations.hh>

TMOL_NONBONDED(CPU, ljlk_elec_pose_fwd);
TMOL_NONBONDED(CPU, ljlk_elec_weighted_rot);
TMOL_NB_LK_BALL_POSE(CPU);
TMOL_NB_LK_BALL_ROT(CPU);
