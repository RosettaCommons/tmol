// Nonbonded CUDA Torch bridge: LK-Ball pose scoring (compiled WITH
// --use_fast_math).
#define TMOL_FAST_MATH_TU 1
#include <tmol/backends/torch/torch_nb_lk_ball.hh>
#include <tmol/backends/torch/torch_instantiations.hh>

TMOL_NB_LK_BALL_POSE(CUDA);
