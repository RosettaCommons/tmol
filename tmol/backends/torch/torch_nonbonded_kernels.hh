// Shared CPU/CUDA nonbonded Torch kernel dispatch (compiled WITH
// --use_fast_math on CUDA).
#pragma once

#include <tmol/backends/torch/torch_nb_hbond_pose.hh>
#include <tmol/backends/torch/torch_nb_ljlk_elec.hh>
#include <tmol/backends/torch/torch_nb_lk_ball.hh>
#include <tmol/backends/torch/torch_nb_pair.hh>
