// Fast-math CUDA XLA FFI translation unit for nonbonded kernels only.
#define TMOL_FAST_MATH_TU 1
#define TMOL_JAX_ONLY_NONBONDED
#include "xla_bridge.hh"
#ifndef TMOL_SHARED_PLAN
#include <tmol/kernels/plan_nonbonded_cuda.hh>
#endif
