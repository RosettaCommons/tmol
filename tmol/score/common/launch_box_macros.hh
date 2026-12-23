#pragma once

#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/utility/portable/qualifiers.hh>

// Launch configuration descriptors shared across CPU, CUDA, and Metal.
template <int NT, int VT, int OCC = 0>
struct launch_t_cpu {
  struct sm_ptx {
    enum { nt = NT, vt = VT, vt0 = VT, occ = OCC };
  };
};

#ifdef __NVCC__
#define LAUNCH_BOX_32 typedef launch_t_cpu<32, 1, 0> launch_t;
#define LAUNCH_BOX_64 typedef launch_t_cpu<64, 1, 0> launch_t;
#define LAUNCH_BOX_128 typedef launch_t_cpu<128, 1, 0> launch_t;
#define LAUNCH_BOX_32_OCC_AS(name, occ) \
  typedef launch_t_cpu<32, 1, (occ)> name;
#define LAUNCH_BOX_64_OCC_AS(name, occ) \
  typedef launch_t_cpu<64, 1, (occ)> name;
#define LAUNCH_BOX_128_OCC_AS(name, occ) \
  typedef launch_t_cpu<128, 1, (occ)> name;
#else
#if TMOL_PORTABLE_METAL
// One lane per Metal thread. 32 matches the simdgroup width on Apple silicon,
// so a workgroup reduction is a single simd_sum with no threadgroup traffic.
#define TMOL_LAUNCH_NT tmol::score::common::TMOL_MPS_THREADGROUP_SIZE
#else
#define TMOL_LAUNCH_NT 1
#endif

#define LAUNCH_BOX_32 typedef launch_t_cpu<TMOL_LAUNCH_NT, 1, 0> launch_t;
#define LAUNCH_BOX_64 typedef launch_t_cpu<TMOL_LAUNCH_NT, 1, 0> launch_t;
#define LAUNCH_BOX_128 typedef launch_t_cpu<TMOL_LAUNCH_NT, 1, 0> launch_t;
#define LAUNCH_BOX_32_OCC_AS(name, occ) \
  typedef launch_t_cpu<TMOL_LAUNCH_NT, 1, 0> name;
#define LAUNCH_BOX_64_OCC_AS(name, occ) \
  typedef launch_t_cpu<TMOL_LAUNCH_NT, 1, 0> name;
#define LAUNCH_BOX_128_OCC_AS(name, occ) \
  typedef launch_t_cpu<TMOL_LAUNCH_NT, 1, 0> name;
#endif

#define LAUNCH_BOX_32_OCC(occ) LAUNCH_BOX_32_OCC_AS(launch_t, occ)
#define LAUNCH_BOX_64_OCC(occ) LAUNCH_BOX_64_OCC_AS(launch_t, occ)
#define LAUNCH_BOX_128_OCC(occ) LAUNCH_BOX_128_OCC_AS(launch_t, occ)
