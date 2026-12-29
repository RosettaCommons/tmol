#pragma once

// Each Metal thread is one workgroup lane. Host launchers live separately.

#include <tmol/score/common/device_operations.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/portable/reduce_ops.hh>

#if !TMOL_PORTABLE_METAL
#error "device_operations.mps.impl.hh is for Metal translation units only"
#endif

namespace tmol {
namespace score {
namespace common {

typedef WorkgroupLane<tmol::Device::MPS> MetalLane;

// Select the simdgroup intrinsic by reduction tag.
template <typename T>
inline T tmol_simd_reduce(T val, tmol::portable::plus_t<T>) {
  return metal::simd_sum(val);
}

template <typename T>
inline T tmol_simd_reduce(T val, tmol::portable::maximum_t<T>) {
  return metal::simd_max(val);
}

template <typename T>
inline T tmol_simd_reduce(T val, tmol::portable::minimum_t<T>) {
  return metal::simd_min(val);
}

// Vectors reduce component-wise.
template <typename T, int N, typename OP>
inline tmol::portable::Vec<T, N> tmol_simd_reduce(
    tmol::portable::Vec<T, N> val, OP op) {
  tmol::portable::Vec<T, N> out;
  for (int i = 0; i < N; ++i) {
    out[i] = tmol_simd_reduce(val[i], op);
  }
  return out;
}

// Entry-point scratch holds floats, so reduce vectors one component at a time.
inline int tmol_n_components(thread float const&) { return 1; }

template <typename T, int N>
inline int tmol_n_components(thread tmol::portable::Vec<T, N> const&) {
  return N;
}

inline thread float& tmol_component(thread float& v, int) { return v; }

template <typename T, int N>
inline thread T& tmol_component(thread tmol::portable::Vec<T, N>& v, int i) {
  return v[i];
}

template <>
struct DeviceOperations<tmol::Device::MPS> {
  template <int N_T, typename Func>
  static void for_each_in_workgroup(Func f, MetalLane lane) {
    f(int(lane.lane));
  }

  // Combine one partial sum per 32-lane simdgroup through shared scratch.
  template <int N_T, typename T, typename S, typename OP>
  static T reduce_in_workgroup(
      T val, threadgroup S& shared, OP op, MetalLane lane) {
    uint const simd_lane = lane.lane % 32u;
    uint const simd_id = lane.lane / 32u;
    uint const n_simds = (lane.lanes_per_group + 31u) / 32u;

    T partial = metal::simd_sum(val);
    if (simd_lane == 0u) {
      lane.reduce_scratch[simd_id] = partial;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    T total = T(0);
    for (uint i = 0; i < n_simds; ++i) {
      total = op(total, T(lane.reduce_scratch[i]));
    }
    return total;
  }

  // Metal simdgroup reductions already broadcast to all lanes.
  template <int N_T, typename T, typename OP, typename Lane = MetalLane>
  static T shuffle_reduce_in_workgroup(T val, OP op, MetalLane lane) {
    return shuffle_reduce_and_broadcast_in_workgroup<N_T>(val, op, lane);
  }

  template <int N_T, typename T, typename OP, typename Lane = MetalLane>
  static T shuffle_reduce_and_broadcast_in_workgroup(
      T val, OP op, MetalLane lane) {
    T partial = tmol_simd_reduce(val, op);
    if (N_T <= 32) {
      return partial;
    }
    // For wider groups every lane folds the shared partials for each component.
    uint const simd_lane = lane.lane % 32u;
    uint const simd_id = lane.lane / 32u;
    uint const n_simds = (lane.lanes_per_group + 31u) / 32u;
    T total = partial;
    int const n_comp = tmol_n_components(partial);
    for (int c = 0; c < n_comp; ++c) {
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      if (simd_lane == 0u) {
        lane.reduce_scratch[simd_id] = tmol_component(partial, c);
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      float acc = lane.reduce_scratch[0];
      for (uint i = 1; i < n_simds; ++i) {
        acc = op(acc, lane.reduce_scratch[i]);
      }
      tmol_component(total, c) = acc;
    }
    return total;
  }

  static void synchronize_workgroup(MetalLane) {
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }

  static void synchronize_device_memory(MetalLane) {
    threadgroup_barrier(
        metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup);
  }

  template <int N_T, int WIDTH, typename T>
  static void copy_contiguous_data(
      threadgroup T* dst, device T* src, int n, MetalLane lane) {
    for (int i = int(lane.lane); i < n; i += int(lane.lanes_per_group)) {
      dst[i] = src[i];
    }
  }

  template <int N_T, int WIDTH, typename TD, typename TS>
  static void copy_contiguous_data_and_cast(
      threadgroup TD* dst, device TS* src, int n, MetalLane lane) {
    for (int i = int(lane.lane); i < n; i += int(lane.lanes_per_group)) {
      dst[i] = TD(src[i]);
    }
  }

  // MSL has no atomic reference type. See accumulate.hh for the storage cast.
  static void bitwise_or(device int32_t& target, int32_t value) {
    metal::atomic_fetch_or_explicit(
        reinterpret_cast<device metal::atomic_int*>(&target),
        value,
        metal::memory_order_relaxed);
  }
};

}  // namespace common
}  // namespace score
}  // namespace tmol
