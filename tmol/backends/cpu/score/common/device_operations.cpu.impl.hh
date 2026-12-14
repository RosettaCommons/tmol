#pragma once

#ifdef __NVCC__
error_this_should_not_be_compiled();  // nvcc should not include this file
#endif

#include <tmol/kernels/ops.hh>
#include <tmol/score/common/device_operations.hh>
#include <tmol/utility/tensor/native.hh>

namespace tmol::score::common {

namespace detail {
inline void torch_parallel_chunks(
    void*,
    int count,
    int,
    tmol::kernels::detail::ParallelRangeBody body,
    void* body_ctx) {
  tmol::native::parallel_for(
      0, count, 1, [body, body_ctx](int64_t b, int64_t e) {
        body(body_ctx, int(b), int(e));
      });
}
}  // namespace detail

template <>
struct DeviceOperations<tmol::Device::CPU>
    : tmol::kernels::KernelOps<tmol::Device::CPU> {
  using Base = tmol::kernels::KernelOps<tmol::Device::CPU>;

  template <typename launch_t, typename Func>
  static void forall_independent(ContextManager& mgr, int N, Func f) {
    tmol::kernels::detail::HostParallelScope scope(
        detail::torch_parallel_chunks, nullptr);
    Base::template forall_independent<launch_t>(mgr, N, f);
  }

  template <typename launch_t, typename Func>
  static void forall_grouped(
      ContextManager& mgr, int n_groups, int items_per_group, Func f) {
    tmol::kernels::detail::HostParallelScope scope(
        detail::torch_parallel_chunks, nullptr);
    Base::template forall_grouped<launch_t>(mgr, n_groups, items_per_group, f);
  }

  template <typename launch_t, typename Func>
  static void foreach_independent_workgroup(
      ContextManager& mgr, int n_workgroups, Func f) {
    tmol::kernels::detail::HostParallelScope scope(
        detail::torch_parallel_chunks, nullptr);
    Base::template foreach_independent_workgroup<launch_t>(
        mgr, n_workgroups, f);
  }

  template <typename launch_t, typename Func>
  static void foreach_grouped_workgroup(
      ContextManager& mgr, int n_groups, int workgroups_per_group, Func f) {
    tmol::kernels::detail::HostParallelScope scope(
        detail::torch_parallel_chunks, nullptr);
    Base::template foreach_grouped_workgroup<launch_t>(
        mgr, n_groups, workgroups_per_group, f);
  }

  template <typename launch_t, typename Func>
  static void foreach_pose_workgroup(
      ContextManager& mgr, int n_poses, int workgroups_per_pose, Func f) {
    foreach_grouped_workgroup<launch_t>(mgr, n_poses, workgroups_per_pose, f);
  }

  template <typename launch_t, typename Offset, typename Int = int32_t>
  static TPack<Int, 1, tmol::Device::CPU> load_balancing_search(
      ContextManager& mgr,
      int n_work_units_total,
      Offset* exc_scan_offsets,
      int n_generators) {
    auto out = TPack<Int, 1, tmol::Device::CPU>::zeros({n_work_units_total});
    Base::load_balance_into(
        mgr,
        n_work_units_total,
        exc_scan_offsets,
        n_generators,
        out.view.data());
    return out;
  }

  template <
      tmol::portable::scan_type scan_type,
      typename T,
      typename Int,
      typename OP>
  static auto segmented_scan(
      ContextManager& mgr,
      T* src,
      Int* seg_start_inds,
      int n,
      int n_segs,
      OP op,
      T identity) -> TPack<T, 1, tmol::Device::CPU> {
    auto dst = TPack<T, 1, tmol::Device::CPU>::empty({n});
    Base::template segmented_scan_into<scan_type>(
        mgr, src, seg_start_inds, dst.view.data(), n, n_segs, op, identity);
    return dst;
  }
};

}  // namespace tmol::score::common
