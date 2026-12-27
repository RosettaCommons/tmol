#pragma once

#ifndef __NVCC__
error_this_should_not_be_compiled();  // gcc should not include this file
#endif

#include <tmol/kernels/ops.hh>
#include <tmol/score/common/device_operations.hh>
#include <tmol/utility/tensor/TensorPack.h>
#include <tmol/utility/tensor/native_cuda.hh>

namespace tmol::score::common {

template <>
struct DeviceOperations<tmol::Device::CUDA>
    : tmol::kernels::KernelOps<tmol::Device::CUDA> {
  using Base = tmol::kernels::KernelOps<tmol::Device::CUDA>;

  static tmol::kernels::detail::StreamScope torch_stream() {
    return tmol::kernels::detail::StreamScope(
        tmol::native::current_cuda_stream());
  }

  template <typename launch_t, typename Func>
  static void forall(ContextManager& mgr, int N, Func f) {
    auto s = torch_stream();
    Base::template forall<launch_t>(mgr, N, f);
  }

  template <typename launch_t, typename Func>
  static void forall_independent(ContextManager& mgr, int N, Func f) {
    auto s = torch_stream();
    Base::template forall_independent<launch_t>(mgr, N, f);
  }

  template <typename launch_t, typename Func>
  static void forall_grouped(
      ContextManager& mgr, int n_groups, int items_per_group, Func f) {
    auto s = torch_stream();
    Base::template forall_grouped<launch_t>(mgr, n_groups, items_per_group, f);
  }

  template <typename Int, typename Func>
  static void foreach_combination_triple(
      ContextManager& mgr, Int dim1, Int dim2, Int dim3, Func f) {
    auto s = torch_stream();
    Base::foreach_combination_triple(mgr, dim1, dim2, dim3, f);
  }

  template <typename launch_t, typename Func>
  static void foreach_workgroup(ContextManager& mgr, int n_workgroups, Func f) {
    auto s = torch_stream();
    Base::template foreach_workgroup<launch_t>(mgr, n_workgroups, f);
  }

  template <typename launch_t, typename Func>
  static void foreach_warp_workgroup(
      ContextManager& mgr, int n_workgroups, Func f) {
    auto s = torch_stream();
    Base::template foreach_warp_workgroup<launch_t>(mgr, n_workgroups, f);
  }

  template <typename launch_t, typename Func>
  static void foreach_pose_warp_workgroup(
      ContextManager& mgr, int n_poses, int workgroups_per_pose, Func f) {
    auto s = torch_stream();
    Base::template foreach_pose_warp_workgroup<launch_t>(
        mgr, n_poses, workgroups_per_pose, f);
  }

  template <typename launch_t, typename Func>
  static void foreach_independent_workgroup(
      ContextManager& mgr, int n_workgroups, Func f) {
    auto s = torch_stream();
    Base::template foreach_independent_workgroup<launch_t>(
        mgr, n_workgroups, f);
  }

  template <typename launch_t, typename Func>
  static void foreach_independent_warp_workgroup(
      ContextManager& mgr, int n_workgroups, Func f) {
    auto s = torch_stream();
    Base::template foreach_independent_warp_workgroup<launch_t>(
        mgr, n_workgroups, f);
  }

  template <typename launch_t, typename Func>
  static void foreach_grouped_workgroup(
      ContextManager& mgr, int n_groups, int workgroups_per_group, Func f) {
    auto s = torch_stream();
    Base::template foreach_grouped_workgroup<launch_t>(
        mgr, n_groups, workgroups_per_group, f);
  }

  template <typename launch_t, typename Func>
  static void foreach_pose_workgroup(
      ContextManager& mgr, int n_poses, int workgroups_per_pose, Func f) {
    auto s = torch_stream();
    Base::template foreach_pose_workgroup<launch_t>(
        mgr, n_poses, workgroups_per_pose, f);
  }

  template <tmol::portable::scan_type scan_type, typename T, typename OP>
  static void scan(ContextManager& mgr, T* src, T* dst, int n, OP op) {
    auto s = torch_stream();
    Base::template scan<scan_type>(mgr, src, dst, n, op);
  }

  template <tmol::portable::scan_type scan_type, typename T, typename OP>
  static T scan_and_return_total(
      ContextManager& mgr, T* src, T* dst, int n, OP op) {
    auto s = torch_stream();
    return Base::template scan_and_return_total<scan_type>(
        mgr, src, dst, n, op);
  }

  template <typename launch_t, typename Offset, typename Int = int32_t>
  static TPack<Int, 1, tmol::Device::CUDA> load_balancing_search(
      ContextManager& mgr,
      int n_work_units_total,
      Offset* exc_scan_offsets,
      int n_generators) {
    auto s = torch_stream();
    auto out = TPack<Int, 1, tmol::Device::CUDA>::zeros({n_work_units_total});
    Base::load_balance_into(
        mgr,
        n_work_units_total,
        exc_scan_offsets,
        n_generators,
        out.view.data());
    return out;
  }

  template <typename T, typename OP>
  static T reduce(ContextManager& mgr, T* src, int n, OP op) {
    auto s = torch_stream();
    return Base::reduce(mgr, src, n, op);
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
      T identity) -> TPack<T, 1, tmol::Device::CUDA> {
    auto s = torch_stream();
    OwnedSegmentedScanWorkspace<T, Device::CUDA, TPack> ws(n, n_segs);
    auto out = TPack<T, 1, Device::CUDA>::empty({n});
    Base::template segmented_scan_into<scan_type>(
        mgr,
        src,
        seg_start_inds,
        out.view.data(),
        n,
        n_segs,
        op,
        identity,
        ws.views());
    return out;
  }

  template <portable::scan_type Scan, typename T, typename Int, typename Op>
  static void segmented_scan_into(
      ContextManager& mgr,
      T* src,
      Int* starts,
      T* dst,
      int n,
      int segments,
      Op op,
      T identity,
      SegmentedScanWorkspace<T, Device::CUDA> workspace) {
    auto s = torch_stream();
    Base::template segmented_scan_into<Scan>(
        mgr, src, starts, dst, n, segments, op, identity, workspace);
  }

  template <typename T, typename Int, typename Comp>
  static void segmented_sort(
      ContextManager& mgr,
      T* keys,
      int n,
      Int* seg_start_inds,
      int n_segs,
      Comp comp) {
    auto s = torch_stream();
    Base::segmented_sort(mgr, keys, n, seg_start_inds, n_segs, comp);
  }

  static void synchronize_device() {
    auto s = torch_stream();
    Base::synchronize_device();
  }
};

}  // namespace tmol::score::common
