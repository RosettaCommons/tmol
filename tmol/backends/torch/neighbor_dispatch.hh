#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <tmol/backends/torch/torch_common.hh>
#include <tmol/score/common/device_operations_fwd.hh>
#include <tmol/score/common/sphere_overlap.impl.hh>

namespace tmol::torch_bridge {

namespace detail {

// Only the host-side Metal launcher needs DeviceOperations. Keep CPU and
// CUDA on KernelOps so they use the caller's thread pool and stream.
template <Device D>
using NeighborOps = std::conditional_t<
    D == Device::MPS,
    score::common::DeviceOperations<D>,
    KernelOps<D>>;

template <Device D, typename Real>
TPack<int32_t, 1, D> resolve_pose_nb(
    ContextManager& mgr,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& n_atoms_t,
    Real reach) {
  TPack<int32_t, 1, D> nb(a.back());
  if (nb.view.size(0) == 0) {
    nb = score::common::sphere_overlap::
        build_block_neighbor_indices<NeighborOps, D, Real, int32_t>::f(
            mgr,
            TCAST(rot_coords),
            TCAST(a[0]),
            TCAST(a[3]),
            TCAST(a[4]),
            TCAST(a[5]),
            TCAST(a[6]),
            TCAST(n_atoms_t),
            TPack<int32_t, 2, D>::empty({0, 0}).view,
            reach);
  }
  return nb;
}

template <Device D, typename Real>
std::pair<TPack<Real, 2, D>, TPack<Real, 3, D>> compute_rot_and_block_spheres(
    ContextManager& mgr,
    const Tensor& rot_coords,
    const Tensor& coord_offset,
    const Tensor& first_bt,
    const Tensor& rot_bt,
    const Tensor& n_rots_blk,
    const Tensor& rot_off_blk,
    const Tensor& n_atoms_t) {
  int64_t n_rots = coord_offset.size(0);
  int64_t n_poses = first_bt.size(0), max_blocks = first_bt.size(1);
  auto rs = D == Device::CPU ? TPack<Real, 2, D>::zeros({n_rots, 4})
                             : TPack<Real, 2, D>::empty({n_rots, 4});
  auto bs = D == Device::CPU
                ? TPack<Real, 3, D>::zeros({n_poses, max_blocks, 4})
                : TPack<Real, 3, D>::empty({n_poses, max_blocks, 4});
  score::common::sphere_overlap::
      compute_rot_spheres<NeighborOps, D, Real, int32_t>::f(
          mgr,
          TCAST(rot_coords),
          TCAST(coord_offset),
          TCAST(rot_bt),
          TCAST(n_atoms_t),
          rs.view);
  score::common::sphere_overlap::
      compute_block_spheres_from_rot_spheres<NeighborOps, D, Real, int32_t>::f(
          mgr, rs.view, TCAST(n_rots_blk), TCAST(rot_off_blk), bs.view);
  return {std::move(rs), std::move(bs)};
}

template <Device D, typename Real>
TPack<int32_t, 2, D> resolve_rot_dispatch(
    ContextManager& mgr,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& n_atoms_t,
    const Tensor& shared_disp,
    Real reach) {
  // [3, 0] is a cached empty result. [0, 0] requests a new search.
  if (shared_disp.defined()) {
    TORCH_CHECK(
        shared_disp.dim() == 2
            && (shared_disp.size(0) == 3
                || (shared_disp.size(0) == 0 && shared_disp.size(1) == 0)),
        "shared rotamer dispatch indices must have shape [3, nnz] or [0, 0]");
    TORCH_CHECK(
        shared_disp.scalar_type() == tmol::native::kInt32,
        "shared rotamer dispatch indices must have dtype int32");
    TORCH_CHECK(
        shared_disp.device() == rot_coords.device(),
        "shared rotamer dispatch indices must be on the coordinate device");
    if (shared_disp.size(0) == 3) return TPack<int32_t, 2, D>(shared_disp);
  }
  auto [rot_sph, blk_sph] = compute_rot_and_block_spheres<D, Real>(
      mgr, rot_coords, a[0], a[3], a[6], a[9], a[10], n_atoms_t);
  return score::common::sphere_overlap::
      rot_neighbor_indices_from_block_neighbors<NeighborOps, D, Real, int32_t>::
          f(mgr,
            TCAST(a[3]),
            blk_sph.view,
            TCAST(a[9]),
            TCAST(a[10]),
            rot_sph.view,
            TCAST(a[11]),
            reach);
}

}  // namespace detail

template <Device D>
struct NeighborDispatch {
 private:
  template <typename Fn>
  static auto with_real(const Tensor& anchor, const char* name, Fn fn) {
    if constexpr (D == Device::MPS) {
      detail::check_mps_f32(anchor, name);
      return fn(float{});
    } else {
      return dispatch_float_ret<D>(anchor, fn);
    }
  }

 public:
  // Define these out of class so extern template keeps CUDA kernel
  // instantiation in the nvcc translation unit, including under GCC.
  static Tensor build_compact_block_neighbors(
      const Tensor& rot_coords, const std::vector<Tensor>& a, double reach);
  static std::vector<Tensor> rotamer_spheres(
      const Tensor& rot_coords, const std::vector<Tensor>& a);
  static Tensor rotamer_dispatch_page(
      const Tensor& block_spheres,
      const std::vector<Tensor>& a,
      double reach,
      int64_t cand_begin,
      int64_t cand_end);
  static Tensor ljlk_elec_rotamer_dispatch(
      const Tensor& rot_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      int64_t cand_begin,
      int64_t cand_count);
};

template <Device D>
Tensor NeighborDispatch<D>::build_compact_block_neighbors(
    const Tensor& rot_coords, const std::vector<Tensor>& a, double reach) {
  auto& mgr = shared_ctx_mgr();
  return with_real(rot_coords, __func__, [&](auto r) {
    return score::common::sphere_overlap::build_block_neighbor_indices<
               detail::NeighborOps,
               D,
               decltype(r),
               int32_t>::
        f(mgr,
          TCAST(rot_coords),
          TCAST(a[0]),
          TCAST(a[1]),
          TCAST(a[2]),
          TCAST(a[3]),
          TCAST(a[4]),
          TCAST(a[5]),
          TCAST(a[6]),
          decltype(r)(reach))
            .tensor;
  });
}

template <Device D>
std::vector<Tensor> NeighborDispatch<D>::rotamer_spheres(
    const Tensor& rot_coords, const std::vector<Tensor>& a) {
  auto& mgr = shared_ctx_mgr();
  return with_real(rot_coords, __func__, [&](auto r) -> std::vector<Tensor> {
    auto [rs, bs] = detail::compute_rot_and_block_spheres<D, decltype(r)>(
        mgr, rot_coords, a[0], a[1], a[2], a[3], a[4], a[5]);
    return {rs.tensor, bs.tensor};
  });
}

template <Device D>
Tensor NeighborDispatch<D>::rotamer_dispatch_page(
    const Tensor& block_spheres,
    const std::vector<Tensor>& a,
    double reach,
    int64_t cand_begin,
    int64_t cand_end) {
  auto& mgr = shared_ctx_mgr();
  return with_real(block_spheres, __func__, [&](auto r) {
    return score::common::sphere_overlap::
        rot_neighbor_indices_from_block_neighbors<
               detail::NeighborOps,
               D,
               decltype(r),
               int32_t>::
            f(mgr,
              TCAST(a[0]),
              TCAST(block_spheres),
              TCAST(a[1]),
              TCAST(a[2]),
              TCAST(a[3]),
              TCAST(a[4]),
              decltype(r)(reach),
              cand_begin,
              cand_end - cand_begin)
                .tensor;
  });
}

template <Device D>
Tensor NeighborDispatch<D>::ljlk_elec_rotamer_dispatch(
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    int64_t cand_begin,
    int64_t cand_count) {
  auto& mgr = shared_ctx_mgr();
  return with_real(rot_coords, __func__, [&](auto r) {
    using Real = decltype(r);
    auto [rs, bs] = detail::compute_rot_and_block_spheres<D, Real>(
        mgr, rot_coords, a[0], a[1], a[2], a[3], a[4], a[6]);
    return score::common::sphere_overlap::
        rot_neighbor_indices_from_block_neighbors<
               detail::NeighborOps,
               D,
               Real,
               int32_t>::
            f(mgr,
              TCAST(a[1]),
              bs.view,
              TCAST(a[3]),
              TCAST(a[4]),
              rs.view,
              TCAST(a[5]),
              Real(max_dis),
              cand_begin,
              cand_count)
                .tensor;
  });
}

}  // namespace tmol::torch_bridge
