// Framework-free kernel execution contexts, FP64 accumulators, and neighbor
// prep.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <type_traits>

#include <tmol/kernels/ops.hh>
#include <tmol/kernels/tensor_ref.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/sphere_overlap_dispatch.hh>
#include <tmol/score/common/sphere_overlap_preparation.hh>

namespace tmol::kernels {

using score::common::TViewBinder;

struct KernelBase {
  static constexpr bool has_workspace = false;
  static constexpr bool real_dispatch = true;
  // bit0 = energy, bit1 = gradient, bit2 = workspace
  static constexpr uint8_t zero_mask(Device, DType) { return 7; }
};

struct KernelCtx {
  TensorSpan a;
  TensorRef energy;
  const TensorRef* gradient = nullptr;
  const TensorRef* workspace = nullptr;
  void* prep_ctx = nullptr;
  void (*prep_fn)(void*, size_t) = nullptr;
  void prepare(size_t ws_bytes = 0) const {
    if (prep_fn) prep_fn(prep_ctx, ws_bytes);
  }
};

struct StageBase {
  static int fill(int64_t, size_t, bool /*cuda_f32*/) { return 0; }
};

struct StageCtx {
  TensorSpan a;
  TensorSpan out;
  int64_t op = 0;
  int64_t extent = 0;
  int64_t width = 0;
  void* clear_ctx = nullptr;
  void (*clear_fn)(void*) = nullptr;
  void clear() const {
    if (clear_fn) clear_fn(clear_ctx);
  }
};

// CUDA extended device lambdas require an addressable enclosing function.
template <template <Device> class Ops, Device D, typename Real>
void downcast_buffer(
    ContextManager& context,
    const double* source,
    Real* destination,
    size_t count) {
  if (!count) return;
  LAUNCH_BOX_128;
  Ops<D>::template forall_independent<launch_t>(
      context, count, [=] TMOL_DEVICE_FUNC(int64_t i) {
        destination[i] = Real(source[i]);
      });
}

template <template <Device> class Ops, Device D, typename Real>
void downcast_energy_and_gradient(
    ContextManager& context,
    const double* wide,
    Real* energy,
    Real* gradient,
    size_t nenergy,
    size_t total) {
  if (!total) return;
  LAUNCH_BOX_128;
  Ops<D>::template forall_independent<launch_t>(
      context, total, [=] TMOL_DEVICE_FUNC(int64_t i) {
        (size_t(i) < nenergy ? energy[i] : gradient[i - nenergy]) =
            Real(wide[i]);
      });
}

template <template <Device> class Ops, Device D, typename T>
void zero_values(ContextManager& context, T* data, size_t count) {
  if (!count) return;
  if constexpr (D == Device::CPU) {
    std::memset(data, 0, count * sizeof(T));
  } else {
    LAUNCH_BOX_128;
    for (size_t off = 0; off < count; off += size_t(INT32_MAX)) {
      int const n = int(std::min(count - off, size_t(INT32_MAX)));
      Ops<D>::template forall_independent<launch_t>(
          context, n, [=] TMOL_DEVICE_FUNC(int i) {
            data[off + size_t(i)] = T(0);
          });
    }
  }
}

template <bool Enabled, template <Device> class Ops, Device D, typename Real>
struct OptionalAccumulator {
  static constexpr bool active =
      Enabled && D == Device::CUDA && std::is_same_v<Real, float>;
  using Value = std::conditional_t<active, double, Real>;
  const TensorRef* out = nullptr;
  double* wide = nullptr;
  size_t count = 0;

  void* bind(ContextManager& ctx, const TensorRef* buf, double* scratch) {
    if (!buf) return nullptr;
    if constexpr (active) {
      count = buf->size_bytes() / sizeof(Real);
      check(count <= INT32_MAX, "native accumulator dispatch exceeds int32");
      zero_values<Ops, D>(ctx, scratch, count);
      out = buf;
      wide = scratch;
      return scratch;
    }
    return buf->data;
  }

  void finish(ContextManager& ctx) const {
    if constexpr (active)
      if (wide)
        downcast_buffer<Ops, D, Real>(
            ctx, wide, static_cast<Real*>(out->data), count);
  }
};

template <
    bool PreciseGrad,
    template <Device> class Ops,
    Device D,
    typename Real>
struct PrecisePairAccumulator {
  static constexpr bool precise_energy =
      D == Device::CUDA && std::is_same_v<Real, float>;
  static constexpr bool precise_grad = PreciseGrad && precise_energy;
  using EnergyValue = std::conditional_t<precise_energy, double, Real>;
  using GradValue = std::conditional_t<precise_grad, double, Real>;

  TensorRef energy_out;
  const TensorRef* grad_out;
  void *energy_ptr, *grad_ptr;
  size_t n_energy, n_grad;

  PrecisePairAccumulator(
      ContextManager& ctx,
      TensorRef energy,
      const TensorRef* grad,
      double* scratch_e,
      double* scratch_g)
      : energy_out(energy),
        grad_out(grad),
        energy_ptr(
            precise_energy ? static_cast<void*>(scratch_e) : energy.data),
        grad_ptr(
            !grad          ? nullptr
            : precise_grad ? static_cast<void*>(scratch_g)
                           : grad->data),
        n_energy(energy.size_bytes() / sizeof(Real)),
        n_grad(precise_grad && grad ? grad->size_bytes() / sizeof(Real) : 0) {
    check(
        n_energy <= INT32_MAX && n_grad <= INT32_MAX - n_energy,
        "native energy/gradient dispatch exceeds int32");
    if constexpr (precise_energy)
      zero_values<Ops, D>(ctx, scratch_e, n_energy + n_grad);
  }

  template <size_t Rank>
  auto energy_view(const int64_t (&dims)[Rank]) const {
    return contiguous_view<EnergyValue, Rank, D>(energy_ptr, dims);
  }

  void finish(ContextManager& ctx) const {
    if constexpr (precise_energy) {
      auto* wide = static_cast<const double*>(energy_ptr);
      auto* e_dst = static_cast<Real*>(energy_out.data);
      if (n_grad)
        downcast_energy_and_gradient<Ops, D, Real>(
            ctx,
            wide,
            e_dst,
            static_cast<Real*>(grad_out->data),
            n_energy,
            n_energy + n_grad);
      else
        downcast_buffer<Ops, D, Real>(ctx, wide, e_dst, n_energy);
    }
  }
};

template <typename BaseKernel, int Channels>
struct PreciseWholePoseKernel : KernelBase {
  static constexpr bool has_workspace = true;
  static constexpr uint8_t zero_mask(Device, DType real) {
    return real == DType::F32 ? 4 : 7;
  }

  static size_t values(size_t poses, size_t atoms, bool derivative) {
    using score::common::checked_dispatch_product;
    auto energy = checked_dispatch_product(
        poses, Channels, "precise whole-pose energy values");
    int grads = 0;
    if (derivative) {
      auto n = checked_dispatch_product(atoms, 3, "precise whole-pose atoms");
      grads =
          checked_dispatch_product(energy, n, "precise whole-pose gradients");
    }
    if (energy > INT32_MAX - grads)
      throw std::length_error("precise whole-pose accumulator exceeds int32");
    return energy + grads;
  }

  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k) {
    BaseKernel::template run_pose<Ops, D, Real, std::is_same_v<Real, float>>(k);
  }
};

namespace detail {
template <Device D>
TView<int32_t, 2, D> optional_movable_blocks(
    Views<D> in, size_t idx, int64_t poses, int64_t blocks) {
  if (in.size() != idx + 1) return {};
  auto m = in.template v<int32_t, 2>(idx, {-1, -1});
  check(
      (m.size(0) == 0 && m.size(1) == 0)
          || (m.size(0) == poses && m.size(1) == blocks),
      "invalid movable_blocks shape");
  return m;
}
}  // namespace detail

template <Device D, typename Real>
struct WholePoseViews {
  int64_t poses, atoms, blocks, ports;
  TView<Vec<Real, 3>, 1, D> xyz;
  TView<int32_t, 1, D> coord_offset;
  TView<int32_t, 2, D> block_offset, block_type, movable;
  TView<Vec<int32_t, 2>, 3, D> conns;
};

template <Device D, typename Real>
WholePoseViews<D, Real> bind_whole_pose(
    const KernelCtx& k,
    size_t expected,
    int channels,
    bool req_grad = false,
    bool allow_movable = true) {
  using I = int32_t;
  using score::common::checked_dispatch_product;
  check(
      k.a.size() == expected || (allow_movable && k.a.size() == expected + 1),
      "whole-pose operand count mismatch");
  Views<D> in{k.a};
  auto coords = in.template v<Vec<Real, 3>, 2>(0, {-1, -1});
  int64_t poses = coords.size(0), atoms = coords.size(1);
  auto block_type = in.template v<I, 2>(3, {poses, -1});
  int64_t blocks = block_type.size(1);
  auto rots = checked_dispatch_product(poses, blocks, "whole-pose blocks");
  auto conns = in.template v<Vec<I, 2>, 3>(4, {poses, blocks, -1});
  auto movable = allow_movable ? detail::optional_movable_blocks(
                                     in, expected, poses, blocks)
                               : TView<I, 2, D>{};
  int64_t dims[4] = {channels, poses, atoms, 3};
  size_t skip = size_t(channels == 1);
  auto dtype = ElemSpec<Real>::dtype;
  check_ref(k.energy, dtype, dims + skip, 2 - skip);
  check(!req_grad || k.gradient, "kernel requires a derivative output");
  if (k.gradient) check_ref(*k.gradient, dtype, dims + skip, 4 - skip);
  auto total_atoms = checked_dispatch_product(poses, atoms, "whole-pose atoms");
  return {
      poses,
      atoms,
      blocks,
      conns.size(2),
      contiguous_view<Vec<Real, 3>, 1, D>(k.a[0].data, {total_atoms}),
      in(1, {rots}),
      in(2, {poses, blocks}),
      block_type,
      movable,
      conns};
}

inline size_t pose_neighbor_capacity(
    int64_t poses,
    int64_t blocks,
    char const* operation = "native block neighbors") {
  using namespace score::common;
  int const pairs = checked_triangular_size(blocks, true, operation);
  int const candidates = checked_dispatch_product(poses, pairs, operation);
  // Include the count slot before narrowing the buffer length to int32.
  return checked_dispatch_size(int64_t(candidates) + 1, operation);
}

inline void validate_pose_neighbors(
    const TensorRef& buffer, int64_t poses, int64_t blocks) {
  require_shape(
      buffer, DType::I32, {int64_t(pose_neighbor_capacity(poses, blocks))});
}

// Fixed-capacity neighbor layout: [0] holds count K, [1..K] hold valid
// candidate IDs, and [K+1..cap) are filled with the -1 sentinel.
template <template <Device> class Ops, Device D, typename Real>
void compute_pose_block_neighbors(
    ContextManager& ctx,
    TView<Vec<Real, 3>, 1, D> xyz,
    TView<int32_t, 1, D> rot_coord_offset,
    TView<int32_t, 1, D> block_ind_for_rot,
    TView<int32_t, 1, D> pose_ind_for_rot,
    TView<int32_t, 1, D> block_type_ind_for_rot,
    TView<int32_t, 1, D> block_type_n_atoms,
    TView<int32_t, 2, D> first_rot_block_type,
    TView<Real, 3, D> spheres,
    TView<int32_t, 1, D> neighbors,
    Real reach,
    TView<int32_t, 2, D> movable_blocks = {}) {
  using namespace score::common::sphere_overlap;
  check_writable_neighbor_view(neighbors);
  if (block_ind_for_rot.size(0) == 0) {
    zero_values<Ops, D>(ctx, neighbors.data(), 1);
    if constexpr (D == Device::CPU)
      fill_neighbor_tail<Ops, int32_t>(neighbors, 0, &ctx);
    else
      fill_device_neighbor_tail<Ops, D, int32_t>(ctx, neighbors);
    return;
  }
  launch_block_spheres<Ops, D, Real, int32_t, D != Device::CPU>(
      ctx,
      {xyz,
       rot_coord_offset,
       block_ind_for_rot,
       pose_ind_for_rot,
       block_type_ind_for_rot,
       block_type_n_atoms,
       spheres},
      neighbors.data());
  detect_compact_block_neighbors<Ops, D, Real, int32_t>::f(
      ctx, first_rot_block_type, spheres, neighbors, movable_blocks, reach);
}

template <template <Device> class Ops, Device D, typename Real>
TView<int32_t, 1, D> resolve_pose_neighbors(
    ContextManager& ctx,
    const TensorRef* shared_neighbors,
    TView<Vec<Real, 3>, 1, D> xyz,
    TView<int32_t, 1, D> rot_coord_offset,
    TView<int32_t, 1, D> block_ind_for_rot,
    TView<int32_t, 1, D> pose_ind_for_rot,
    TView<int32_t, 1, D> block_type_ind_for_rot,
    TView<int32_t, 1, D> block_type_n_atoms,
    TView<int32_t, 2, D> first_rot_block_type,
    Real* spheres_ptr,
    int32_t* neighbors_ptr,
    size_t neighbor_capacity,
    Real reach,
    bool skip_single_block = false) {
  if (shared_neighbors) return ref_view<int32_t, 1, D>(*shared_neighbors);
  int64_t poses = first_rot_block_type.size(0),
          blocks = first_rot_block_type.size(1);
  if (skip_single_block && blocks <= 1)
    return contiguous_view<int32_t, 1, D>(nullptr, {0});
  auto neighbors = contiguous_view<int32_t, 1, D>(
      neighbors_ptr, {int64_t(neighbor_capacity)});
  compute_pose_block_neighbors<Ops, D, Real>(
      ctx,
      xyz,
      rot_coord_offset,
      block_ind_for_rot,
      pose_ind_for_rot,
      block_type_ind_for_rot,
      block_type_n_atoms,
      first_rot_block_type,
      contiguous_view<Real, 3, D>(spheres_ptr, {poses, blocks, 4}),
      neighbors,
      reach);
  return neighbors;
}

struct PoseBlockNeighborsStage : StageBase {
  static int fill(int64_t, size_t idx, bool) { return idx == 1 ? 0 : -1; }
  template <template <Device> class Ops, Device D, typename Real>
  static void run_typed(const StageCtx& s, double reach) {
    using I = int32_t;
    using score::common::checked_dispatch_product;
    Views<D> in{s.a}, out{s.out};
    auto coords = in.template v<Vec<Real, 3>, 2>(0, {-1, -1});
    int64_t poses = coords.size(0), atoms = coords.size(1);
    auto btype = in.template v<I, 2>(4, {poses, -1});
    int64_t blocks = btype.size(1);
    const char* op = "pose block neighbors";
    auto rots = checked_dispatch_product(poses, blocks, op);
    auto natoms = checked_dispatch_product(poses, atoms, op);
    auto offset = in.template v<I, 1>(1, {rots});
    auto bind = in.template v<I, 1>(2, {rots});
    auto pind = in.template v<I, 1>(3, {rots});
    auto type_n = in.template v<I, 1>(5, {-1});
    auto movable = detail::optional_movable_blocks(in, 6, poses, blocks);
    auto neighbors = out.template v<I, 1>(
        0, {int64_t(pose_neighbor_capacity(poses, blocks))});
    auto spheres = out.template v<Real, 3>(1, {poses, blocks, 4});
    s.clear();
    ContextManager ctx;
    compute_pose_block_neighbors<Ops, D, Real>(
        ctx,
        contiguous_view<Vec<Real, 3>, 1, D>(s.a[0].data, {natoms}),
        offset,
        bind,
        pind,
        contiguous_view<I, 1, D>(s.a[4].data, {rots}),
        type_n,
        btype,
        spheres,
        neighbors,
        Real(reach),
        movable);
  }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double reach) {
    check(
        s.op == 0 && (s.a.size() == 6 || s.a.size() == 7) && s.out.size() == 2
            && std::isfinite(reach) && reach > 0,
        "invalid pose block neighbor operands");
    dispatch_real(require_real(s.a[0]), [&](auto real) {
      run_typed<Ops, D, decltype(real)>(s, reach);
    });
  }
};

}  // namespace tmol::kernels
