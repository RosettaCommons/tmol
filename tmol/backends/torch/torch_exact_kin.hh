// Exact-math Torch kinematics, conformer, Dunbrack sampling, HBond bases,
// and LK-Ball water generation dispatch.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <tmol/backends/torch/hbond_bases.hh>
#include <tmol/backends/torch/torch_exact_common.hh>
#include <tmol/backends/torch/water_gen.hh>
#ifdef __CUDACC__
#include <tmol/backends/cuda/score/common/device_operations.cuda.impl.cuh>
#else
#include <tmol/backends/cpu/score/common/device_operations.cpu.impl.hh>
#endif

#include <tmol/kernels/pack_kin_io_opt.hh>
#include <tmol/kinematics/compiled/native_pose_kinematics.impl.hh>
#include <tmol/pack/rotamer/conformer_dofs.hh>
#include <tmol/pack/rotamer/dunbrack/dispatch.impl.hh>
#include <tmol/score/hbond/potentials/native_hbond_bases.hh>
#include <tmol/score/lk_ball/potentials/constants.hh>
#include <tmol/score/lk_ball/potentials/gen_pose_waters_native.hh>
#include <tmol/score/lk_ball/potentials/params_types.hh>

namespace tmol::torch_bridge {

template <Device D, typename Real>
void conformer_inplace_typed(
    int64_t op,
    const Tensor& target,
    const std::vector<Tensor>& args,
    int64_t i0,
    int64_t i1) {
  auto a = contig_vec(args);
  std::array<TensorRef, 10> refs;
  kernels::KernelCtx ctx{stage_refs(a, refs, target), refs[0]};
  if (op == 0)
    kernels::CopyConformerDofsKernel::run<KernelOps, D, Real, int64_t>(ctx, i0);
  else if (op == 1)
    kernels::AssignConformerChiKernel::run<KernelOps, D, Real, int64_t>(ctx);
  else if (op == 2)
    kernels::CopyConformerRowsKernel::run<KernelOps, D, Real, int64_t>(
        ctx, i0, i1);
  else if (op == 3)
    kernels::CorrectConformerChiKernel::run<KernelOps, D, Real, int64_t>(ctx);
  else
    TORCH_CHECK(false, "invalid conformer_inplace op");
}

template <Device D, typename Real>
std::vector<Tensor> conformer_op_typed(
    int64_t op,
    const std::vector<Tensor>& args_in,
    int64_t i0,
    int64_t i1,
    bool flag) {
  using namespace pack::rotamer;
  using Binder = score::common::TViewBinder<D>;
  auto a = contig_vec(args_in);
  ContextManager mgr;
  if (op == 0) {
    int n = score::common::checked_dispatch_size(i0, "conformer row indices");
    auto out = TPack<int64_t, 2, D>::empty({2, n});
    ConformerRowIndexPlan<Binder::template View, int64_t> c{
        tv<int64_t, 1, D>(a[0]),
        tv<int64_t, 1, D>(a[1]),
        tv<int64_t, 1, D>(a[2]),
        out.view};
    launch_conformer_row_indices<KernelOps, D>(mgr, c, int(i1));
    return {out.tensor};
  } else if (op == 1) {
    int n = score::common::checked_dispatch_product(
        a[3].size(0), a[3].size(1), "conformer chi indices");
    auto out = TPack<int64_t, 2, D>::empty({2, n});
    ChiDofIndexPlan<Binder::template View, int64_t> c{
        tv<int64_t, 1, D>(a[0]),
        tv<int64_t, 1, D>(a[1]),
        tv<int64_t, 1, D>(a[2]),
        tv<int32_t, 2, D>(a[3]),
        tv<int64_t, 2, D>(a[4]),
        out.view,
        i0};
    launch_chi_dof_indices<KernelOps, D>(mgr, c);
    return {out.tensor};
  } else if (op == 2) {
    int n = score::common::checked_dispatch_product(
        a[0].numel(), a[5].size(1), "mainchain rows");
    auto out = TPack<int64_t, 2, D>::empty({2, n});
    MainchainDofIndexPlan<Binder::template View, int64_t> c{
        tv<int64_t, 1, D>(a[0]),
        tv<int64_t, 1, D>(a[1]),
        tv<int64_t, 1, D>(a[2]),
        tv<int64_t, 1, D>(a[3]),
        tv<int64_t, 1, D>(a[4]),
        tv<int64_t, 2, D>(a[5]),
        tv<int64_t, 4, D>(a[6]),
        tv<int64_t, 2, D>(a[7]),
        int(i0)};
    launch_mainchain_row_indices<KernelOps, D>(mgr, c, out.view);
    return {out.tensor};
  } else if (op == 3) {
    int atoms = score::common::checked_dispatch_product(
        a[0].numel(), a[5].size(1), "mainchain atoms");
    int n = score::common::checked_dispatch_product(
        atoms, 9, "mainchain dof indices");
    auto out = TPack<int64_t, 2, D>::empty({2, n});
    MainchainDofCopy<Binder::template View, Real, int64_t> c{
        tv<int64_t, 1, D>(a[0]),
        tv<int64_t, 1, D>(a[1]),
        tv<int64_t, 1, D>(a[2]),
        tv<int64_t, 1, D>(a[3]),
        tv<int64_t, 1, D>(a[4]),
        tv<int64_t, 2, D>(a[5]),
        tv<int64_t, 4, D>(a[6]),
        tv<int64_t, 2, D>(a[7]),
        tv<Real, 2, D>(a[8]),
        tv<Real, 2, D>(a[9]),
        int(i0)};
    launch_mainchain_dof_indices<KernelOps, D, Real>(mgr, c, out.view);
    return {out.tensor};
  } else if (op == 4) {
    int n = score::common::checked_dispatch_product(
        a[3].size(0), a[3].size(1), "chi corr indices");
    auto out = TPack<int64_t, 2, D>::empty({5, n});
    ChiCorrectionIndexPlan<Binder::template View, int64_t> c{
        tv<int64_t, 1, D>(a[0]),
        tv<int64_t, 1, D>(a[1]),
        tv<int64_t, 1, D>(a[2]),
        tv<int32_t, 2, D>(a[3]),
        tv<int64_t, 3, D>(a[4]),
        tv<int64_t, 2, D>(a[5])};
    launch_chi_correction_indices<KernelOps, D>(mgr, c, out.view);
    return {out.tensor};
  } else if (op == 5) {
    auto gc = TPack<Real, 2, D>::zeros({a[1].size(0), 3});
    auto gw = TPack<Real, 2, D>::zeros({flag ? a[2].size(0) : 0, 9});
    ChiCorrectionDerivatives<Binder::template View, Real> c{
        tv<int64_t, 2, D>(a[0]),
        tv<Real, 2, D>(a[1]),
        tv<Real, 2, D>(a[2]),
        tv<Real, 2, D>(a[3]),
        gc.view,
        gw.view};
    if (flag)
      launch_chi_correction_derivatives<KernelOps, D, Real, true>(mgr, c);
    else
      launch_chi_correction_derivatives<KernelOps, D, Real, false>(mgr, c);
    return {gc.tensor, gw.tensor};
  }
  TORCH_CHECK(false, "invalid conformer_op");
}

// Bind the framework-neutral kernel signature in declaration order. It is
// the source of truth for each view's element type, rank and device (including
// explicit CPU topology mirrors on CUDA). Keep any contiguous copies alive
// through the call, without copying the common already-contiguous list.
struct KinInputs {
  const std::vector<Tensor>& tensors;
  int64_t extent;
  uint64_t flags;
  size_t position = 0;
  std::vector<Tensor> copies{};

  template <typename T, size_t N, Device D>
  static std::vector<Tensor> results(TPack<T, N, D>&& p) {
    return {std::move(p.tensor)};
  }
  template <typename... Packs>
  static std::vector<Tensor> results(std::tuple<Packs...>&& p) {
    return unpack_packs(std::move(p));
  }

  int64_t next(int64_t*) const { return extent; }
  bool next(bool*) {
    bool bit = flags & 1;
    flags >>= 1;
    return bit;
  }
  const Tensor& next_tensor(Device expected) {
    const auto& t = tensors[position++];
    TORCH_CHECK(
        t.device().type() == expected
            && (expected == Device::CPU
                || t.device() == tensors.front().device()),
        "kinematics/sampling input ",
        position - 1,
        " on wrong device");
    return t.is_contiguous() ? t : copies.emplace_back(t.contiguous());
  }
  template <typename T, size_t Rank, Device D>
  auto next(TView<T, Rank, D>*) {
    return tv<T, Rank, D>(next_tensor(D));
  }
  template <typename Result, typename... Args>
  std::vector<Tensor> call(Result (*op)(ContextManager&, Args...)) {
    constexpr size_t count = (size_t(!std::is_arithmetic_v<Args>) + ...);
    TORCH_CHECK(
        tensors.size() == count,
        "kinematics/sampling expected ",
        count,
        " tensor operands, got ",
        tensors.size());
    // Braced initialization consumes tensors and flag bits left to right.
    return results(
        std::apply(
            op,
            std::tuple<ContextManager&, Args...>{
                shared_ctx_mgr(), next(static_cast<Args*>(nullptr))...}));
  }
};

template <Device D, typename Real, bool Deriv>
std::pair<Tensor, TensorRef> alloc_kin_ws(
    const tmol::native::TensorOptions& opts,
    int64_t count,
    const Tensor& gens) {
  TORCH_CHECK(
      gens.device().is_cpu()
          && gens.scalar_type() == tmol::native::ScalarType::Int,
      "kinematic gens must be a CPU int32 tensor");
  uint64_t ws_bytes = kernels::kinematic_workspace_bytes<D>(
      count,
      gens.const_data_ptr<int32_t>(),
      int64_t(gens.numel() / 2),
      sizeof(Real) == 4 ? 32 : 64,
      Deriv ? 1 : 0);
  TORCH_CHECK(ws_bytes != UINT64_MAX, "invalid kinematic workspace");
  auto ws_raw = tmol::native::empty(
      {int64_t(ws_bytes + 64)}, opts.dtype(tmol::native::ScalarType::Byte));
  void* aligned = reinterpret_cast<void*>(
      (reinterpret_cast<uintptr_t>(ws_raw.data_ptr()) + 63) & ~uintptr_t(63));
  return {ws_raw, TensorRef{aligned, {int64_t(ws_bytes)}, 1, DType::U8}};
}

template <Device D, typename Real>
std::vector<Tensor> kin_forward_typed(
    const Tensor& dofs_in,
    const Tensor& nodes_in,
    const Tensor& scans_in,
    const Tensor& gens_in,
    const Tensor& kintree_in) {
  Tensor dofs = ensure_contig(dofs_in), nodes = ensure_contig(nodes_in),
         scans = ensure_contig(scans_in), gens = ensure_contig(gens_in),
         kintree = ensure_contig(kintree_in);
  int64_t const count = dofs.size(0);
  auto opts = dofs.options();
  auto xyz = tmol::native::empty({count, 3}, opts);
  auto hts = tmol::native::empty({count, 4, 4}, opts);
  auto [ws_raw, ws_r] = alloc_kin_ws<D, Real, false>(opts, count, gens);
  std::array<TensorRef, 4> in_r = {
      to_ref(dofs), to_ref(kintree), to_ref(nodes), to_ref(scans)};
  std::array<TensorRef, 2> out_r = {to_ref(hts.reshape({count, 16})), ws_r};
  kernels::execute_kinematic_scan<D, Real, false>(
      TensorSpan{in_r.data(), 4},
      to_ref(xyz),
      TensorSpan{out_r.data(), 2},
      gens.const_data_ptr<int32_t>(),
      size_t(gens.numel()));
  return {xyz, hts};
}

template <Device D, typename Real>
Tensor kin_deriv_typed(
    const Tensor& dVdx_in,
    const Tensor& hts_in,
    const Tensor& dofs_in,
    const Tensor& nodes_in,
    const Tensor& scans_in,
    const Tensor& gens_in,
    const Tensor& kintree_in) {
  Tensor dVdx = ensure_contig(dVdx_in), hts = ensure_contig(hts_in),
         dofs = ensure_contig(dofs_in), nodes = ensure_contig(nodes_in),
         scans = ensure_contig(scans_in), gens = ensure_contig(gens_in),
         kintree = ensure_contig(kintree_in);
  int64_t const count = dVdx.size(0);
  auto opts = dofs.options();
  auto ddofs = tmol::native::empty({count, 9}, opts);
  auto [ws_raw, ws_r] = alloc_kin_ws<D, Real, true>(opts, count, gens);
  std::array<TensorRef, 6> in_r = {
      to_ref(dVdx),
      to_ref(hts.reshape({count, 16})),
      to_ref(dofs),
      to_ref(kintree),
      to_ref(nodes),
      to_ref(scans)};
  kernels::execute_kinematic_scan<D, Real, true>(
      TensorSpan{in_r.data(), 6},
      to_ref(ddofs),
      TensorSpan{&ws_r, 1},
      gens.const_data_ptr<int32_t>(),
      size_t(gens.numel()));
  return ddofs;
}

#ifdef __CUDACC__
inline auto checked_batched_generations(
    const Tensor& gens,
    const Tensor& nodes,
    const Tensor& scans,
    const Tensor& kintree,
    int64_t count) {
  TORCH_CHECK(
      kintree.is_cuda()
          && kintree.scalar_type() == tmol::native::ScalarType::Int
          && kintree.dim() == 2 && kintree.size(0) == count
          && kintree.size(1) == 6,
      "kintree must be CUDA int32 with shape (count, 6)");
  TORCH_CHECK(
      gens.device().is_cpu()
          && gens.scalar_type() == tmol::native::ScalarType::Int
          && gens.dim() == 2 && gens.size(1) == 2 && gens.size(0) >= 1
          && gens.size(0) - 1 <= kinematics::detail::kMaxFusedGens,
      "gens_0 must be a CPU int32 generation table with a sentinel");
  // generation_view checks the zero origin and monotonicity of both columns.
  auto view = kernels::generation_view(
      gens.const_data_ptr<int32_t>(), size_t(gens.numel()));
  auto last = view[view.size(0) - 1];
  TORCH_CHECK(
      last.node_start <= nodes.size(0) && last.scan_start <= scans.size(0),
      "gens_0 offsets exceed nodes_0 or scans_0");
  return view;
}
#endif

template <Device D, typename Real>
std::vector<Tensor> kin_forward_batched_typed(
    const Tensor& dofs_in,
    const Tensor& nodes_0_in,
    const Tensor& scans_0_in,
    const Tensor& gens_0_in,
    const Tensor& kintree_in,
    int64_t n_poses,
    int64_t atoms_per_pose) {
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    Tensor dofs = ensure_contig(dofs_in), nodes_0 = ensure_contig(nodes_0_in),
           scans_0 = ensure_contig(scans_0_in),
           gens_0 = ensure_contig(gens_0_in),
           kintree = ensure_contig(kintree_in);
    int64_t const count = dofs.size(0);
    TORCH_CHECK(
        n_poses > 0 && atoms_per_pose > 0
            && count == 1 + n_poses * atoms_per_pose,
        "kin_fwd_batched: count != 1 + n_poses * atoms_per_pose");
    int64_t const max_atoms = std::is_same_v<Real, float> ? 128 : 64;
    TORCH_CHECK(
        atoms_per_pose <= max_atoms,
        "kin_fwd_batched: atoms_per_pose exceeds shared memory limit");
    auto gens_v =
        checked_batched_generations(gens_0, nodes_0, scans_0, kintree, count);
    auto opts = dofs.options();
    auto xyz = tmol::native::empty({count, 3}, opts);
    auto hts = tmol::native::empty({count, 4, 4}, opts);
    cudaStream_t stream = kernels::detail::tu_cuda_stream();
    kinematics::forward_kinematics_batched_cuda_native<Real, int32_t>(
        stream,
        static_cast<int>(n_poses),
        static_cast<int>(atoms_per_pose),
        tv<kinematics::KinDofs<Real>, 1, Device::CUDA>(dofs),
        tv<int32_t, 1, Device::CUDA>(nodes_0),
        tv<int32_t, 1, Device::CUDA>(scans_0),
        gens_v,
        kernels::
            ref_view<kinematics::KinForestParams<int32_t>, 1, Device::CUDA>(
                to_ref(kintree)),
        tv<kinematics::KinTransform<Real>, 1, Device::CUDA>(
            hts.reshape({count, 16})),
        tv<kinematics::KinCoord<Real>, 1, Device::CUDA>(xyz));
    kernels::detail::check_cuda(cudaGetLastError());
    return {xyz, hts};
  }
#endif
  TORCH_CHECK(false, "kin_fwd_batched is only supported on CUDA");
}

template <Device D, typename Real>
Tensor kin_deriv_batched_typed(
    const Tensor& dVdx_in,
    const Tensor& hts_in,
    const Tensor& dofs_in,
    const Tensor& nodes_0_in,
    const Tensor& scans_0_in,
    const Tensor& gens_0_in,
    const Tensor& kintree_in,
    int64_t n_poses,
    int64_t atoms_per_pose) {
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    Tensor dVdx = ensure_contig(dVdx_in), hts = ensure_contig(hts_in),
           dofs = ensure_contig(dofs_in), nodes_0 = ensure_contig(nodes_0_in),
           scans_0 = ensure_contig(scans_0_in),
           gens_0 = ensure_contig(gens_0_in),
           kintree = ensure_contig(kintree_in);
    int64_t const count = dVdx.size(0);
    TORCH_CHECK(dofs.size(0) == count, "dofs and dVdx counts must match");
    TORCH_CHECK(
        n_poses > 0 && atoms_per_pose > 0
            && count == 1 + n_poses * atoms_per_pose,
        "kin_deriv_batched: count != 1 + n_poses * atoms_per_pose");
    TORCH_CHECK(
        atoms_per_pose <= 128,
        "kin_deriv_batched: atoms_per_pose exceeds shared memory limit");
    auto gens_v =
        checked_batched_generations(gens_0, nodes_0, scans_0, kintree, count);
    auto opts = dofs.options();
    auto ddofs = tmol::native::empty({count, 9}, opts);
    cudaStream_t stream = kernels::detail::tu_cuda_stream();
    kinematics::kin_derivatives_batched_cuda_native<Real, int32_t, double>(
        stream,
        static_cast<int>(n_poses),
        static_cast<int>(atoms_per_pose),
        tv<kinematics::KinCoord<Real>, 1, Device::CUDA>(dVdx),
        tv<kinematics::KinTransform<Real>, 1, Device::CUDA>(
            hts.reshape({count, 16})),
        tv<kinematics::KinDofs<Real>, 1, Device::CUDA>(dofs),
        tv<int32_t, 1, Device::CUDA>(nodes_0),
        tv<int32_t, 1, Device::CUDA>(scans_0),
        gens_v,
        kernels::
            ref_view<kinematics::KinForestParams<int32_t>, 1, Device::CUDA>(
                to_ref(kintree)),
        tv<kinematics::KinDofs<Real>, 1, Device::CUDA>(ddofs));
    kernels::detail::check_cuda(cudaGetLastError());
    return ddofs;
  }
#endif
  TORCH_CHECK(false, "kin_deriv_batched is only supported on CUDA");
}

template <Device D, typename Real>
Tensor kin_inverse_typed(
    const Tensor& coords_in,
    const Tensor& parent_in,
    const Tensor& fx_in,
    const Tensor& fy_in,
    const Tensor& fz_in,
    const Tensor& doftype_in) {
  Tensor coords = ensure_contig(coords_in), parent = ensure_contig(parent_in),
         fx = ensure_contig(fx_in), fy = ensure_contig(fy_in),
         fz = ensure_contig(fz_in), dt = ensure_contig(doftype_in);
  int64_t const n = coords.size(0);
  auto opts = coords.options();
  auto hts = tmol::native::empty({n, 4, 4}, opts);
  auto dofs = tmol::native::empty({n, 9}, opts);
  ContextManager mgr;
  kinematics::inverse_kinematics_native<KernelOps, D, Real, int32_t>(
      mgr,
      tv<kinematics::KinCoord<Real>, 1, D>(coords),
      tv<int32_t, 1, D>(parent),
      tv<int32_t, 1, D>(fx),
      tv<int32_t, 1, D>(fy),
      tv<int32_t, 1, D>(fz),
      tv<int32_t, 1, D>(dt),
      tv<kinematics::KinTransform<Real>, 1, D>(hts.reshape({n, 16})),
      tv<kinematics::KinDofs<Real>, 1, D>(dofs));
  return dofs;
}

template <Device D>
std::vector<Tensor> kin_stencil_dev(
    int64_t op, const std::vector<Tensor>& args_in, int64_t i0, int64_t i1) {
  using I = int32_t;
  using S = kinematics::NativeKinForestFromStencil<
      score::common::DeviceOperations,
      D,
      I,
      TPack,
      ContextManager>;
  KinInputs in{args_in, i0, uint64_t(i1)};
  switch (op) {
    case 0:
      return in.call(&S::assemble_pose);
    case 1:
      return in.call(&S::get_kfo_indices_for_atoms);
    case 2:
      return in.call(&S::get_kfo_atom_parents);
    case 3:
      return in.call(&S::get_children);
    case 4:
      return in.call(&S::get_id_and_frame_xyz);
    case 5:
      return in.call(&S::calculate_ff_edge_delays);
    case 7:
      return in.call(&S::get_block_parent_connectivity_from_toposort);
    case 9:
      return in.call(&S::create_minimizer_map);
    default:
      TORCH_CHECK(false, "unknown kin_stencil op");
  }
}

template <Device D>
void ExactDispatch<D>::conformer_inplace(
    int64_t op,
    const Tensor& target,
    const std::vector<Tensor>& args,
    int64_t i0,
    int64_t i1) {
  dispatch_float_dev<D>(target, [&](auto r) {
    conformer_inplace_typed<D, decltype(r)>(op, target, args, i0, i1);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::conformer_op(
    int64_t op,
    const std::vector<Tensor>& args,
    int64_t i0,
    int64_t i1,
    bool flag) {
  const Tensor& anchor = (op == 3) ? args[8] : (op == 5 ? args[1] : args[0]);
  if (op == 3 || op == 5)
    return dispatch_float_ret<D>(anchor, [&](auto r) {
      return conformer_op_typed<D, decltype(r)>(op, args, i0, i1, flag);
    });
  return with_device_ret<D>(anchor, [&] {
    return conformer_op_typed<D, float>(op, args, i0, i1, flag);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::dun_sample_chi(
    const std::vector<Tensor>& args, int64_t max_samples) {
  return dispatch_float_ret<D>(args[0], [&](auto r) {
    using Sampler = pack::rotamer::dunbrack::NativeDunbrackChiSampler<
        score::common::DeviceOperations,
        D,
        decltype(r),
        int32_t,
        TPack,
        ContextManager>;
    return KinInputs{args, max_samples, 0}.call(&Sampler::f);
  });
}

// The scan generation table stays on the host (checked by alloc_kin_ws).
// Check the other inputs before TensorRef drops their device metadata.
template <typename... Inputs>
void check_kinematic_devices(const Tensor& anchor, const Inputs&... inputs) {
  auto const device = anchor.device();
  TORCH_CHECK(
      ((inputs.device() == device) && ...),
      "kinematic operands must share a device");
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::kin_fwd(
    const Tensor& dofs,
    const Tensor& nodes,
    const Tensor& scans,
    const Tensor& gens,
    const Tensor& kintree) {
  check_kinematic_devices(dofs, nodes, scans, kintree);
  return dispatch_float_ret<D>(dofs, [&](auto r) {
    return kin_forward_typed<D, decltype(r)>(dofs, nodes, scans, gens, kintree);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::kin_fwd_batched(
    const Tensor& dofs,
    const Tensor& nodes_0,
    const Tensor& scans_0,
    const Tensor& gens_0,
    const Tensor& kintree,
    int64_t n_poses,
    int64_t atoms_per_pose) {
  check_kinematic_devices(dofs, nodes_0, scans_0, kintree);
  return dispatch_float_ret<D>(dofs, [&](auto r) {
    return kin_forward_batched_typed<D, decltype(r)>(
        dofs, nodes_0, scans_0, gens_0, kintree, n_poses, atoms_per_pose);
  });
}

template <Device D>
Tensor ExactDispatch<D>::kin_deriv(
    const Tensor& dVdx,
    const Tensor& hts,
    const Tensor& dofs,
    const Tensor& nodes,
    const Tensor& scans,
    const Tensor& gens,
    const Tensor& kintree) {
  check_kinematic_devices(hts, dVdx, dofs, nodes, scans, kintree);
  return dispatch_float_ret<D>(hts, [&](auto r) {
    return kin_deriv_typed<D, decltype(r)>(
        dVdx, hts, dofs, nodes, scans, gens, kintree);
  });
}

template <Device D>
Tensor ExactDispatch<D>::kin_deriv_batched(
    const Tensor& dVdx,
    const Tensor& hts,
    const Tensor& dofs,
    const Tensor& nodes_0,
    const Tensor& scans_0,
    const Tensor& gens_0,
    const Tensor& kintree,
    int64_t n_poses,
    int64_t atoms_per_pose) {
  check_kinematic_devices(hts, dVdx, dofs, nodes_0, scans_0, kintree);
  return dispatch_float_ret<D>(hts, [&](auto r) {
    return kin_deriv_batched_typed<D, decltype(r)>(
        dVdx,
        hts,
        dofs,
        nodes_0,
        scans_0,
        gens_0,
        kintree,
        n_poses,
        atoms_per_pose);
  });
}

template <Device D>
Tensor ExactDispatch<D>::kin_inv(
    const Tensor& coords,
    const Tensor& parent,
    const Tensor& fx,
    const Tensor& fy,
    const Tensor& fz,
    const Tensor& doftype) {
  check_kinematic_devices(coords, parent, fx, fy, fz, doftype);
  return dispatch_float_ret<D>(coords, [&](auto r) {
    return kin_inverse_typed<D, decltype(r)>(
        coords, parent, fx, fy, fz, doftype);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::kin_stencil(
    int64_t op, const std::vector<Tensor>& args, int64_t i0, int64_t i1) {
  return with_device_ret<D>(
      args[0], [&] { return kin_stencil_dev<D>(op, args, i0, i1); });
}

template <Device D>
Tensor ExactDispatch<D>::hbond_base_indices(
    int64_t n_atoms, const std::vector<Tensor>& a) {
  return with_device_ret<D>(a[0], [&] {
    return detail::hbond_base_indices<D>(n_atoms, a, [](auto& c) {
      score::hbond::potentials::
          launch_hbond_bases<score::common::DeviceOperations, D>(
              shared_ctx_mgr(), c);
    });
  });
}

template <Device D>
Tensor ExactDispatch<D>::water_gen_fwd(
    const Tensor& rot_coords, const std::vector<Tensor>& a) {
  auto& mgr = shared_ctx_mgr();
  return dispatch_float_ret<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    using namespace score::lk_ball::potentials;
    auto waters = TPack<Vec<Real, 3>, 2, D>::full(
        {rot_coords.size(0), lk_max_n_water}, Real(NAN));
    auto c = torch_bridge::detail::bind_water_inputs<D, Real>(rot_coords, a);
    water_gen_forward<score::common::DeviceOperations, D, Real, int32_t>(
        mgr, c, waters.view);
    return waters.tensor;
  });
}

template <Device D>
Tensor ExactDispatch<D>::water_gen_bwd(
    const Tensor& dE_dWxyz,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a) {
  auto& mgr = shared_ctx_mgr();
  return dispatch_float_ret<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    using GradReal = std::conditional_t<
        D == Device::CUDA && std::is_same_v<Real, float>,
        double,
        Real>;
    auto dE = TPack<Vec<GradReal, 3>, 1, D>::zeros({rot_coords.size(0)});
    auto c = torch_bridge::detail::bind_water_inputs<D, Real>(rot_coords, a);
    TView<Vec<Real, 3>, 2, D> dW = TCAST(dE_dWxyz);
    score::lk_ball::potentials::
        water_gen_backward<score::common::DeviceOperations, D, Real, int32_t>(
            mgr, c, dW, dE.view);
    return dE.template cast<Vec<Real, 3>>().tensor;
  });
}

}  // namespace tmol::torch_bridge
