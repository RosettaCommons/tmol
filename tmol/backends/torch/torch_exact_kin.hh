#pragma once
// Exact-math Torch kinematics, conformer, Dunbrack sampling, HBond bases,
// and LK-Ball water generation dispatch.

#include <array>
#include <cmath>
#include <cstdint>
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

namespace kin_detail {
using score::common::checked_dispatch_product;
using score::common::checked_dispatch_size;
template <Device DD>
using DevOps = score::common::DeviceOperations<DD>;
using Tensors = std::vector<Tensor>;
using ST = tmol::native::ScalarType;

// The plan declares each operand's type and rank. Keep tv's validation.
template <Device D>
struct ConformerInput {
  const Tensor& t;
  template <class T, size_t R>
  operator TView<T, R, D>() const {
    return tv<T, R, D>(t);
  }
};
template <Device D, class P, size_t... I, class... Extra>
P make_plan_i(const Tensors& a, std::index_sequence<I...>, Extra&&... x) {
  return P{ConformerInput<D>{a[I]}..., std::forward<Extra>(x)...};
}
template <Device D, class P, size_t N, class... Extra>
P make_plan(const Tensors& a, Extra&&... x) {
  return make_plan_i<D, P>(
      a, std::make_index_sequence<N>{}, std::forward<Extra>(x)...);
}

template <Device D, class Real>
Tensors conformer_op_typed(
    int64_t op, const Tensors& args_in, int64_t i0, int64_t i1, bool flag) {
  using namespace pack::rotamer;
  using I = int64_t;
  using B = score::common::TViewBinder<D>;
  auto a = contig_vec(args_in);
  auto idx = [](I r, int n) { return TPack<I, 2, D>::empty({r, n}); };
  auto idxp = [&](I r, I x, I y, const char* m) {
    return idx(r, checked_dispatch_product(x, y, m));
  };
  ContextManager mgr;
  // Integer-only plans need a single instantiation for each device.
  if constexpr (std::is_void_v<Real>) {
    if (op == 0) {
      auto o = idx(2, checked_dispatch_size(i0, "conformer row indices"));
      auto p = make_plan<D, ConformerRowIndexPlan<B::template View, I>, 3>(
          a, o.view);
      launch_conformer_row_indices<KernelOps, D>(mgr, p, int(i1));
      return {o.tensor};
    }
    if (op == 1) {
      auto o = idxp(2, a[3].size(0), a[3].size(1), "conformer chi indices");
      auto p =
          make_plan<D, ChiDofIndexPlan<B::template View, I>, 5>(a, o.view, i0);
      launch_chi_dof_indices<KernelOps, D>(mgr, p);
      return {o.tensor};
    }
    if (op == 2) {
      auto o = idxp(2, a[0].numel(), a[5].size(1), "mainchain rows");
      auto p = make_plan<D, MainchainDofIndexPlan<B::template View, I>, 8>(
          a, int(i0));
      launch_mainchain_row_indices<KernelOps, D>(mgr, p, o.view);
      return {o.tensor};
    }
    if (op == 4) {
      auto o = idxp(5, a[3].size(0), a[3].size(1), "chi corr indices");
      auto p = make_plan<D, ChiCorrectionIndexPlan<B::template View, I>, 6>(a);
      launch_chi_correction_indices<KernelOps, D>(mgr, p, o.view);
      return {o.tensor};
    }
    TORCH_CHECK(false, "invalid conformer_op");
  } else if (op == 3) {
    int n =
        checked_dispatch_product(a[0].numel(), a[5].size(1), "mainchain atoms");
    auto o = idxp(2, n, 9, "mainchain dof indices");
    auto p = make_plan<D, MainchainDofCopy<B::template View, Real, I>, 10>(
        a, int(i0));
    launch_mainchain_dof_indices<KernelOps, D, Real>(mgr, p, o.view);
    return {o.tensor};
  } else {
    auto gc = TPack<Real, 2, D>::zeros({a[1].size(0), 3});
    auto gw = TPack<Real, 2, D>::zeros({flag ? a[2].size(0) : 0, 9});
    auto c = make_plan<D, ChiCorrectionDerivatives<B::template View, Real>, 4>(
        a, gc.view, gw.view);
    if (flag)
      launch_chi_correction_derivatives<KernelOps, D, Real, true>(mgr, c);
    else
      launch_chi_correction_derivatives<KernelOps, D, Real, false>(mgr, c);
    return {gc.tensor, gw.tensor};
  }
}

// Bind framework-neutral kernel signature in declaration order without copying
// already-contiguous operands.
struct KinInputs {
  const Tensors& tensors;
  int64_t extent;
  uint64_t flags;
  size_t pos = 0;
  Tensors copies{};
  template <class T, size_t N, Device D>
  static Tensors results(TPack<T, N, D>&& p) {
    return {std::move(p.tensor)};
  }
  template <class... P>
  static Tensors results(std::tuple<P...>&& p) {
    return unpack_packs(std::move(p));
  }
  int64_t next(int64_t*) const { return extent; }
  bool next(bool*) {
    bool bit = flags & 1;
    flags >>= 1;
    return bit;
  }
  template <class T, size_t R, Device D>
  auto next(TView<T, R, D>*) {
    const auto& t = tensors[pos++];
    TORCH_CHECK(
        t.device().type() == D
            && (D == Device::CPU || t.device() == tensors.front().device()),
        "kinematics/sampling input ",
        pos - 1,
        " on wrong device");
    const auto& c = t.is_contiguous() ? t : copies.emplace_back(t.contiguous());
    return tv<T, R, D>(c);
  }
  template <class Result, class... Args>
  Tensors call(Result (*op)(ContextManager&, Args...)) {
    constexpr size_t n = (size_t(!std::is_arithmetic_v<Args>) + ...);
    TORCH_CHECK(
        tensors.size() == n,
        "kinematics/sampling expected ",
        n,
        " tensor operands, got ",
        tensors.size());
    std::tuple<ContextManager&, Args...> args{
        shared_ctx_mgr(), next(static_cast<Args*>(nullptr))...};
    return results(std::apply(op, std::move(args)));
  }
};

struct KinScanArgs {
  const Tensor &dofs, &nodes, &scans, &gens, &kintree;
};
struct KinGrad {
  const Tensor *dVdx = nullptr, *hts = nullptr;
};

template <Device D, class Real, bool Deriv>
std::pair<Tensor, TensorRef> alloc_kin_ws(
    const tmol::native::TensorOptions& opts, int64_t count, const Tensor& g) {
  TORCH_CHECK(
      g.device().is_cpu() && g.scalar_type() == ST::Int,
      "kinematic gens must be a CPU int32 tensor");
  int bits = sizeof(Real) == 4 ? 32 : 64;
  uint64_t wb = kernels::kinematic_workspace_bytes<D>(
      count, g.const_data_ptr<int32_t>(), int64_t(g.numel() / 2), bits, Deriv);
  TORCH_CHECK(wb != UINT64_MAX, "invalid kinematic workspace");
  auto raw = tmol::native::empty({int64_t(wb + 64)}, opts.dtype(ST::Byte));
  auto addr =
      kernels::align_bytes<64>(reinterpret_cast<uintptr_t>(raw.data_ptr()));
  return {
      std::move(raw),
      TensorRef{reinterpret_cast<void*>(addr), {int64_t(wb)}, 1, DType::U8}};
}

#ifdef __CUDACC__
inline auto checked_batched_generations(
    const Tensor& g,
    const Tensor& n,
    const Tensor& s,
    const Tensor& kt,
    int64_t count) {
  TORCH_CHECK(
      kt.is_cuda() && kt.scalar_type() == ST::Int && kt.dim() == 2
          && kt.size(0) == count && kt.size(1) == 6,
      "kintree must be CUDA int32 with shape (count, 6)");
  TORCH_CHECK(
      g.device().is_cpu() && g.scalar_type() == ST::Int && g.dim() == 2
          && g.size(1) == 2 && g.size(0) >= 1
          && g.size(0) - 1 <= kinematics::detail::kMaxFusedGens,
      "gens_0 must be a CPU int32 generation table with a sentinel");
  auto view =
      kernels::generation_view(g.const_data_ptr<int32_t>(), size_t(g.numel()));
  auto last = view[view.size(0) - 1];
  TORCH_CHECK(
      last.node_start <= n.size(0) && last.scan_start <= s.size(0),
      "gens_0 offsets exceed nodes_0 or scans_0");
  return view;
}
#endif

// Check non-host inputs before TensorRef drops their device metadata.
template <class... Inputs>
const Tensor& check_kin_devs(const Tensor& anchor, const Inputs&... inputs) {
  auto dev = anchor.device();
  TORCH_CHECK(
      ((inputs.device() == dev) && ...),
      "kinematic operands must share a device");
  return anchor;
}

template <Device D, bool Batched, bool Deriv = false>
auto kin_scan(
    const KinScanArgs& s,
    [[maybe_unused]] int64_t np = 0,
    [[maybe_unused]] int64_t ap = 0,
    KinGrad g = {}) {
  using Result = std::conditional_t<Deriv, Tensor, Tensors>;
  const Tensor& anchor = [&]() -> const Tensor& {
    if constexpr (Deriv)
      return check_kin_devs(
          *g.hts, *g.dVdx, s.dofs, s.nodes, s.scans, s.kintree);
    else
      return check_kin_devs(s.dofs, s.nodes, s.scans, s.kintree);
  }();
  return dispatch_float_ret<D>(anchor, [&](auto r) -> Result {
    using Real = decltype(r);
    [[maybe_unused]] constexpr auto name =
        Deriv ? "kin_deriv_batched" : "kin_fwd_batched";
#ifdef __CUDACC__
    constexpr bool fused = D == Device::CUDA;
#else
    constexpr bool fused = false;
#endif
    if constexpr (Batched && !fused) {
      TORCH_CHECK(false, name, " is only supported on CUDA");
    } else {
      Tensor dVdx, hts;
      if constexpr (Deriv) {
        dVdx = ensure_contig(*g.dVdx);
        hts = ensure_contig(*g.hts);
      }
      Tensor dofs = ensure_contig(s.dofs), nodes = ensure_contig(s.nodes),
             scans = ensure_contig(s.scans), gens = ensure_contig(s.gens),
             kintree = ensure_contig(s.kintree);
      int64_t count = (Deriv ? dVdx : dofs).size(0);
#ifdef __CUDACC__
      kernels::HostGenerations gens_v;
      if constexpr (Batched) {
        if constexpr (Deriv)
          TORCH_CHECK(dofs.size(0) == count, "dofs and dVdx counts must match");
        TORCH_CHECK(
            np > 0 && ap > 0 && count == 1 + np * ap,
            name,
            ": count != 1 + n_poses * atoms_per_pose");
        constexpr int lim = Deriv || std::is_same_v<Real, float> ? 128 : 64;
        TORCH_CHECK(
            ap <= lim, name, ": atoms_per_pose exceeds shared memory limit");
        gens_v =
            checked_batched_generations(gens, nodes, scans, kintree, count);
      }
#endif
      auto opts = dofs.options();
      auto out = tmol::native::empty({count, Deriv ? 9 : 3}, opts);
      if constexpr (!Deriv) hts = tmol::native::empty({count, 4, 4}, opts);
      if constexpr (!Batched) {
        auto [ws_raw, ws] = alloc_kin_ws<D, Real, Deriv>(opts, count, gens);
        auto hr = to_ref(hts.reshape({count, 16}));
        TensorRef in[] = {
            Deriv ? to_ref(dVdx) : TensorRef{},
            hr,
            to_ref(dofs),
            to_ref(kintree),
            to_ref(nodes),
            to_ref(scans)};
        TensorRef aux[] = {hr, ws};
        TensorSpan ins{in + (Deriv ? 0 : 2), Deriv ? 6 : 4};
        TensorSpan outs{aux + (Deriv ? 1 : 0), Deriv ? 1 : 2};
        auto* gp = gens.const_data_ptr<int32_t>();
        auto& fn = kernels::execute_kinematic_scan<D, Real, Deriv>;
        fn(ins, to_ref(out), outs, gp, size_t(gens.numel()));
      }
#ifdef __CUDACC__
      else {
        using namespace kinematics;
        auto st = kernels::detail::tu_cuda_stream();
        auto tr = tv<KinTransform<Real>, 1, D>(hts.reshape({count, 16}));
        auto dv = tv<KinDofs<Real>, 1, D>(dofs);
        auto nv = tv<int32_t, 1, D>(nodes), sv = tv<int32_t, 1, D>(scans);
        auto kt =
            kernels::ref_view<KinForestParams<int32_t>, 1, D>(to_ref(kintree));
        int npi = int(np), api = int(ap);
        if constexpr (Deriv) {
          auto& fn = kin_derivatives_batched_cuda_native<Real, int32_t, double>;
          auto gx = tv<KinCoord<Real>, 1, D>(dVdx);
          auto gd = tv<KinDofs<Real>, 1, D>(out);
          fn(st, npi, api, gx, tr, dv, nv, sv, gens_v, kt, gd);
        } else {
          auto& fn = forward_kinematics_batched_cuda_native<Real, int32_t>;
          auto oc = tv<KinCoord<Real>, 1, D>(out);
          fn(st, npi, api, dv, nv, sv, gens_v, kt, tr, oc);
        }
        kernels::detail::check_cuda(cudaGetLastError());
      }
#endif
      if constexpr (Deriv)
        return out;
      else
        return {std::move(out), std::move(hts)};
    }
  });
}
}  // namespace kin_detail

template <Device D>
void ExactDispatch<D>::conformer_inplace(
    int64_t op,
    const Tensor& t,
    const std::vector<Tensor>& args,
    int64_t i0,
    int64_t i1) {
  dispatch_float_dev<D>(t, [&](auto r) {
    using Real = decltype(r);
    using namespace kernels;
    auto a = contig_vec(args);
    std::array<TensorRef, 10> refs;
    KernelCtx ctx{stage_refs(a, refs, t), refs[0]};
    auto run = [&](auto k, auto... x) {
      decltype(k)::template run<KernelOps, D, Real, int64_t>(ctx, x...);
    };
    if (op == 0) return run(CopyConformerDofsKernel{}, i0);
    if (op == 1) return run(AssignConformerChiKernel{});
    if (op == 2) return run(CopyConformerRowsKernel{}, i0, i1);
    if (op == 3) return run(CorrectConformerChiKernel{});
    TORCH_CHECK(false, "invalid conformer_inplace op");
  });
}

template <Device D>
Tensor ExactDispatch<D>::kin_inv(
    const Tensor& c,
    const Tensor& p,
    const Tensor& fx,
    const Tensor& fy,
    const Tensor& fz,
    const Tensor& dt) {
  kin_detail::check_kin_devs(c, p, fx, fy, fz, dt);
  return dispatch_float_ret<D>(c, [&](auto r) {
    using Real = decltype(r);
    using namespace kinematics;
    Tensor cc = ensure_contig(c), pc = ensure_contig(p),
           fxc = ensure_contig(fx), fyc = ensure_contig(fy),
           fzc = ensure_contig(fz), dtc = ensure_contig(dt);
    int64_t n = cc.size(0);
    auto opts = cc.options();
    auto hts = tmol::native::empty({n, 4, 4}, opts);
    auto dofs = tmol::native::empty({n, 9}, opts);
    auto iv = [](const Tensor& t) { return tv<int32_t, 1, D>(t); };
    ContextManager mgr;
    auto kv = tv<KinCoord<Real>, 1, D>(cc);
    auto dv = tv<KinDofs<Real>, 1, D>(dofs);
    auto th = tv<KinTransform<Real>, 1, D>(hts.reshape({n, 16}));
    auto& fn = inverse_kinematics_native<KernelOps, D, Real, int32_t>;
    fn(mgr, kv, iv(pc), iv(fxc), iv(fyc), iv(fzc), iv(dtc), th, dv);
    return dofs;
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::kin_stencil(
    int64_t op, const std::vector<Tensor>& a, int64_t i0, int64_t i1) {
  return with_device_ret<D>(a[0], [&] {
    using S = kinematics::NativeKinForestFromStencil<
        kin_detail::DevOps,
        D,
        int32_t,
        TPack,
        ContextManager>;
    kin_detail::KinInputs in{a, i0, uint64_t(i1)};
    if (op == 0) return in.call(&S::assemble_pose);
    if (op == 1) return in.call(&S::get_kfo_indices_for_atoms);
    if (op == 2) return in.call(&S::get_kfo_atom_parents);
    if (op == 3) return in.call(&S::get_children);
    if (op == 4) return in.call(&S::get_id_and_frame_xyz);
    if (op == 5) return in.call(&S::calculate_ff_edge_delays);
    if (op == 7)
      return in.call(&S::get_block_parent_connectivity_from_toposort);
    if (op == 9) return in.call(&S::create_minimizer_map);
    TORCH_CHECK(false, "unknown kin_stencil op");
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::conformer_op(
    int64_t op,
    const std::vector<Tensor>& a,
    int64_t i0,
    int64_t i1,
    bool flag) {
  const Tensor& anchor = (op == 3) ? a[8] : (op == 5 ? a[1] : a[0]);
  if (op == 3 || op == 5)
    return dispatch_float_ret<D>(anchor, [&](auto r) {
      return kin_detail::conformer_op_typed<D, decltype(r)>(
          op, a, i0, i1, flag);
    });
  return with_device_ret<D>(anchor, [&] {
    return kin_detail::conformer_op_typed<D, void>(op, a, i0, i1, flag);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::dun_sample_chi(
    const std::vector<Tensor>& args, int64_t max_samples) {
  return dispatch_float_ret<D>(args[0], [&](auto r) {
    using S = pack::rotamer::dunbrack::NativeDunbrackChiSampler<
        kin_detail::DevOps,
        D,
        decltype(r),
        int32_t,
        TPack,
        ContextManager>;
    return kin_detail::KinInputs{args, max_samples, 0}.call(&S::f);
  });
}

#define TMOL_SCAN_P                                             \
  const Tensor &dofs, const Tensor &nodes, const Tensor &scans, \
      const Tensor &gens, const Tensor &kintree
#define TMOL_SCAN_V {dofs, nodes, scans, gens, kintree}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::kin_fwd(TMOL_SCAN_P) {
  return kin_detail::kin_scan<D, false>(TMOL_SCAN_V);
}
template <Device D>
std::vector<Tensor> ExactDispatch<D>::kin_fwd_batched(
    TMOL_SCAN_P, int64_t np, int64_t ap) {
  return kin_detail::kin_scan<D, true>(TMOL_SCAN_V, np, ap);
}
template <Device D>
Tensor ExactDispatch<D>::kin_deriv(
    const Tensor& g, const Tensor& h, TMOL_SCAN_P) {
  return kin_detail::kin_scan<D, false, true>(TMOL_SCAN_V, 0, 0, {&g, &h});
}
template <Device D>
Tensor ExactDispatch<D>::kin_deriv_batched(
    const Tensor& g, const Tensor& h, TMOL_SCAN_P, int64_t np, int64_t ap) {
  return kin_detail::kin_scan<D, true, true>(TMOL_SCAN_V, np, ap, {&g, &h});
}
#undef TMOL_SCAN_V
#undef TMOL_SCAN_P

template <Device D>
Tensor ExactDispatch<D>::hbond_base_indices(
    int64_t n_atoms, const std::vector<Tensor>& a) {
  using score::hbond::potentials::launch_hbond_bases;
  return with_device_ret<D>(a[0], [&] {
    return detail::hbond_base_indices<D>(n_atoms, a, [](auto& c) {
      launch_hbond_bases<kin_detail::DevOps, D>(shared_ctx_mgr(), c);
    });
  });
}

template <Device D>
Tensor ExactDispatch<D>::water_gen_fwd(
    const Tensor& rot_coords, const std::vector<Tensor>& a) {
  return dispatch_float_ret<D>(rot_coords, [&](auto r) {
    using Real = decltype(r);
    using namespace score::lk_ball::potentials;
    auto w = TPack<Vec<Real, 3>, 2, D>::full(
        {rot_coords.size(0), lk_max_n_water}, Real(NAN));
    auto c = detail::bind_water_inputs<D, Real>(rot_coords, a);
    water_gen_forward<kin_detail::DevOps, D, Real, int32_t>(
        shared_ctx_mgr(), c, w.view);
    return w.tensor;
  });
}

template <Device D>
Tensor ExactDispatch<D>::water_gen_bwd(
    const Tensor& dE_dWxyz,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a) {
  return dispatch_float_ret<D>(rot_coords, [&](auto r) {
    using Real = decltype(r);
    using namespace score::lk_ball::potentials;
    using G = std::conditional_t<
        D == Device::CUDA && std::is_same_v<Real, float>,
        double,
        Real>;
    auto dE = TPack<Vec<G, 3>, 1, D>::zeros({rot_coords.size(0)});
    auto c = detail::bind_water_inputs<D, Real>(rot_coords, a);
    TView<Vec<Real, 3>, 2, D> dW = TCAST(dE_dWxyz);
    water_gen_backward<kin_detail::DevOps, D, Real, int32_t>(
        shared_ctx_mgr(), c, dW, dE.view);
    return dE.template cast<Vec<Real, 3>>().tensor;
  });
}

}  // namespace tmol::torch_bridge
