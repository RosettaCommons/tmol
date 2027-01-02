#pragma once
// Framework-free TensorRef runners for conformer DOFs, IO, Armijo, kinematics,
// Dunbrack sampling, B-spline fitting, and shared workspace size dispatch.

#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include <tmol/io/details/compiled/histidine_kernels.hh>
#include <tmol/io/details/compiled/hydrogen_completion.hh>
#include <tmol/io/details/compiled/leaf_atom_kernels.hh>
#include <tmol/kernels/registry.hh>
#include <tmol/kinematics/compiled/host_pose_kinematics.hh>
#include <tmol/kinematics/compiled/native_kinematics.hh>
#ifdef __CUDACC__
#include <tmol/kinematics/compiled/native_kinematics_cuda.cuh>
#include <tmol/pack/rotamer/dunbrack/native_sampling.impl.hh>
#else
#include <tmol/kinematics/compiled/native_kinematics_cpu.hh>
#endif
#include <tmol/numeric/bspline_compiled/bspline_coeffs.hh>
#include <tmol/optimization/armijo.hh>
#include <tmol/pack/rotamer/conformer_dofs.hh>
#include <tmol/pack/rotamer/dunbrack/host_sampling.hh>
#include <tmol/utility/portable/philox.hh>

namespace tmol::kernels {

TMOL_KERNEL_ELEM(
    io::details::compiled::HisAtomIndsInCanonicalOrdering<int32_t>, int32_t, 8);

// ---------------------------------------------------------------------------
// Conformer DOF kernels (hot GPU build_rotamers)
// ---------------------------------------------------------------------------
template <typename T>
inline void require_aligned(const void* p, const char* msg) {
  check(reinterpret_cast<uintptr_t>(p) % alignof(T) == 0, msg);
}

struct ConformerKernelBase : KernelBase {
  static constexpr uint8_t zero_mask(Device, DType) { return 0; }

  template <Device D, typename Real>
  static auto bind_aliased(const KernelCtx& k, size_t n, int64_t width = 9) {
    check(k.a.size() == n && !k.gradient, "incorrect conformer DOF arguments");
    auto in0 = Views<D>{k.a}.template v<Real, 2>(0, {-1, width});
    require_shape(k.energy, ElemSpec<Real>::dtype, {in0.size(0), in0.size(1)});
    check(
        k.energy.data == k.a[0].data,
        "conformer kernel requires an aliased DOF result");
    return ref_view<Real, 2, D>(k.energy);
  }
};

struct CopyConformerDofsKernel : ConformerKernelBase {
  template <
      template <Device> class Ops,
      Device D,
      class Real,
      class I = int32_t>
  static void run(const KernelCtx& k, int64_t sampler) {
    using namespace pack::rotamer;
    auto out = bind_aliased<D, Real>(k, 10);
    Views<D> in{k.a};
    auto a1 = in.template v<Real, 2>(1, {-1, 9});
    auto a2 = in.template v<I, 1>(2, {-1});
    auto a6 = in.template v<I, 1>(6, {-1});
    auto rows = a2.size(0), types = a6.size(0);
    auto a7 = in.template v<I, 2>(7, {types, -1});
    auto a8 = in.template v<I, 4>(8, {-1, -1, types, a7.size(1)});
    check(
        sampler >= 0 && sampler < a8.size(0),
        "conformer sampler index out of range");
    MainchainDofCopy<TViewBinder<D>::template View, Real, I> c{
        a2,
        in(3, {rows}),
        in(4, {rows}),
        in(5, {rows}),
        a6,
        a7,
        a8,
        in(9, {types, -1}),
        a1,
        out,
        int(sampler)};
    k.prepare();
    ContextManager ctx;
    launch_copy_mainchain_dofs<Ops, D, Real>(ctx, c);
  }
};

template <bool Correct>
struct ChiConformerKernel : ConformerKernelBase {
  template <
      template <Device> class Ops,
      Device D,
      class Real,
      class I = int32_t>
  static void run(const KernelCtx& k) {
    using namespace pack::rotamer;
    constexpr size_t off = Correct ? 1 : 0;
    auto out = bind_aliased<D, Real>(k, 8 + off);
    Views<D> in{k.a};
    auto a1 = in.template v<Real, 2>(1, {-1, -1});
    auto ar = in.template v<I, 1>(2 + off, {-1});
    auto nr = a1.size(0), nc = a1.size(1), r = ar.size(0);
    auto bind_tail = [&](auto at, size_t off_idx) {
      return in(off_idx, {at.size(0), at.size(1)});
    };
    if constexpr (Correct) {
      auto at = in.template v<I, 3>(7, {-1, -1, 4});
      ChiDofCorrection<TViewBinder<D>::template View, Real, I> c{
          ar,
          in(4, {r}),
          in(5, {nr}),
          in(6, {nr, nc}),
          a1,
          in(2, {-1, 3}),
          at,
          bind_tail(at, 8),
          out};
      k.prepare();
      ContextManager ctx;
      launch_correct_chi_dofs<Ops, D, Real>(ctx, c);
    } else {
      auto at = in.template v<I, 2>(6, {-1, -1});
      ChiDofAssignment<TViewBinder<D>::template View, Real, I> c{
          ar,
          in(3, {r}),
          in(4, {nr}),
          in(5, {nr, nc}),
          a1,
          at,
          bind_tail(at, 7),
          out};
      k.prepare();
      ContextManager ctx;
      launch_assign_chi_dofs<Ops, D, Real>(ctx, c);
    }
  }
};
using AssignConformerChiKernel = ChiConformerKernel<false>;
using CorrectConformerChiKernel = ChiConformerKernel<true>;

struct CopyConformerRowsKernel : ConformerKernelBase {
  template <
      template <Device> class Ops,
      Device D,
      class Real,
      class I = int32_t>
  static void run(const KernelCtx& k, int64_t n_rows, int64_t root_shift) {
    using namespace pack::rotamer;
    auto out = bind_aliased<D, Real>(k, 5, -1);
    Views<D> in{k.a};
    auto a2 = in.template v<I, 1>(2, {-1});
    auto n = a2.size(0);
    check(
        root_shift >= 0 && root_shift <= 1 && (n_rows <= 0 || n > 0),
        "invalid conformer row-copy layout");
    ConformerRowCopy<TViewBinder<D>::template View, Real, I> c{
        a2, in(3, {n}), in(4, {n + 1}), in(1, {-1, out.size(1)}), out};
    k.prepare();
    ContextManager ctx;
    launch_copy_conformer_rows<Ops, D>(ctx, c, n_rows, int(root_shift));
  }
};

// ---------------------------------------------------------------------------
// IO stages (leaf atoms, histidine tautomerization, hydrogen completion)
// ---------------------------------------------------------------------------
struct LeafAtomStage : StageBase {
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s) {
    check(
        (s.op == 0 || s.op == 1)
            && (s.a.size() == 13 + size_t(s.op)
                || s.a.size() == 14 + size_t(s.op))
            && s.out.size() == 1,
        "invalid leaf atom execution stage");
    dispatch_real_bool(
        require_real(s.a[0]), s.op != 0, [&](auto rtag, auto btag) {
          using Real = decltype(rtag);
          constexpr bool Bwd = decltype(btag)::value;
          using I = int32_t;
          using V = Vec<Real, 3>;
          using namespace io::details::compiled;
          Views<D> in{s.a}, out{s.out};
          auto a0 = in.template v<V, 2>(0, {-1, -1});
          auto poses = a0.size(0), atoms = a0.size(1);
          auto a1 = in.template v<bool, 3>(1, {poses, -1, -1});
          auto blocks = a1.size(1), w = a1.size(2);
          auto a5 = in.template v<Vec<I, 2>, 3>(5, {poses, blocks, -1});
          auto ports = a5.size(2);
          auto a6 = in.template v<I, 1>(6, {-1});
          auto types = a6.size(0);
          auto a12 = in.template v<Real, 2>(12, {-1, -1});
          check(
              (a12.size(0) == 0 && a12.size(1) == 0)
                  || (a12.size(0) == poses && a12.size(1) == atoms),
              "leaf atom dihedrals require shape (0, 0) or (poses, atoms)");
          // Optional selected coordinates precede the backward cotangent.
          bool const has_sel = s.a.size() == 14 + Bwd;
          auto sel = has_sel ? in.template v<V, 2>(13, {poses, atoms})
                             : TView<V, 2, D>{};
          LeafAtomContext<Real, I, D> c{
              a0,
              a1,
              in(2, {poses, atoms}),
              in(3, {poses, blocks}),
              in(4, {poses, blocks}),
              a5,
              a6,
              in(7, {types, ports, w}),
              in(8, {types, w, 3}),
              in(9, {types, w, 3}),
              in(10, {types, w, 3}),
              in(11, {types, w, 3}),
              a12,
              sel};
          auto src =
              Bwd ? in.template v<V, 2>(s.a.size() - 1, {poses, atoms}) : a0;
          auto dst = out.template v<V, 2>(0, {poses, atoms});
          s.clear();
          ContextManager mgr;
          launch_pose_leaf_atoms<Bwd, Ops, D, Real, I>(mgr, c, src, dst);
        });
  }
};

struct HistidineStage : StageBase {
  static int fill(int64_t, size_t idx, bool) { return idx == 2 ? 0 : -1; }
  template <template <Device> class Ops, Device D, typename Real>
  static void run_typed(const StageCtx& s) {
    using I = int32_t;
    using namespace io::details::compiled;
    Views<D> in{s.a}, out{s.out};
    auto a0 = in.template v<Vec<Real, 3>, 3>(0, {-1, -1, -1});
    auto p = a0.size(0), r = a0.size(1), n = a0.size(2);
    auto src = in.template v<I, 2>(2, {p, r});
    auto a3 = in.template v<int64_t, 1>(3, {-1});
    auto a6 = in.template v<HisAtomIndsInCanonicalOrdering<I>, 1>(6, {-1});
    check(a6.size(0) >= 1, "histidine atom table cannot be empty");
    HisTautContext<Real, I, D> c{
        a0,
        in(1, {p, r}),
        out(0, {p, r}),
        a3,
        in(4, {a3.size(0)}),
        in(5, {p, r, n}),
        a6,
        out(1, {p, r, n}),
        out(2, {p, r})};
    int rows = score::common::checked_dispatch_product(p, r, "his rows");
    int atoms = score::common::checked_dispatch_product(rows, n, "his map");
    s.clear();
    ContextManager mgr;
    LAUNCH_BOX_128;
    Ops<D>::template forall_independent<launch_t>(
        mgr, std::max(rows, atoms), [=] TMOL_DEVICE_FUNC(int idx) {
          if (idx < rows)
            c.res_type_variants[idx / r][idx % r] = src[idx / r][idx % r];
          if (idx < atoms)
            c.his_remapping_dst_index[idx / (r * n)][(idx / n) % r][idx % n] =
                idx % n;
        });
    launch_resolve_his_taut<Ops, D, Real, I>(mgr, c);
  }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s) {
    check(
        s.op == 0 && s.a.size() == 7 && s.out.size() == 3,
        "invalid histidine resolution arguments");
    dispatch_real(require_real(s.a[0]), [&](auto real) {
      run_typed<Ops, D, decltype(real)>(s);
    });
  }
};

struct HydrogenStage : StageBase {
  static int fill(int64_t, size_t, bool) { return -1; }
  template <
      int Mode,
      template <Device> class Ops,
      Device D,
      class Real,
      class I>
  static void launch_completion(const StageCtx& s) {
    using V = Vec<Real, 3>;
    using namespace io::details::compiled;
    Views<D> in{s.a}, out{s.out};
    auto a0 = in.template v<V, 2>(0, {-1, -1});
    auto p = a0.size(0), n = a0.size(1);
    auto a1 = in.template v<I, 2>(1, {p, -1});
    auto r = a1.size(1);
    auto a3 = in.template v<Vec<I, 2>, 3>(3, {p, r, -1});
    auto a4 = in.template v<I, 2>(4, {-1, a3.size(2)});
    auto t = a4.size(0);
    auto a5 = in.template v<bool, 3>(5, {p, r, -1});
    auto w = a5.size(2);
    HydrogenCompletionContext<Real, I, D> c{
        a0,
        a1,
        in(2, {p, r}),
        a3,
        a4,
        a5,
        in(6, {t, w}),
        in(7, {t, w}),
        in(8, {t, w, 3}),
        in(9, {t, w}),
        in(10, {t, w}),
        in(11, {t, w, 3}),
        in(12, {t, w})};
    auto o0 = out.template v<V, 2>(0, {p, n});
    TView<V, 2, D> weights, dir, wout;
    TView<Real, 2, D> ddir, dout;
    if constexpr (Mode > 0) {
      weights = in(13, {p, n});
      dout = out(1, {t, w});
    }
    if constexpr (Mode == 2) {
      dir = in(14, {p, n});
      ddir = in(15, {t, w});
      wout = out(2, {p, n});
    }
    s.clear();
    ContextManager mgr;
    launch_hydrogen_completion<Mode, Ops, D>(
        mgr, c, weights, dir, ddir, o0, dout, wout);
  }
  template <template <Device> class Ops, Device D, typename I = int32_t>
  static void run(const StageCtx& s) {
    constexpr size_t nin[] = {13, 14, 16, 5}, nout[] = {1, 2, 3, 1};
    check(
        s.op >= 0 && s.op <= 3 && s.a.size() == nin[s.op]
            && s.out.size() == nout[s.op],
        "invalid hydrogen execution stage");
    dispatch_real(require_real(s.a[0]), [&](auto real) {
      using Real = decltype(real);
      if (s.op == 3) {
        using namespace io::details::compiled;
        double tol = bitcast_double(s.extent);
        check(
            std::isfinite(tol) && tol >= 0,
            "invalid hydrogen parent distance tolerance");
        Views<D> in{s.a}, out{s.out};
        auto a0 = in.template v<Vec<Real, 3>, 3>(0, {-1, -1, -1});
        auto p = a0.size(0), r = a0.size(1), n = a0.size(2);
        auto a3 = in.template v<int64_t, 2>(3, {-1, n});
        HydrogenInputContext<Real, I, D> c{
            in(1, {p, r}),
            a0,
            in(2, {p, r, n}),
            a3,
            in(4, {a3.size(0), n}),
            Real(tol),
            out(0, {p, r, n})};
        s.clear();
        ContextManager mgr;
        launch_hydrogen_input<Ops, D>(mgr, c);
      } else if (s.op == 0) {
        launch_completion<0, Ops, D, Real, I>(s);
      } else if (s.op == 1) {
        launch_completion<1, Ops, D, Real, I>(s);
      } else {
        launch_completion<2, Ops, D, Real, I>(s);
      }
    });
  }
};

// ---------------------------------------------------------------------------
// Armijo segmented line-search stage
// ---------------------------------------------------------------------------
template <class T, Device D, size_t... K>
auto span_views_1d(TensorSpan sp, size_t off, std::index_sequence<K...>) {
  return std::make_tuple(ref_view<T, 1, D>(sp[off + K])...);
}

struct ArmijoStage : StageBase {
  static int fill(int64_t, size_t, bool) { return -1; }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double first, double second) {
    constexpr const char* in_sig[] = {
        "br", "brrrr", "irr", "irrrrrrr", "irrrb"};
    constexpr const char* out_sig[] = {"r", "rrib", "r", "rribb", "rb"};
    check(
        s.op >= 0 && s.op < 5 && s.a.size() == std::strlen(in_sig[s.op])
            && s.out.size() == std::strlen(out_sig[s.op]) && s.extent == 0
            && s.width == 0 && std::isfinite(first) && std::isfinite(second),
        "invalid Armijo transition operands");
    auto real = require_real(s.a[1], "Armijo transition requires float32/64");
    auto itype =
        s.op == 1 ? s.out[2].dtype : (s.op >= 2 ? s.a[0].dtype : DType::I32);
    check(
        itype == DType::I32 || itype == DType::I64,
        "Armijo status requires int32/64");
    require_shape(s.a[1], real, {-1});
    dispatch_real_bool(real, itype == DType::I64, [&](auto rtag, auto wide) {
      using namespace tmol::optimization;
      using Real = decltype(rtag);
      using Int = std::conditional_t<decltype(wide)::value, int64_t, int32_t>;
      auto n = s.a[1].shape[0];
      auto check_span = [&](TensorSpan sp, const char* sig) {
        for (size_t i = 0; sig[i]; ++i) {
          DType dt = sig[i] == 'r'
                         ? ElemSpec<Real>::dtype
                         : (sig[i] == 'i' ? ElemSpec<Int>::dtype : DType::Bool);
          require_shape(sp[i], dt, {n});
        }
      };
      check_span(s.a, in_sig[s.op]);
      check_span(s.out, out_sig[s.op]);
      s.clear();
      auto r = [&](int k) { return ref_view<Real, 1, D>(s.a[k]); };
      auto i = [&](int k) { return ref_view<Int, 1, D>(s.a[k]); };
      auto b = [&](int k) { return ref_view<bool, 1, D>(s.a[k]); };
      auto ro = [&](int k) { return ref_view<Real, 1, D>(s.out[k]); };
      auto io = [&](int k) { return ref_view<Int, 1, D>(s.out[k]); };
      auto bo = [&](int k) { return ref_view<bool, 1, D>(s.out[k]); };
      ContextManager ctx;
      if (s.op == 0)
        launch_armijo_start<Ops, D, Real>(ctx, b(0), r(1), ro(0));
      else if (s.op == 1)
        std::apply(
            [&](auto... x) {
              launch_armijo_classify<Ops, D, Real>(
                  ctx,
                  b(0),
                  x...,
                  Real(first),
                  Real(second),
                  ro(0),
                  ro(1),
                  io(2),
                  bo(3));
            },
            span_views_1d<Real, D>(s.a, 1, std::make_index_sequence<4>{}));
      else if (s.op == 2)
        launch_armijo_trial<Ops, D, Real>(
            ctx, i(0), r(1), r(2), Real(first), ro(0));
      else if (s.op == 3)
        std::apply(
            [&](auto... x) {
              launch_armijo_update<Ops, D, Real>(
                  ctx,
                  i(0),
                  x...,
                  Real(first),
                  Real(second),
                  ro(0),
                  ro(1),
                  io(2),
                  bo(3),
                  bo(4));
            },
            span_views_1d<Real, D>(s.a, 1, std::make_index_sequence<7>{}));
      else
        launch_armijo_finalize<Ops, D, Real>(
            ctx, i(0), r(1), r(2), r(3), b(4), Real(first), ro(0), bo(1));
    });
  }
};

// ---------------------------------------------------------------------------
// Kinematics (forward, analytic VJP, inverse)
// ---------------------------------------------------------------------------
using HostGenerations =
    TView<kinematics::KinForestGenData<int32_t>, 1, Device::CPU>;

inline HostGenerations generation_view(const int32_t* data, size_t count) {
  check(
      data && count >= 2 && count % 2 == 0,
      "kinematic generations require pairs and a sentinel");
  check(!data[0] && !data[1], "kinematic generations must start at zero");
  for (size_t i = 2; i < count; ++i)
    check(data[i] >= data[i - 2], "kinematic generations must be monotonic");
  return contiguous_view<kinematics::KinForestGenData<int32_t>, 1, Device::CPU>(
      const_cast<int32_t*>(data), {int64_t(count / 2)});
}

template <Device D, typename Real, bool Derivative>
struct KinematicWorkspace {
  using SumReal = std::conditional_t<D == Device::CUDA, double, Real>;
  using Sum = Eigen::Matrix<SumReal, 6, 1>;
  PackedWorkspace storage;
  Sum* forces = nullptr;
  KinematicWorkspace(int64_t nodes, HostGenerations, void* data = nullptr)
      : storage(data) {
    check(
        nodes >= 0 && nodes <= INT32_MAX, "kinematic node count exceeds int32");
    if constexpr (Derivative) forces = storage.take<Sum>(nodes);
  }
};

template <Device D, typename Real, bool Derivative>
void execute_kinematic_scan(
    TensorSpan args,
    TensorRef result,
    TensorSpan out,
    const int32_t* gen_ptr,
    size_t gen_len,
    int poses = 0,
    int atoms_per_pose = 0) {
  using I = int32_t;
  using namespace kinematics;
  using Transform = KinTransform<Real>;
  using Dofs = KinDofs<Real>;
  using Coord = KinCoord<Real>;
  using Work = KinematicWorkspace<D, Real, Derivative>;
  constexpr size_t off = Derivative ? 2 : 0;
  check(
      args.size() == 4 + off && out.size() == (Derivative ? 1 : 2),
      "incorrect kinematic argument or result count");
  auto real = ElemSpec<Real>::dtype;
  require_shape(args[off], real, {-1, 9});
  auto count = args[off].shape[0];
  require_shape(args[off + 1], DType::I32, {count, 6});
  require_shape(args[off + 2], DType::I32, {-1});
  require_shape(args[off + 3], DType::I32, {-1});
  auto gens = generation_view(gen_ptr, gen_len);
  auto last = gens[gens.size(0) - 1];
  if (poses) {
#ifdef __CUDACC__
    constexpr int limit = Derivative || std::is_same_v<Real, float> ? 128 : 64;
    check(
        poses > 0 && atoms_per_pose > 0 && atoms_per_pose <= limit
            && count == 1 + int64_t(poses) * atoms_per_pose
            && count <= INT32_MAX
            && gens.size(0) - 1 <= kinematics::detail::kMaxFusedGens
            && last.node_start <= args[off + 2].shape[0]
            && last.scan_start <= args[off + 3].shape[0],
        "invalid batched kinematic layout");
#else
    throw std::invalid_argument("batched kinematic scan requires CUDA");
#endif
  } else {
    check(
        last.node_start == args[off + 2].shape[0]
            && last.scan_start == args[off + 3].shape[0],
        "kinematic generation endpoints disagree with plan");
  }
  auto transforms = Derivative ? args[1] : out[0];
  require_shape(transforms, real, {count, 16});
  if constexpr (Derivative) {
    require_shape(args[0], real, {count, 3});
    require_shape(result, real, {count, 9});
  } else {
    require_shape(result, real, {count, 3});
  }
  require_aligned<Transform>(
      transforms.data, "kinematic transform buffer is misaligned");
  auto dofs = ref_view<Dofs, 1, D>(args[off]);
  auto tree = ref_view<KinForestParams<I>, 1, D>(args[off + 1]);
  auto nodes = ref_view<I, 1, D>(args[off + 2]);
  auto scans = ref_view<I, 1, D>(args[off + 3]);
  auto hts = ref_view<Transform, 1, D>(transforms);
  auto coord = ref_view<Coord, 1, D>(Derivative ? args[0] : result);
#ifdef __CUDACC__
  if (poses) {
    auto stream = detail::tu_cuda_stream();
    if constexpr (Derivative) {
      auto gd = ref_view<Dofs, 1, D>(result);
      kin_derivatives_batched_cuda_native<Real, I, double>(
          stream,
          poses,
          atoms_per_pose,
          coord,
          hts,
          dofs,
          nodes,
          scans,
          gens,
          tree,
          gd);
    } else {
      forward_kinematics_batched_cuda_native<Real, I>(
          stream,
          poses,
          atoms_per_pose,
          dofs,
          nodes,
          scans,
          gens,
          tree,
          hts,
          coord);
    }
    detail::check_cuda(cudaGetLastError());
    return;
  }
#else
  (void)atoms_per_pose;
#endif
  auto workspace = out[Derivative ? 0 : 1];
  Work work(count, gens, workspace.data);
  require_shape(workspace, DType::U8, {int64_t(work.storage.size_bytes())});
  if (workspace.size_bytes())
    require_aligned<typename Work::Sum>(
        workspace.data, "kinematic workspace is misaligned");
  if (!count) return;
  auto run_scan = [&](auto fwd, auto bwd) {
    if constexpr (Derivative) {
      auto f = contiguous_view<typename Work::Sum, 1, D>(work.forces, {count});
      auto out_dofs = ref_view<Dofs, 1, D>(result);
      bwd(coord, hts, dofs, nodes, scans, gens, tree, f, out_dofs);
    } else {
      fwd(dofs, nodes, scans, gens, tree, hts, coord);
    }
  };
#ifdef __CUDACC__
  if constexpr (D != Device::CUDA)
    throw std::runtime_error("CPU kinematic scan called from CUDA TU");
  else {
    auto s = detail::tu_cuda_stream();
    run_scan(
        [&](auto... x) { forward_kinematics_cuda_native<Real, I>(s, x...); },
        [&](auto... x) {
          kin_derivatives_cuda_native<Real, I, typename Work::SumReal>(s, x...);
        });
    detail::check_cuda(cudaGetLastError());
  }
#else
  if constexpr (D == Device::CUDA)
    throw std::runtime_error("CUDA kinematic scan compiled without CUDA");
  else
    run_scan(
        [](auto... x) { forward_kinematics_cpu_native<Real, I>(x...); },
        [](auto... x) { kin_derivatives_cpu_native<Real, I>(x...); });
#endif
}

template <Device D>
inline uint64_t kinematic_workspace_bytes(
    int64_t count,
    const int32_t* generations,
    int64_t generation_count,
    int bits,
    int derivative) {
  try {
    if (generation_count < 1 || generation_count > INT32_MAX / 2
        || (bits != 32 && bits != 64) || (derivative != 0 && derivative != 1))
      return UINT64_MAX;
    auto gens = generation_view(generations, size_t(generation_count) * 2);
    auto dt = bits == 32 ? DType::F32 : DType::F64;
    return dispatch_real_bool(dt, derivative != 0, [&](auto r, auto b) {
      using WS = KinematicWorkspace<D, decltype(r), decltype(b)::value>;
      return uint64_t(WS(count, gens).storage.size_bytes());
    });
  } catch (...) {
    return UINT64_MAX;
  }
}

struct InverseKinematicsKernel : KernelBase {
  static constexpr bool has_workspace = true;
  static constexpr uint8_t zero_mask(Device, DType) { return 0; }

  template <typename Real>
  static size_t workspace_bytes(int64_t count) {
    check(
        count >= 0 && count <= INT32_MAX, "kinematic node count exceeds int32");
    PackedWorkspace storage;
    storage.take<kinematics::KinTransform<Real>>(count);
    return storage.size_bytes();
  }

  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k) {
    using I = int32_t;
    using namespace kinematics;
    using Transform = KinTransform<Real>;
    check(
        k.a.size() == 6 && !k.gradient,
        "inverse kinematics expects coordinates and five forest arrays");
    auto dt = ElemSpec<Real>::dtype;
    require_shape(k.a[0], dt, {-1, 3});
    auto n = k.a[0].shape[0];
    Views<D> in{k.a};
    auto iv = [&](size_t j) { return in.template v<I, 1>(j, {n}); };
    auto a1 = iv(1), a2 = iv(2), a3 = iv(3), a4 = iv(4), a5 = iv(5);
    require_shape(k.energy, dt, {n, 9});
    k.prepare(workspace_bytes<Real>(n));
    require_aligned<Transform>(
        k.workspace->data, "kinematic transform workspace is misaligned");
    ContextManager ctx;
    auto coords = ref_view<KinCoord<Real>, 1, D>(k.a[0]);
    auto ws = contiguous_view<Transform, 1, D>(k.workspace->data, {n});
    auto dofs = ref_view<KinDofs<Real>, 1, D>(k.energy);
    inverse_kinematics_native<Ops, D, Real, I>(
        ctx, coords, a1, a2, a3, a4, a5, ws, dofs);
  }
};

// ---------------------------------------------------------------------------
// CUDA Dunbrack chi sampling (compiled only in CUDA TUs)
// ---------------------------------------------------------------------------
#ifdef __CUDACC__
template <typename T, size_t N, Device D>
struct SamplingExternalPack {};

template <typename T>
using ScanWS = score::common::SegmentedScanWorkspace<T, Device::CUDA>;

template <typename T>
inline TView<T, 1, Device::CUDA> cuda_vec1(T* ptr, int64_t n) {
  return contiguous_view<T, 1, Device::CUDA>(ptr, {n});
}

template <typename Real, size_t... K>
auto make_sampling_inputs(Views<Device::CUDA> in, std::index_sequence<K...>) {
  return pack::rotamer::dunbrack::
      DunbrackSamplingInputs<Real, int32_t, Device::CUDA>{in(K)...};
}

template <typename Real>
auto bind_sampling_inputs(TensorSpan a) {
  auto res = make_sampling_inputs<Real>(
      Views<Device::CUDA>{a}, std::make_index_sequence<27>{});
  auto n = res.nchi_for_buildable_restype.size(0);
  for (int64_t sz :
       {res.bubl_and_rottable_set_for_buildable_restype.size(0),
        res.prob_cumsum_limit_for_buildable_restype.size(0),
        res.chi_expansion_for_buildable_restype.size(0),
        res.non_dunbrack_expansion_for_buildable_restype.size(0),
        res.non_dunbrack_expansion_counts_for_buildable_restype.size(0)})
    check(sz == n, "sampling request extents differ");
  check(
      res.bubl_and_rottable_set_for_buildable_restype.size(1) == 2
          && res.ndihe_for_res.size(0) == res.dihedral_offset_for_res.size(0),
      "sampling request extents differ");
  return res;
}

template <typename Real>
struct SamplingWorkspace {
  PackedWorkspace storage;
  using I = int32_t;
  ScanWS<I> integer_scan;
  ScanWS<Real> real_scan;
  I *starts, *boundaries, *identities, *keep, *prefix;
  Real *probability, *probability_prefix;

  SamplingWorkspace(
      int64_t count, int64_t segments, bool emit, void* data = nullptr)
      : storage(data) {
    check(
        count >= 0 && segments >= 0 && count <= INT32_MAX
            && segments <= INT32_MAX,
        "sampling workspace extent exceeds int32");
    auto sizes = portable::scan_workspace_sizes<int>(
        count + std::max<int64_t>(segments, 1), 128, 2);
    auto take_scan = [&](auto tag) {
      using T = decltype(tag);
      return ScanWS<T>{
          cuda_vec1(storage.take<T>(sizes[1]), sizes[1]),
          cuda_vec1(storage.take<I>(sizes[1]), sizes[1]),
          cuda_vec1(storage.take<I>(sizes[2]), sizes[2])};
    };
    starts = storage.take<I>(1);
    boundaries = storage.take<I>(count);
    integer_scan = take_scan(I{});
    if (!emit) {
      identities = storage.take<I>(count);
      keep = storage.take<I>(count);
      prefix = storage.take<I>(count);
      probability = storage.take<Real>(count);
      probability_prefix = storage.take<Real>(count);
      real_scan = take_scan(Real{});
    }
  }
};

struct SamplingContext : ContextManager {
  cudaStream_t stream;
  int32_t* starts;
  ScanWS<int32_t> scan_workspace;
  template <typename Real>
  SamplingContext(cudaStream_t s, SamplingWorkspace<Real>& work)
      : stream(s), starts(work.starts), scan_workspace(work.integer_scan) {
    detail::check_cuda(cudaMemsetAsync(starts, 0, sizeof(int32_t), stream));
  }
};

template <Device D>
struct SamplingKernelOps : KernelOps<D> {
  template <portable::scan_type Scan, typename T, typename I, typename Op>
  static void segmented_scan_into(
      SamplingContext& ctx,
      T* src,
      I* starts,
      T* dst,
      int count,
      int segments,
      Op op,
      T id,
      score::common::SegmentedScanWorkspace<T, D> ws) {
    score::common::segmented_scan_into_cuda<Scan>(
        ctx.stream, src, starts, dst, count, segments, op, id, ws);
  }
  template <portable::scan_type Scan, typename Op>
  static void scan(
      SamplingContext& ctx, int32_t* src, int32_t* dst, int n, Op op) {
    static_assert(Scan == portable::scan_type::inclusive);
    segmented_scan_into<Scan>(
        ctx, src, ctx.starts, dst, n, 1, op, 0, ctx.scan_workspace);
  }
};

template <template <Device> class Ops, typename Real, bool Emit>
void execute_sampling(
    cudaStream_t stream, TensorSpan a, TensorSpan out, int64_t count) {
  using I = int32_t;
  constexpr auto D = Device::CUDA;
  using namespace pack::rotamer::dunbrack;
  using Sampler = NativeDunbrackChiSampler<
      Ops,
      D,
      Real,
      I,
      SamplingExternalPack,
      SamplingContext>;
  check(
      a.size() == (Emit ? 32 : 29) && out.size() == (Emit ? 3 : 5),
      "sampling operand/result count mismatch");
  auto in = bind_sampling_inputs<Real>(a);
  auto nr = in.nchi_for_buildable_restype.size(0);
  Views<D> pv{Emit ? a : out}, av{a}, ov{out};
  size_t off = Emit ? 27 : 0;
  typename Sampler::Plan plan{
      pv(off, {2 * in.ndihe_for_res.size(0)}),
      pv(off + 1, {nr}),
      pv(off + 2, {nr, -1}),
      pv(off + 3, {nr})};
  auto workspace = out[out.size() - 1];
  SamplingWorkspace<Real> work(count, nr, Emit, workspace.data);
  require_workspace(workspace, work.storage.size_bytes());
  auto one = [&](auto* p) { return cuda_vec1(p, count); };
  if constexpr (Emit) {
    auto offsets = av.template v<I, 1>(31, {nr});
    auto brt = ov.template v<I, 1>(0, {count});
    auto chi = ov.template v<Real, 2>(
        1, {count, plan.expansion_dim_prods_for_brt.size(1)});
    SamplingContext ctx(stream, work);
    Sampler::emit_samples(
        ctx, in, plan, offsets, brt, one(work.boundaries), chi);
  } else {
    typename Sampler::Scratch scratch{
        av(27, {nr}),
        av(28, {nr}),
        one(work.identities),
        one(work.boundaries),
        one(work.probability),
        one(work.probability_prefix),
        one(work.keep),
        one(work.prefix),
        work.real_scan,
        work.integer_scan};
    SamplingContext ctx(stream, work);
    Sampler::prepare_sampling_plan(ctx, in, plan, scratch);
  }
}
#endif

// ---------------------------------------------------------------------------
// B-spline fitting & host preparation helpers (CPU)
// ---------------------------------------------------------------------------
template <typename Real, size_t Rank>
void fit_spline(void* data, const int64_t* shape) {
  int64_t sizes[Rank];
  for (size_t i = 0; i < Rank; ++i) sizes[i] = shape[i];
  numeric::bspline::ndspline_coeffs<Rank, 3, Device::CPU, Real, int32_t>::
      computeCoeffs(contiguous_view<Real, Rank, Device::CPU>(data, sizes));
}

inline void fit_spline_table(
    void* data, DType dtype, int rank, const int64_t* shape) {
  check(
      data && shape && rank >= 2 && rank <= 4, "invalid spline buffer or rank");
  int64_t size = 1;
  for (int i = 0; i < rank; ++i) {
    check(
        shape[i] > 0 && shape[i] <= INT32_MAX / size,
        "spline extents must be positive and fit int32");
    size *= shape[i];
  }
  dispatch_real(dtype, [&](auto real) {
    using Real = decltype(real);
    if (rank == 2)
      fit_spline<Real, 2>(data, shape);
    else if (rank == 3)
      fit_spline<Real, 3>(data, shape);
    else
      fit_spline<Real, 4>(data, shape);
  });
}

struct HostArray {
  const void* data = nullptr;
  int64_t shape[5] = {};
  int32_t rank = 0;
  int32_t scalar_type = 0;  // 1:i32, 2:bool, 3:f32, 4:f64, 5:i64, 6:i8
};

template <typename T>
struct HostElement;
#define TMOL_HOST_ELEM(T, Code, Lanes, Scalar)                  \
  template <>                                                   \
  struct HostElement<T> {                                       \
    static constexpr int32_t scalar_type = Code, lanes = Lanes; \
    static constexpr bool is_scalar = Scalar;                   \
  }
TMOL_HOST_ELEM(int32_t, 1, 1, true);
TMOL_HOST_ELEM(bool, 2, 1, true);
TMOL_HOST_ELEM(float, 3, 1, true);
TMOL_HOST_ELEM(double, 4, 1, true);
TMOL_HOST_ELEM(int64_t, 5, 1, true);
TMOL_HOST_ELEM(UnresolvedAtomID<int32_t>, 1, 3, false);
#undef TMOL_HOST_ELEM
template <typename T, int N>
struct HostElement<Vec<T, N>> {
  static_assert(
      HostElement<T>::is_scalar && sizeof(Vec<T, N>) == N * sizeof(T));
  static constexpr int32_t scalar_type = HostElement<T>::scalar_type, lanes = N;
  static constexpr bool is_scalar = false;
};
template <typename T, int N, int Options, int MaxRows>
struct HostElement<Eigen::Matrix<T, N, 1, Options, MaxRows, 1>> {
  static_assert(
      HostElement<T>::is_scalar
      && sizeof(Eigen::Matrix<T, N, 1, Options, MaxRows, 1>) == N * sizeof(T));
  static constexpr int32_t scalar_type = HostElement<T>::scalar_type, lanes = N;
  static constexpr bool is_scalar = false;
};

inline size_t host_array_size(const HostArray& a) {
  check(
      a.rank >= 1 && a.rank <= 5 && a.scalar_type >= 1 && a.scalar_type <= 6,
      "invalid native host array rank or dtype");
  size_t count = 1;
  for (int i = 0; i < a.rank; ++i) {
    check(
        a.shape[i] >= 0 && a.shape[i] <= INT32_MAX
            && (!a.shape[i] || count <= INT32_MAX / size_t(a.shape[i])),
        "native host metadata exceeds int32 indexing");
    count *= a.shape[i];
  }
  check(!count || a.data, "native host array has no data");
  return count;
}

struct HostArguments {
  const HostArray* arrays;
  int64_t array_count;
  const int64_t* scalars;
  int64_t scalar_count;
  int64_t next_array = 0, next_scalar = 0;

  HostArguments(const HostArray* a, int64_t na, const int64_t* s, int64_t ns)
      : arrays(a), array_count(na), scalars(s), scalar_count(ns) {
    check(
        na >= 0 && ns >= 0 && (!na || a) && (!ns || s),
        "invalid native host argument list");
  }
  const HostArray& array() {
    check(next_array < array_count, "missing native host array argument");
    const auto& v = arrays[next_array++];
    host_array_size(v);
    return v;
  }
  int64_t scalar() {
    check(next_scalar < scalar_count, "missing native host scalar argument");
    return scalars[next_scalar++];
  }
  void finish() const {
    check(
        next_array == array_count && next_scalar == scalar_count,
        "extra native host arguments");
  }
};

template <typename T>
struct HostDecode;
template <>
struct HostDecode<int64_t> {
  static int64_t get(HostArguments& a) { return a.scalar(); }
};
template <>
struct HostDecode<bool> {
  static bool get(HostArguments& a) {
    auto v = a.scalar();
    check(v == 0 || v == 1, "native host boolean must be zero or one");
    return v;
  }
};
template <typename T, size_t N, Device D, PtrTag P>
struct HostDecode<TView<T, N, D, P>> {
  static_assert(D == Device::CPU);
  static TView<T, N, D, P> get(HostArguments& args) {
    using E = HostElement<T>;
    const auto& arr = args.array();
    constexpr int rank = N + (E::lanes > 1);
    bool bad_lanes = false;
    if constexpr (E::lanes > 1) bad_lanes = arr.shape[N] != E::lanes;
    check(
        arr.rank == rank && arr.scalar_type == E::scalar_type && !bad_lanes
            && reinterpret_cast<uintptr_t>(arr.data) % alignof(T) == 0,
        "native host array does not match its typed operand");
    int64_t sizes[N];
    for (size_t i = 0; i < N; ++i) sizes[i] = arr.shape[i];
    return contiguous_view<T, N, D>(const_cast<void*>(arr.data), sizes);
  }
};

struct OwnedHostArray {
  std::shared_ptr<void> owner;
  HostArray array;

  template <typename T, size_t N, Device D, PtrTag P>
  void describe(TView<T, N, D, P> view) {
    static_assert(D == Device::CPU);
    using E = HostElement<T>;
    static_assert(N + (E::lanes > 1) <= 5);
    array.rank = N + (E::lanes > 1);
    array.scalar_type = E::scalar_type;
    for (size_t i = 0; i < N; ++i) array.shape[i] = view.size(i);
    if constexpr (E::lanes > 1) array.shape[N] = E::lanes;
    array.data = view.data();
    if (host_array_size(array)) {
      int64_t stride = 1;
      for (size_t i = N; i-- > 0;) {
        check(
            view.size(i) <= 1 || view.stride(i) == stride,
            "native host output is not contiguous");
        stride *= view.size(i);
      }
    }
  }
  template <typename Pack>
  explicit OwnedHostArray(const Pack& pack) {
    auto retained = std::make_shared<Pack>(pack);
    describe(retained->view);
    owner = std::move(retained);
  }
};

struct HostResult {
  std::vector<OwnedHostArray> arrays;
  template <typename Pack>
  void capture(const Pack& p) {
    arrays.emplace_back(p);
  }
  template <typename... Packs>
  void capture(const std::tuple<Packs...>& packs) {
    std::apply([&](const auto&... p) { (capture(p), ...); }, packs);
  }
};

template <typename Result, typename Context, typename... Args>
void invoke_host(
    Result (*op)(Context&, Args...),
    Context& ctx,
    HostArguments& in,
    HostResult& out) {
  std::tuple<Args...> args{HostDecode<Args>::get(in)...};
  in.finish();
  out.capture(std::apply([&](auto... v) { return op(ctx, v...); }, args));
}

template <typename T>
using Host1D = OwnedHostTensor<T, 1, Device::CPU>;
template <typename T, size_t N = 1>
using CpuView = TView<T, N, Device::CPU>;

inline auto annealing_phase_seeds(ContextManager&, int64_t seed, int64_t call) {
  check(call >= 0, "annealing seed call must be nonnegative");
  auto res = Host1D<int64_t>::empty({3});
  for (uint64_t phase = 0; phase < 3; ++phase) {
    auto w =
        portable::Philox4x32_10(uint64_t(seed), phase, uint64_t(call)).next4();
    uint64_t bits = (uint64_t(w.x) << 32) | w.y;
    std::memcpy(&res.view[phase], &bits, sizeof(bits));
  }
  return res;
}

template <typename Real>
auto host_inverse_kinematics(
    ContextManager& ctx,
    CpuView<kinematics::KinCoord<Real>> coords,
    CpuView<int32_t> parent,
    CpuView<int32_t> fx,
    CpuView<int32_t> fy,
    CpuView<int32_t> fz,
    CpuView<int32_t> kinds) {
  using namespace kinematics;
  auto n = coords.size(0);
  for (auto idx : {parent, fx, fy, fz, kinds})
    check(idx.size(0) == n, "inverse forest and coordinate extents differ");
  for (int32_t i = 0; i < n; ++i) {
    for (auto idx : {parent, fx, fy, fz})
      check(idx[i] >= 0 && idx[i] < n, "inverse forest index is out of bounds");
    check(kinds[i] >= 0 && kinds[i] <= 2, "invalid inverse forest node type");
  }
  using T = KinTransform<Real>;
  using Dofs = KinDofs<Real>;
  auto scratch = Host1D<T>::full({n}, T::Zero());
  auto res = Host1D<Dofs>::full({n}, Dofs::Zero());
  inverse_kinematics_native<HostPoseOperations, Device::CPU, Real, int32_t>(
      ctx, coords, parent, fx, fy, fz, kinds, scratch.view, res.view);
  return res;
}

inline auto sampling_host_layout(
    ContextManager&,
    CpuView<int32_t, 2> types,
    CpuView<int64_t> lib_counts,
    CpuView<int32_t> chi_counts) {
  auto l = pack::rotamer::dunbrack::prepare_dunbrack_sampling_layout(
      types, lib_counts, chi_counts);
  auto dims = Host1D<int32_t>::empty({2});
  dims.view[0] = l.n_possible_rotamers;
  dims.view[1] = l.max_n_chi;
  return std::make_tuple(l.possible_counts, l.possible_offsets, dims);
}

inline auto sampling_host_offsets(
    ContextManager& ctx, CpuView<int32_t> counts, int64_t budget) {
  auto offsets = Host1D<int32_t>::empty({counts.size(0)});
  auto total = Host1D<int32_t>::empty({1});
  total.view[0] = pack::rotamer::dunbrack::HostDunbrackSampling<
      float>::checked_sample_offsets(ctx, counts, offsets.view, budget);
  return std::make_tuple(offsets, total);
}

}  // namespace tmol::kernels
