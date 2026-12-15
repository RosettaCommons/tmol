// Framework-free TensorRef runners for conformer DOFs, IO, Armijo, kinematics,
// Dunbrack sampling, B-spline fitting, and shared workspace size dispatch.
#pragma once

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
template <Device D, typename Real>
TView<Real, 2, D> bind_aliased_dofs(
    const KernelCtx& k, size_t count, int64_t width = 9) {
  check(
      k.a.size() == count && !k.gradient, "incorrect conformer DOF arguments");
  auto in0 = Views<D>{k.a}.template v<Real, 2>(0, {-1, width});
  require_shape(k.energy, ElemSpec<Real>::dtype, {in0.size(0), in0.size(1)});
  check(
      k.energy.data == k.a[0].data,
      "conformer kernel requires an aliased DOF result");
  return ref_view<Real, 2, D>(k.energy);
}

struct CopyConformerDofsKernel : KernelBase {
  static constexpr uint8_t zero_mask(Device, DType) { return 0; }
  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k, int64_t sampler) {
    using I = int32_t;
    auto out = bind_aliased_dofs<D, Real>(k, 10);
    Views<D> in{k.a};
    auto a1 = in.template v<Real, 2>(1, {-1, 9});
    auto a2 = in.template v<I, 1>(2, {-1});
    auto rows = a2.size(0);
    auto a6 = in.template v<I, 1>(6, {-1});
    auto types = a6.size(0);
    auto a7 = in.template v<I, 2>(7, {types, -1});
    auto a8 = in.template v<I, 4>(8, {-1, -1, types, a7.size(1)});
    check(
        sampler >= 0 && sampler < a8.size(0),
        "conformer sampler index out of range");
    pack::rotamer::MainchainDofCopy<TViewBinder<D>::template View, Real, I> c{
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
    pack::rotamer::launch_copy_mainchain_dofs<Ops, D, Real>(ctx, c);
  }
};

struct AssignConformerChiKernel : KernelBase {
  static constexpr uint8_t zero_mask(Device, DType) { return 0; }
  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k) {
    using I = int32_t;
    auto out = bind_aliased_dofs<D, Real>(k, 8);
    Views<D> in{k.a};
    auto a1 = in.template v<Real, 2>(1, {-1, -1});
    auto a2 = in.template v<I, 1>(2, {-1});
    auto a6 = in.template v<I, 2>(6, {-1, -1});
    pack::rotamer::ChiDofAssignment<TViewBinder<D>::template View, Real, I> c{
        a2,
        in(3, {a2.size(0)}),
        in(4, {a1.size(0)}),
        in(5, {a1.size(0), a1.size(1)}),
        a1,
        a6,
        in(7, {a6.size(0), a6.size(1)}),
        out};
    k.prepare();
    ContextManager ctx;
    pack::rotamer::launch_assign_chi_dofs<Ops, D, Real>(ctx, c);
  }
};

struct CopyConformerRowsKernel : KernelBase {
  static constexpr uint8_t zero_mask(Device, DType) { return 0; }
  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k, int64_t n_rows, int64_t root_shift) {
    using I = int32_t;
    auto out = bind_aliased_dofs<D, Real>(k, 5, -1);
    Views<D> in{k.a};
    auto a2 = in.template v<I, 1>(2, {-1});
    auto n = a2.size(0);
    check(
        root_shift >= 0 && root_shift <= 1 && (n_rows <= 0 || n > 0),
        "invalid conformer row-copy layout");
    pack::rotamer::ConformerRowCopy<TViewBinder<D>::template View, Real, I> c{
        a2, in(3, {n}), in(4, {n + 1}), in(1, {-1, out.size(1)}), out};
    k.prepare();
    ContextManager ctx;
    pack::rotamer::launch_copy_conformer_rows<Ops, D>(
        ctx, c, n_rows, int(root_shift));
  }
};

struct CorrectConformerChiKernel : KernelBase {
  static constexpr uint8_t zero_mask(Device, DType) { return 0; }
  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k) {
    using I = int32_t;
    auto out = bind_aliased_dofs<D, Real>(k, 9);
    Views<D> in{k.a};
    auto a1 = in.template v<Real, 2>(1, {-1, -1});
    auto a3 = in.template v<I, 1>(3, {-1});
    auto a7 = in.template v<I, 3>(7, {-1, -1, 4});
    pack::rotamer::ChiDofCorrection<TViewBinder<D>::template View, Real, I> c{
        a3,
        in(4, {a3.size(0)}),
        in(5, {a1.size(0)}),
        in(6, {a1.size(0), a1.size(1)}),
        a1,
        in(2, {-1, 3}),
        a7,
        in(8, {a7.size(0), a7.size(1)}),
        out};
    k.prepare();
    ContextManager ctx;
    pack::rotamer::launch_correct_chi_dofs<Ops, D, Real>(ctx, c);
  }
};

// ---------------------------------------------------------------------------
// IO stages (leaf atoms, histidine tautomerization, hydrogen completion)
// ---------------------------------------------------------------------------
struct LeafAtomStage : StageBase {
  template <template <Device> class Ops, Device D, typename Real, bool Bwd>
  static void run_typed(const StageCtx& s) {
    using I = int32_t;
    using V = Vec<Real, 3>;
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
    bool const has_selection = s.a.size() == 14 + Bwd;
    io::details::compiled::LeafAtomContext<Real, I, D> c{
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
        has_selection ? in.template v<V, 2>(13, {poses, atoms})
                      : TView<V, 2, D>{}};
    auto src = Bwd ? in.template v<V, 2>(s.a.size() - 1, {poses, atoms}) : a0;
    auto dst = out.template v<V, 2>(0, {poses, atoms});
    s.clear();
    ContextManager mgr;
    io::details::compiled::launch_pose_leaf_atoms<Bwd, Ops, D, Real, I>(
        mgr, c, src, dst);
  }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s) {
    check(
        (s.op == 0 || s.op == 1)
            && (s.a.size() == 13 + s.op || s.a.size() == 14 + s.op)
            && s.out.size() == 1,
        "invalid leaf atom execution stage");
    dispatch_real_bool(
        require_real(s.a[0]), s.op != 0, [&](auto real, auto backward) {
          run_typed<Ops, D, decltype(real), decltype(backward)::value>(s);
        });
  }
};

struct HistidineStage : StageBase {
  static int fill(int64_t, size_t idx, bool) { return idx == 2 ? 0 : -1; }
  template <template <Device> class Ops, Device D, typename Real>
  static void run_typed(const StageCtx& s) {
    using I = int32_t;
    Views<D> in{s.a}, out{s.out};
    auto a0 = in.template v<Vec<Real, 3>, 3>(0, {-1, -1, -1});
    auto p = a0.size(0), r = a0.size(1), n = a0.size(2);
    auto src = in.template v<I, 2>(2, {p, r});
    auto a3 = in.template v<int64_t, 1>(3, {-1});
    auto a6 = in.template v<
        io::details::compiled::HisAtomIndsInCanonicalOrdering<I>,
        1>(6, {-1});
    check(a6.size(0) >= 1, "histidine atom table cannot be empty");
    io::details::compiled::HisTautContext<Real, I, D> c{
        a0,
        in(1, {p, r}),
        out(0, {p, r}),
        a3,
        in(4, {a3.size(0)}),
        in(5, {p, r, n}),
        a6,
        out(1, {p, r, n}),
        out(2, {p, r})};
    int rows = score::common::checked_dispatch_product(p, r, "histidine rows");
    int atoms =
        score::common::checked_dispatch_product(rows, n, "histidine remapping");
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
    io::details::compiled::launch_resolve_his_taut<Ops, D, Real, I>(mgr, c);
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
  template <int Mode, template <Device> class Ops, Device D, typename Real>
  static void launch_mode(const StageCtx& s) {
    using I = int32_t;
    using V = Vec<Real, 3>;
    using namespace io::details::compiled;
    Views<D> in{s.a}, out{s.out};
    ContextManager mgr;
    if constexpr (Mode == 3) {
      double tol = bitcast_double(s.extent);
      check(
          std::isfinite(tol) && tol >= 0,
          "invalid hydrogen parent distance tolerance");
      auto a0 = in.template v<V, 3>(0, {-1, -1, -1});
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
      launch_hydrogen_input<Ops, D>(mgr, c);
    } else {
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
      launch_hydrogen_completion<Mode, Ops, D>(
          mgr, c, weights, dir, ddir, o0, dout, wout);
    }
  }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s) {
    constexpr size_t nin[] = {13, 14, 16, 5}, nout[] = {1, 2, 3, 1};
    check(
        s.op >= 0 && s.op <= 3 && s.a.size() == nin[s.op]
            && s.out.size() == nout[s.op],
        "invalid hydrogen execution stage");
    dispatch_real(require_real(s.a[0]), [&](auto real) {
      using Real = decltype(real);
      switch (s.op) {
        case 0:
          launch_mode<0, Ops, D, Real>(s);
          break;
        case 1:
          launch_mode<1, Ops, D, Real>(s);
          break;
        case 2:
          launch_mode<2, Ops, D, Real>(s);
          break;
        case 3:
          launch_mode<3, Ops, D, Real>(s);
          break;
      }
    });
  }
};

// ---------------------------------------------------------------------------
// Armijo segmented line-search stage
// ---------------------------------------------------------------------------
struct ArmijoStage : StageBase {
  static int fill(int64_t, size_t, bool) { return -1; }
  template <template <Device> class Ops, Device D, typename Real, typename Int>
  static void run_typed(const StageCtx& s, double first, double second) {
    using namespace tmol::optimization;
    auto rd = ElemSpec<Real>::dtype, id = ElemSpec<Int>::dtype,
         bd = DType::Bool;
    auto n = s.a[1].shape[0];
    auto iv = [&](const TensorRef& b) {
      require_shape(b, id, {n});
      return ref_view<Int, 1, D>(b);
    };
    auto rv = [&](const TensorRef& b) {
      require_shape(b, rd, {n});
      return ref_view<Real, 1, D>(b);
    };
    auto bv = [&](const TensorRef& b) {
      require_shape(b, bd, {n});
      return ref_view<bool, 1, D>(b);
    };
    ContextManager ctx;
    switch (s.op) {
      case 0: {
        auto a0 = bv(s.a[0]), o0_ok = a0;
        auto a1 = rv(s.a[1]), o0 = rv(s.out[0]);
        (void)o0_ok;
        s.clear();
        launch_armijo_start<Ops, D, Real>(ctx, a0, a1, o0);
        break;
      }
      case 1: {
        auto a0 = bv(s.a[0]);
        auto a1 = rv(s.a[1]), a2 = rv(s.a[2]), a3 = rv(s.a[3]), a4 = rv(s.a[4]);
        auto o0 = rv(s.out[0]), o1 = rv(s.out[1]);
        auto o2 = iv(s.out[2]);
        auto o3 = bv(s.out[3]);
        s.clear();
        launch_armijo_classify<Ops, D, Real>(
            ctx, a0, a1, a2, a3, a4, Real(first), Real(second), o0, o1, o2, o3);
        break;
      }
      case 2: {
        auto a0 = iv(s.a[0]);
        auto a1 = rv(s.a[1]), a2 = rv(s.a[2]), o0 = rv(s.out[0]);
        s.clear();
        launch_armijo_trial<Ops, D, Real>(ctx, a0, a1, a2, Real(first), o0);
        break;
      }
      case 3: {
        auto a0 = iv(s.a[0]);
        auto a1 = rv(s.a[1]), a2 = rv(s.a[2]), a3 = rv(s.a[3]), a4 = rv(s.a[4]),
             a5 = rv(s.a[5]), a6 = rv(s.a[6]), a7 = rv(s.a[7]);
        auto o0 = rv(s.out[0]), o1 = rv(s.out[1]);
        auto o2 = iv(s.out[2]);
        auto o3 = bv(s.out[3]), o4 = bv(s.out[4]);
        s.clear();
        launch_armijo_update<Ops, D, Real>(
            ctx,
            a0,
            a1,
            a2,
            a3,
            a4,
            a5,
            a6,
            a7,
            Real(first),
            Real(second),
            o0,
            o1,
            o2,
            o3,
            o4);
        break;
      }
      case 4: {
        auto a0 = iv(s.a[0]);
        auto a1 = rv(s.a[1]), a2 = rv(s.a[2]), a3 = rv(s.a[3]);
        auto a4 = bv(s.a[4]);
        auto o0 = rv(s.out[0]);
        auto o1 = bv(s.out[1]);
        s.clear();
        launch_armijo_finalize<Ops, D, Real>(
            ctx, a0, a1, a2, a3, a4, Real(first), o0, o1);
        break;
      }
    }
  }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double first, double second) {
    constexpr size_t nin[] = {2, 5, 3, 8, 5}, nout[] = {1, 4, 1, 5, 2};
    check(
        s.op >= 0 && s.op < 5 && s.a.size() == nin[s.op]
            && s.out.size() == nout[s.op] && s.extent == 0 && s.width == 0
            && std::isfinite(first) && std::isfinite(second),
        "invalid Armijo transition operands");
    auto real = require_real(s.a[1], "Armijo transition requires float32/64");
    auto itype = s.op == 1   ? s.out[2].dtype
                 : s.op >= 2 ? s.a[0].dtype
                             : DType::I32;
    check(
        itype == DType::I32 || itype == DType::I64,
        "Armijo status requires int32/64");
    require_shape(s.a[1], real, {-1});
    dispatch_real_bool(real, itype == DType::I64, [&](auto rtag, auto wide) {
      using Real = decltype(rtag);
      using Int = std::conditional_t<decltype(wide)::value, int64_t, int32_t>;
      run_typed<Ops, D, Real, Int>(s, first, second);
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
  using SumReal =
      std::conditional_t<(D == Device::CUDA && Derivative), double, Real>;
  using Sum = Eigen::Matrix<SumReal, 6, 1>;
  using ScanValue =
      std::conditional_t<Derivative, Sum, kinematics::KinTransform<Real>>;
  PackedWorkspace storage;
  Sum* forces = nullptr;
  ScanValue *carryout = nullptr, *scan = nullptr;
  int32_t *codes = nullptr, *lbs = nullptr;
  int32_t scan_count = 0, carry_count = 0, lbs_count = 0;
  KinematicWorkspace(int64_t nodes, HostGenerations gens, void* data = nullptr)
      : storage(data) {
    check(
        nodes >= 0 && nodes <= INT32_MAX, "kinematic node count exceeds int32");
    if constexpr (Derivative) forces = storage.take<Sum>(nodes);
#ifdef __CUDACC__
    if constexpr (D == Device::CUDA) {
      auto sizes = kinematics::getScanBufferSize<int32_t>(
          gens, Derivative ? 256 : 128, Derivative ? 3 : 2);
      scan_count = mgpu::get<0>(sizes);
      carry_count = mgpu::get<1>(sizes);
      lbs_count = mgpu::get<2>(sizes);
      carryout = storage.take<ScanValue>(carry_count);
      codes = storage.take<int32_t>(carry_count);
      lbs = storage.take<int32_t>(lbs_count);
      scan = storage.take<ScanValue>(scan_count);
    }
#else
    (void)gens;
#endif
  }
};

template <Device D, typename Real, bool Derivative>
void execute_kinematic_scan(
    TensorSpan args,
    TensorRef result,
    TensorSpan out,
    const int32_t* gen_ptr,
    size_t gen_len) {
  using I = int32_t;
  using Transform = kinematics::KinTransform<Real>;
  using Dofs = kinematics::KinDofs<Real>;
  using Coord = kinematics::KinCoord<Real>;
  using Forest = kinematics::KinForestParams<I>;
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
  check(
      last.node_start == args[off + 2].shape[0]
          && last.scan_start == args[off + 3].shape[0],
      "kinematic generation endpoints disagree with plan");
  auto workspace = out[Derivative ? 0 : 1];
  Work work(count, gens, workspace.data);
  require_shape(workspace, DType::U8, {int64_t(work.storage.size_bytes())});
  check(
      !workspace.size_bytes()
          || reinterpret_cast<uintptr_t>(workspace.data)
                     % alignof(typename Work::ScanValue)
                 == 0,
      "kinematic workspace is misaligned");
  auto transforms = Derivative ? args[1] : out[0];
  require_shape(transforms, real, {count, 16});
  if constexpr (Derivative) {
    require_shape(args[0], real, {count, 3});
    require_shape(result, real, {count, 9});
  } else {
    require_shape(result, real, {count, 3});
  }
  if (!count) return;
  check(
      reinterpret_cast<uintptr_t>(transforms.data) % alignof(Transform) == 0,
      "kinematic transform buffer is misaligned");
  auto dofs = ref_view<Dofs, 1, D>(args[off]);
  auto tree = ref_view<Forest, 1, D>(args[off + 1]);
  auto nodes = ref_view<I, 1, D>(args[off + 2]);
  auto scans = ref_view<I, 1, D>(args[off + 3]);
  auto hts = ref_view<Transform, 1, D>(transforms);
  if constexpr (D == Device::CUDA) {
#ifdef __CUDACC__
    detail::KernelMgpuContext stream(detail::tu_cuda_stream());
    auto carryout = contiguous_view<typename Work::ScanValue, 1, D>(
        work.carryout, {work.carry_count});
    auto codes = contiguous_view<I, 1, D>(work.codes, {work.carry_count});
    auto lbs = contiguous_view<I, 1, D>(work.lbs, {work.lbs_count});
    auto scan = contiguous_view<typename Work::ScanValue, 1, D>(
        work.scan, {work.scan_count});
    if constexpr (Derivative) {
      auto forces =
          contiguous_view<typename Work::Sum, 1, D>(work.forces, {count});
      auto dx = ref_view<Coord, 1, D>(args[0]);
      auto ddofs = ref_view<Dofs, 1, D>(result);
      kinematics::kin_derivatives_cuda_native<Real, I, typename Work::SumReal>(
          stream,
          dx,
          hts,
          dofs,
          nodes,
          scans,
          gens,
          tree,
          forces,
          ddofs,
          carryout,
          codes,
          lbs,
          scan);
    } else {
      auto xyz = ref_view<Coord, 1, D>(result);
      kinematics::forward_kinematics_cuda_native<Real, I>(
          stream,
          dofs,
          nodes,
          scans,
          gens,
          tree,
          hts,
          xyz,
          carryout,
          codes,
          lbs,
          scan);
    }
    detail::check_cuda(cudaGetLastError());
#else
    throw std::runtime_error("CUDA kinematic scan compiled without CUDA");
#endif
  } else {
#ifndef __CUDACC__
    if constexpr (Derivative) {
      auto forces =
          contiguous_view<typename Work::Sum, 1, D>(work.forces, {count});
      auto dx = ref_view<Coord, 1, D>(args[0]);
      auto ddofs = ref_view<Dofs, 1, D>(result);
      kinematics::kin_derivatives_cpu_native<Real, I>(
          dx, hts, dofs, nodes, scans, gens, tree, forces, ddofs);
    } else {
      auto xyz = ref_view<Coord, 1, D>(result);
      kinematics::forward_kinematics_cpu_native<Real, I>(
          dofs, nodes, scans, gens, tree, hts, xyz);
    }
#else
    throw std::runtime_error("CPU kinematic scan called from CUDA TU");
#endif
  }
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
    return dispatch_real_bool(
        bits == 32 ? DType::F32 : DType::F64,
        derivative != 0,
        [&](auto real, auto deriv) -> uint64_t {
          return KinematicWorkspace<D, decltype(real), decltype(deriv)::value>(
                     count, gens)
              .storage.size_bytes();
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
    using Transform = kinematics::KinTransform<Real>;
    check(
        k.a.size() == 6 && !k.gradient,
        "inverse kinematics expects coordinates and five forest arrays");
    auto dt = ElemSpec<Real>::dtype;
    require_shape(k.a[0], dt, {-1, 3});
    auto count = k.a[0].shape[0];
    Views<D> in{k.a};
    auto a1 = in.template v<I, 1>(1, {count});
    auto a2 = in.template v<I, 1>(2, {count});
    auto a3 = in.template v<I, 1>(3, {count});
    auto a4 = in.template v<I, 1>(4, {count});
    auto a5 = in.template v<I, 1>(5, {count});
    require_shape(k.energy, dt, {count, 9});
    k.prepare(workspace_bytes<Real>(count));
    check(
        reinterpret_cast<uintptr_t>(k.workspace->data) % alignof(Transform)
            == 0,
        "kinematic transform workspace is misaligned");
    ContextManager ctx;
    kinematics::inverse_kinematics_native<Ops, D, Real, I>(
        ctx,
        ref_view<kinematics::KinCoord<Real>, 1, D>(k.a[0]),
        a1,
        a2,
        a3,
        a4,
        a5,
        contiguous_view<Transform, 1, D>(k.workspace->data, {count}),
        ref_view<kinematics::KinDofs<Real>, 1, D>(k.energy));
  }
};

// ---------------------------------------------------------------------------
// CUDA Dunbrack chi sampling (compiled only in CUDA TUs)
// ---------------------------------------------------------------------------
#ifdef __CUDACC__
template <typename T, size_t N, Device D>
struct SamplingExternalPack {};

template <typename Real>
auto bind_sampling_inputs(TensorSpan a) {
  Views<Device::CUDA> in{a};
  pack::rotamer::dunbrack::DunbrackSamplingInputs<Real, int32_t, Device::CUDA>
      res{in(0),  in(1),  in(2),  in(3),  in(4),  in(5),  in(6),
          in(7),  in(8),  in(9),  in(10), in(11), in(12), in(13),
          in(14), in(15), in(16), in(17), in(18), in(19), in(20),
          in(21), in(22), in(23), in(24), in(25), in(26)};
  auto count = res.nchi_for_buildable_restype.size(0);
  check(
      res.bubl_and_rottable_set_for_buildable_restype.size(0) == count
          && res.bubl_and_rottable_set_for_buildable_restype.size(1) == 2
          && res.prob_cumsum_limit_for_buildable_restype.size(0) == count
          && res.chi_expansion_for_buildable_restype.size(0) == count
          && res.non_dunbrack_expansion_for_buildable_restype.size(0) == count
          && res.non_dunbrack_expansion_counts_for_buildable_restype.size(0)
                 == count
          && res.ndihe_for_res.size(0) == res.dihedral_offset_for_res.size(0),
      "sampling request extents differ");
  return res;
}

template <typename Real>
struct SamplingWorkspace {
  PackedWorkspace storage;
  using I = int32_t;
  score::common::SegmentedScanWorkspace<I, Device::CUDA> integer_scan;
  score::common::SegmentedScanWorkspace<Real, Device::CUDA> real_scan;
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
    auto one = [&](auto* ptr, int n) {
      return contiguous_view<
          std::remove_pointer_t<decltype(ptr)>,
          1,
          Device::CUDA>(ptr, {n});
    };
    starts = storage.take<I>(1);
    boundaries = storage.take<I>(count);
    integer_scan = {
        one(storage.take<I>(sizes[1]), sizes[1]),
        one(storage.take<I>(sizes[1]), sizes[1]),
        one(storage.take<I>(sizes[2]), sizes[2])};
    if (!emit) {
      identities = storage.take<I>(count);
      keep = storage.take<I>(count);
      prefix = storage.take<I>(count);
      probability = storage.take<Real>(count);
      probability_prefix = storage.take<Real>(count);
      real_scan = {
          one(storage.take<Real>(sizes[1]), sizes[1]),
          one(storage.take<I>(sizes[1]), sizes[1]),
          one(storage.take<I>(sizes[2]), sizes[2])};
    }
  }
};

struct SamplingContext : ContextManager {
  detail::KernelMgpuContext execution;
  int32_t* starts;
  score::common::SegmentedScanWorkspace<int32_t, Device::CUDA> scan_workspace;
  template <typename Real>
  SamplingContext(cudaStream_t stream, SamplingWorkspace<Real>& work)
      : execution(stream),
        starts(work.starts),
        scan_workspace(work.integer_scan) {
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
        ctx.execution, src, starts, dst, count, segments, op, id, ws);
  }
  template <portable::scan_type Scan, typename Op>
  static void scan(
      SamplingContext& ctx, int32_t* src, int32_t* dst, int count, Op op) {
    static_assert(Scan == portable::scan_type::inclusive);
    segmented_scan_into<Scan>(
        ctx,
        src,
        ctx.starts,
        dst,
        count,
        1,
        op,
        int32_t(0),
        ctx.scan_workspace);
  }
};

template <template <Device> class Ops, typename Real, bool Emit>
void execute_sampling(
    cudaStream_t stream, TensorSpan a, TensorSpan out, int64_t count) {
  using I = int32_t;
  constexpr auto D = Device::CUDA;
  using Sampler = pack::rotamer::dunbrack::NativeDunbrackChiSampler<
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
  auto one = [&](auto* p) {
    return contiguous_view<std::remove_pointer_t<decltype(p)>, 1, D>(
        p, {count});
  };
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

struct HostArray {
  const void* data = nullptr;
  int64_t shape[5] = {};
  int32_t rank = 0;
  int32_t scalar_type = 0;  // 1:i32, 2:bool, 3:f32, 4:f64, 5:i64
};

template <typename T>
struct HostElement;
#define TMOL_HOST_ELEM(T, Code, Lanes)                          \
  template <>                                                   \
  struct HostElement<T> {                                       \
    static constexpr int32_t scalar_type = Code, lanes = Lanes; \
  }
TMOL_HOST_ELEM(int32_t, 1, 1);
TMOL_HOST_ELEM(bool, 2, 1);
TMOL_HOST_ELEM(float, 3, 1);
TMOL_HOST_ELEM(double, 4, 1);
TMOL_HOST_ELEM(int64_t, 5, 1);
TMOL_HOST_ELEM(UnresolvedAtomID<int32_t>, 1, 3);
#undef TMOL_HOST_ELEM
template <typename T, int N>
struct HostElement<Vec<T, N>> {
  static_assert(sizeof(Vec<T, N>) == N * sizeof(T));
  static constexpr int32_t scalar_type = HostElement<T>::scalar_type, lanes = N;
};
template <typename T, int N, int Options, int MaxRows>
struct HostElement<Eigen::Matrix<T, N, 1, Options, MaxRows, 1>> {
  static_assert(
      sizeof(Eigen::Matrix<T, N, 1, Options, MaxRows, 1>) == N * sizeof(T));
  static constexpr int32_t scalar_type = HostElement<T>::scalar_type, lanes = N;
};

inline size_t host_array_size(const HostArray& a) {
  check(
      a.rank >= 1 && a.rank <= 5 && a.scalar_type >= 1 && a.scalar_type <= 5,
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

inline auto annealing_phase_seeds(ContextManager&, int64_t seed, int64_t call) {
  check(call >= 0, "annealing seed call must be nonnegative");
  auto res = OwnedHostTensor<int64_t, 1, Device::CPU>::empty({3});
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
    TView<kinematics::KinCoord<Real>, 1, Device::CPU> coords,
    TView<int32_t, 1, Device::CPU> parent,
    TView<int32_t, 1, Device::CPU> fx,
    TView<int32_t, 1, Device::CPU> fy,
    TView<int32_t, 1, Device::CPU> fz,
    TView<int32_t, 1, Device::CPU> kinds) {
  auto n = coords.size(0);
  for (auto idx : {parent, fx, fy, fz, kinds})
    check(idx.size(0) == n, "inverse forest and coordinate extents differ");
  for (int32_t i = 0; i < n; ++i) {
    for (auto idx : {parent, fx, fy, fz})
      check(idx[i] >= 0 && idx[i] < n, "inverse forest index is out of bounds");
    check(kinds[i] >= 0 && kinds[i] <= 2, "invalid inverse forest node type");
  }
  using T = kinematics::KinTransform<Real>;
  using Dofs = kinematics::KinDofs<Real>;
  auto scratch = OwnedHostTensor<T, 1, Device::CPU>::full({n}, T::Zero());
  auto res = OwnedHostTensor<Dofs, 1, Device::CPU>::full({n}, Dofs::Zero());
  kinematics::inverse_kinematics_native<
      kinematics::HostPoseOperations,
      Device::CPU,
      Real,
      int32_t>(ctx, coords, parent, fx, fy, fz, kinds, scratch.view, res.view);
  return res;
}

inline auto sampling_host_layout(
    ContextManager&,
    TView<int32_t, 2, Device::CPU> types,
    TView<int64_t, 1, Device::CPU> lib_counts,
    TView<int32_t, 1, Device::CPU> chi_counts) {
  auto l = pack::rotamer::dunbrack::prepare_dunbrack_sampling_layout(
      types, lib_counts, chi_counts);
  auto dims = OwnedHostTensor<int32_t, 1, Device::CPU>::empty({2});
  dims.view[0] = l.n_possible_rotamers;
  dims.view[1] = l.max_n_chi;
  return std::make_tuple(l.possible_counts, l.possible_offsets, dims);
}

inline auto sampling_host_offsets(
    ContextManager& ctx,
    TView<int32_t, 1, Device::CPU> counts,
    int64_t budget) {
  auto offsets =
      OwnedHostTensor<int32_t, 1, Device::CPU>::empty({counts.size(0)});
  auto total = OwnedHostTensor<int32_t, 1, Device::CPU>::empty({1});
  total.view[0] = pack::rotamer::dunbrack::HostDunbrackSampling<
      float>::checked_sample_offsets(ctx, counts, offsets.view, budget);
  return std::make_tuple(offsets, total);
}

}  // namespace tmol::kernels
