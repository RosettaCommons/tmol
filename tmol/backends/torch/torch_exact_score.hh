#pragma once
// Exact-math Torch score dispatch (bonded, backbone, Dunbrack, disulfide,
// NA torsion, torsion angle, and constraint expansion).

#include <tmol/native_scores.hh>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <tuple>
#include <type_traits>
#include <vector>

#include <tmol/backends/torch/torch_exact_common.hh>
#include <tmol/kernels/rotamer_candidates.hh>
#include <tmol/kernels/score_bonded.hh>
#include <tmol/kernels/stage_adapter.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/pose_energy_accumulation.hh>

namespace tmol::torch_bridge {

namespace detail {
using TVec = std::vector<Tensor>;

template <Device D, typename Real>
using ExactGradReal = std::conditional_t<
    D == Device::CUDA && std::is_same_v<Real, float>,
    double,
    Real>;

// Leave sparse-only expanded views unmaterialized for whole-pose calls.
inline const TVec& exact_pose_args(
    const Tensor& coords, const TVec& args, TVec& storage) {
  TORCH_CHECK(args.size() >= 11, "missing scoring topology");
  for (size_t i = 0; i < args.size(); ++i) {
    const auto& arg = args[i];
    TORCH_CHECK(
        arg.device() == coords.device(), "score operands must share a device");
    if (i != 0 && i != 2 && i != 3 && i < 11) continue;
    if (arg.defined() && !arg.is_contiguous()) {
      if (storage.empty()) storage = args;
      storage[i] = arg.contiguous();
    }
  }
  return storage.empty() ? args : storage;
}

template <Device D, typename Int>
void fill_dunbrack_topology(
    ContextManager& mgr,
    TView<Int, 1, D> pr,
    TView<Int, 1, D> bt,
    TView<Int, 2, D> disp) {
  int const n = score::common::checked_dispatch_size(
      pr.size(0), "fill_dunbrack_topology");
  TORCH_CHECK(
      bt.size(0) == n && disp.size(0) == 3 && disp.size(1) == n,
      "dunbrack topology tensor lengths must match n_rots");
  LAUNCH_BOX_128;
  KernelOps<D>::template forall<launch_t>(mgr, n, [=] TMOL_DEVICE_FUNC(int r) {
    if (bt[r] < 0) return;
    disp[0][r] = pr[r];
    disp[1][r] = r;
    disp[2][r] = r;
  });
}

// Borrow contiguous table payloads and reuse shared kernel shape checks.
template <Device D, size_t Count, typename Bind>
auto term_views(const TVec& args, size_t start, Bind bind) {
  TORCH_CHECK(args.size() >= start + Count, "missing score term tables");
  std::array<TensorRef, Count> refs;
  for (size_t i = 0; i < Count; ++i) refs[i] = to_ref(args[start + i]);
  kernels::Views<D> in{{refs.data(), Count}};
  auto conns = in.template v<Vec<int32_t, 2>, 3>(0, {-1, -1, -1});
  return std::tuple_cat(
      std::make_tuple(conns), bind(in.tail(1), conns.size(2)));
}

template <Device D, typename Real, bool Dunbrack>
auto downstream_views(const TVec& a, size_t start) {
  return term_views<D, Dunbrack ? 32 : 12>(a, start, [](auto in, auto p) {
    auto d = kernels::detail::atom_downstream(in, p);
    if constexpr (Dunbrack)
      return kernels::bind_dunbrack_tables<D, Real, int64_t>(in.tail(1), d);
    else
      return std::make_tuple(
          kernels::bind_backbone_tables<D, Real>(in.tail(1), d));
  });
}

template <class Term, Device D, typename Real>
auto exact_views(const TVec& a, size_t start) {
  return term_views<D, Term::tables + 1>(a, start, [](auto in, auto p) {
    return std::make_tuple(Term::template bind<D, Real>(in, p));
  });
}

inline void check_same(const Tensor& t, const Tensor& ref, const char* what) {
  TORCH_CHECK(t.device() == ref.device(), what, " device mismatch");
  TORCH_CHECK(t.scalar_type() == ref.scalar_type(), what, " dtype mismatch");
}

template <class BB, class BD, class DN, class CN>
auto dispatch_exact(
    int64_t id, BB backbone_torsion, BD bonded, DN dunbrack, CN connection) {
  switch (id) {
#define TMOL_TORSION(name, type, id, family, ...) \
  case id:                                        \
    return family();
    TMOL_TORSION_SCORES(TMOL_TORSION)
#undef TMOL_TORSION
#define TMOL_BONDED(name, type, id) \
  case id:                          \
    return bonded(kernels::type{});
    TMOL_BONDED_SCORES(TMOL_BONDED)
#undef TMOL_BONDED
#define TMOL_CONNECTION(name, type, id, pose) \
  case id:                                    \
    return connection(kernels::type{});
    TMOL_CONNECTION_SCORES(TMOL_CONNECTION)
#undef TMOL_CONNECTION
    default:
      TORCH_CHECK(false, "unknown exact score op_id");
  }
}

template <class Term, Device D, typename Real, class Tables>
void build_conn_topology(
    ContextManager& mgr,
    const kernels::ConnPrefix<D, Real>& c,
    const Tables& t,
    int64_t nr,
    TPack<int32_t, 2, D>& disp,
    TPack<int32_t, 2, D>& meta) {
  using score::common::checked_dispatch_product;
  using score::common::checked_dispatch_size;
  auto cnt = TPack<int64_t, 1, D>::zeros({nr});
  Term::template topology<false, KernelOps>(mgr, c, t, cnt.view);
  auto max_op = portable::maximum_t<int64_t>();
  int mx = nr ? checked_dispatch_size(
                    KernelOps<D>::reduce(mgr, cnt.view.data(), int(nr), max_op),
                    "connection per-rot")
              : 0;
  int cand = checked_dispatch_product(nr, mx, "connection candidates");
  auto off = TPack<int64_t, 1, D>::zeros({nr});
  int tot = mx ? kernels::scan_counts(
                     mgr, cnt.view, off.view, int(nr), "connection output")
               : 0;
  disp = TPack<int32_t, 2, D>::zeros({3, tot});
  meta = TPack<int32_t, 2, D>::zeros({Term::identities, tot});
  auto &cv = cnt.view, &ov = off.view;
  auto &dv = disp.view, &mv = meta.view;
  Term::template topology<true, KernelOps>(mgr, c, t, cv, ov, dv, mv, mx, cand);
}
}  // namespace detail

template <bool Backward, Device D, typename Real, typename EnergyReal = Real>
auto exact_pose_typed(
    int64_t op_id,
    const Tensor& x,
    const detail::TVec& args,
    bool bp,
    bool d,
    const Tensor& dTdV_in = {}) {
  using I = int32_t;
  using GradReal = detail::ExactGradReal<D, Real>;
  Tensor coords = ensure_contig(x);
  detail::TVec storage;
  const auto& a = detail::exact_pose_args(x, args, storage);
  auto xyz = tv<Vec<Real, 3>, 1, D>(coords);
  auto off = tv<I, 1, D>(a[0]);
  auto fr = tv<I, 2, D>(a[2]), fb = tv<I, 2, D>(a[3]);
  int64_t na = xyz.size(0), np = fr.size(0), nv = bp ? fr.size(1) : 1;
  bool acc = Backward || (d && !bp);
  ContextManager mgr;

  auto run = [&](int ch, auto et, auto gt, auto apply, bool full = false) {
    using G = Vec<decltype(gt), 3>;
    if constexpr (Backward) {
      Tensor w = ensure_contig(dTdV_in);
      auto dV = TPack<G, 2, D>::zeros({ch, na});
      apply(tv<Real, 4, D>(w), dV.view);
      return cast_to_real<Real>(dV.tensor);
    } else {
      auto V = TPack<decltype(et), 4, D>::zeros({ch, np, nv, nv});
      auto dV = make_buf<G, 2, D>({ch, full || acc ? na : 0}, full ? d : acc);
      apply(V.view, dV.view);
      return detail::TVec{
          cast_to_real<Real>(V.tensor), cast_to_real<Real>(dV.tensor)};
    }
  };
  auto masked = [&](int ch, auto et, auto gt, const auto& v, size_t m, auto k) {
    auto mov = tv<I, 2, D>(a.at(m));
    return run(ch, et, gt, [&](auto e, auto g) {
      std::apply(
          [&](const auto&... t) {
            k(mgr, xyz, off, fr, fb, t..., mov, bp, d, e, g);
          },
          v);
    });
  };
  auto backbone = [&]() {
    auto v = detail::downstream_views<D, Real, false>(a, 12);
    return masked(2, EnergyReal{}, GradReal{}, v, 24, [](auto&... p) {
      score::backbone_torsion::potentials::
          backbone_torsion_pose<Backward, KernelOps>(p...);
    });
  };
  auto bonded = [&](auto spec) {
    using Term = decltype(spec);
    using Accum = std::conditional_t<Term::wide, GradReal, EnergyReal>;
    auto v = detail::exact_views<Term, D, Real>(a, 11);
    return masked(
        Term::channels, Accum{}, Accum{}, v, 12 + Term::tables, [](auto&... p) {
          score::common::bonded_pose<Backward, KernelOps>(p...);
        });
  };
  auto dunbrack = [&]() {
    auto v = detail::downstream_views<D, Real, true>(a, 11);
    return masked(3, EnergyReal{}, GradReal{}, v, 43, [](auto&... p) {
      score::dunbrack::potentials::
          dunbrack_pose<Backward, KernelOps, D, Real, I>(p...);
    });
  };
  auto connection = [&](auto spec) {
    using Term = decltype(spec);
    auto v = detail::exact_views<Term, D, Real>(a, 11);
    TView<I, 2, D> mov{};
    if constexpr (Term::movable) mov = tv<I, 2, D>(a.at(12 + Term::tables));
    auto fn = [&](auto e, auto g) {
      const auto& cn = std::get<0>(v);
      int64_t ap = np ? na / np : 0;
      kernels::WholePoseViews<D, Real> p{
          np, ap, fr.size(1), cn.size(2), xyz, off, fr, fb, mov, cn};
      std::apply(
          [&](auto... t) {
            Term::template pose<Backward, KernelOps>(p, mgr, bp, d, e, g, t...);
          },
          std::get<1>(v));
    };
    return run(1, Real{}, Real{}, fn, true);
  };
  return detail::dispatch_exact(op_id, backbone, bonded, dunbrack, connection);
}

template <bool Backward, Device D, typename Real>
auto exact_rotamer_typed(
    int64_t op_id,
    const Tensor& x,
    const detail::TVec& args,
    bool bp,
    bool d,
    bool topo,
    const detail::TVec& aux = {},
    const Tensor& weights = {}) {
  using I = int32_t;
  using R3 = Vec<Real, 3>;
  using GradReal = detail::ExactGradReal<D, Real>;
  using score::common::checked_dispatch_size;

  Tensor coords = ensure_contig(x);
  auto a = detail::exact_args(x, args);
  auto xyz = tv<R3, 1, D>(coords);
  auto off = tv<I, 1, D>(a[0]);
  auto fr = tv<I, 2, D>(a[2]), fb = tv<I, 2, D>(a[3]);
  auto br = tv<I, 1, D>(a[4]), pr = tv<I, 1, D>(a[5]), bt = tv<I, 1, D>(a[6]);
  auto nrb = tv<I, 2, D>(a[9]);
  int64_t na = xyz.size(0), nr = off.size(0), np = fr.size(0);
  TORCH_CHECK(
      a[1].dim() == 1 && ((topo && na == 0) || a[1].size(0) == na),
      "pose_ind_for_atom must match rot_coords atom count");
  TORCH_CHECK(
      br.size(0) == nr && pr.size(0) == nr && bt.size(0) == nr,
      "rotamer metadata arrays must match rot_coord_offset length");
  ContextManager mgr;

  TPack<Real, 2, D> dTdV;
  if constexpr (Backward) dTdV = ensure_contig(weights);
  bool acc = Backward || (d && !bp);
  auto energies = [&](int ch, int64_t n) {
    if constexpr (Backward) return TPack<Real, 2, D>{};
    return make_buf<Real, 2, D>({ch, topo ? 0 : (bp ? n : np)}, !topo);
  };
  auto gradients = [&](int ch, auto s) {
    return make_buf<Vec<decltype(s), 3>, 2, D>(
        {ch, acc && !topo ? na : 0}, acc);
  };
  auto result = [&](auto& V, auto& dV, auto&... idx) {
    if constexpr (Backward)
      return cast_to_real<Real>(dV.tensor);
    else
      return detail::TVec{
          V.tensor, cast_to_real<Real>(dV.tensor), idx.tensor...};
  };
  auto finish = [&](int ch, int64_t n, auto gt, auto&& body, auto&... idx) {
    auto V = energies(ch, n);
    auto dV = gradients(ch, gt);
    if (!topo) body(V.view, dV.view);
    return result(V, dV, idx...);
  };
  auto prepared = [&](size_t base, auto& disp, auto& ids) {
    if constexpr (Backward) {
      disp = ensure_contig(aux.at(0));
      ids = ensure_contig(aux.at(1));
    } else {
      if (a.size() == base) return false;
      TORCH_CHECK(a.size() == base + 2, "expected indices and identities");
      disp = a[base];
      ids = a[base + 1];
      TORCH_CHECK(
          disp.view.size(0) == 3
              && disp.view.size(1) == ids.view.size(ids.view.dim() - 1),
          "rotamer indices and identities must have matching lengths");
    }
    return true;
  };

  auto backbone = [&]() {
    auto views = detail::downstream_views<D, Real, false>(a, 13);
    auto ls = tv<I, 2, D>(a[11]);
    TPack<I, 2, D> disp;
    if constexpr (Backward) {
      disp = ensure_contig(aux.at(0));
    } else {
      auto& c = std::get<0>(views);
      auto& u = std::get<1>(views).upper;
      auto r = tv<I, 2, D>(a[12]);
      std::tie(std::ignore, disp) =
          kernels::backbone_rotamer_dispatch<D, TorchPack>(
              mgr, nrb, r, c, u, fr, ls);
    }
    auto dv = disp.view;
    auto wv = dTdV.view;
    auto go = [&](auto vv, auto gv) {
      using namespace score::backbone_torsion::potentials;
      auto fn = [&](auto&&... p) {
        backbone_rotamer_score_native<Backward, KernelOps, D, Real, I>(
            mgr, xyz, off, fr, fb, br, bt, p..., dv, vv, gv, wv, bp, acc, ls);
      };
      std::apply(fn, views);
    };
    return finish(2, disp.view.size(1), GradReal{}, go, disp);
  };
  auto bonded = [&](auto spec) {
    using Term = decltype(spec);
    TPack<I, 1, D> rc;
    TPack<I, 2, D> disp;
    if (!prepared(13 + Term::tables, disp, rc)) {
      TORCH_CHECK(a.size() >= 13, "missing bonded rotamer topology");
      constexpr size_t idx[] = {4, 5, 6, 9, 11, 12, 2};
      std::array<TensorRef, 7> f;
      for (size_t i = 0; i < 7; ++i) f[i] = to_ref(a[idx[i]]);
      std::tie(rc, disp) = kernels::connected_rotamer_dispatch<D, TorchPack>(
          mgr, {{f.data(), f.size()}});
    }
    int tot = checked_dispatch_size(disp.view.size(1), "bonded rotamer output");
    auto go = [&](auto vv, auto gv) {
      auto [cn, tbl] = detail::exact_views<Term, D, Real>(a, 12);
      auto ov = Backward ? dTdV.view : vv;
      auto rv = rc.view;
      auto dv = disp.view;
      score::common::bonded_rotamer<Backward, KernelOps>(
          mgr, xyz, off, br, pr, bt, cn, tbl, rv, dv, ov, gv, bp, acc);
    };
    return finish(Term::channels, tot, Real{}, go, disp, rc);
  };
  auto dunbrack = [&]() {
    checked_dispatch_size(nr, "dunbrack_pose");
    TPack<I, 2, D> disp;
    if constexpr (!Backward) {
      disp = TPack<I, 2, D>::zeros({3, bp ? nr : np});
      if (topo && bp) detail::fill_dunbrack_topology<D>(mgr, pr, bt, disp.view);
    }
    auto dv = disp.view;
    auto go = [&](auto vv, auto gv) {
      using namespace score::dunbrack::potentials;
      auto ov = Backward ? dTdV.view : vv;
      auto fn = [&](auto&&... p) {
        dunbrack_pose<Backward, KernelOps, D, Real, I, int64_t, 2>(
            mgr, xyz, off, fr, fb, p..., {}, bp, d, ov, gv, pr, br, bt, dv);
      };
      std::apply(fn, detail::downstream_views<D, Real, true>(a, 11));
    };
    return finish(3, nr, GradReal{}, go, disp);
  };
  auto connection = [&](auto spec) {
    using Term = decltype(spec);
    auto [cn, tbl] = detail::exact_views<Term, D, Real>(a, 11);
    kernels::ConnPrefix<D, Real> c{xyz, off, br, pr, bt, fr, fb, nrb, cn};
    TPack<I, 2, D> disp, meta;
    if (!prepared(12 + Term::tables, disp, meta))
      detail::build_conn_topology<Term>(mgr, c, tbl, nr, disp, meta);
    TORCH_CHECK(
        meta.view.size(0) == Term::identities, "invalid connection identities");
    int tot =
        checked_dispatch_size(disp.view.size(1), "connection rotamer output");
    auto V = energies(1, tot);
    auto dV =
        make_buf<R3, 2, D>({1, topo ? 0 : na}, Term::always_gradient || d);
    if (!topo)
      Term::template rotamer<Backward, KernelOps>(
          mgr, c, tbl, disp.view, meta.view, d, bp, V.view, dV.view, dTdV.view);
    return result(V, dV, disp, meta);
  };
  return detail::dispatch_exact(op_id, backbone, bonded, dunbrack, connection);
}

template <Device D>
detail::TVec ExactDispatch<D>::na_score(
    const Tensor& coords_in,
    const detail::TVec& args_in,
    double pt,
    double bbs,
    bool derivs_on,
    const Tensor& ew) {
  return dispatch_float_ret<D>(coords_in, [&](auto r) -> detail::TVec {
    using Real = decltype(r);
    using namespace score::na_torsion::potentials;
    namespace N = tmol::native;
    TORCH_CHECK(args_in.size() == 22, "NA kernel expects 23 operands");
    // Validate strided inputs as metadata only. Bind fresh pointers after
    // copies.
    std::array<TensorRef, 23> refs{};
    bool needs_copy = false;
    for (size_t i = 0; i < refs.size(); ++i) {
      const auto& t = i ? args_in[i - 1] : coords_in;
      TORCH_CHECK(
          t.defined() && t.device() == coords_in.device() && t.dim() <= 6,
          "invalid NA operand ",
          i);
      auto& ref = refs[i];
      ref = {
          t.data_ptr(), {}, uint8_t(t.dim()), torch_to_dtype(t.scalar_type())};
      for (int j = 0; j < t.dim(); ++j) ref.shape[j] = t.size(j);
      needs_copy |= !t.is_contiguous();
    }
    using score::common::checked_dispatch_product;
    using score::common::checked_dispatch_size;
    TensorSpan in{refs.data(), refs.size()};
    kernels::require_shape(in[0], kernels::ElemSpec<Real>::dtype, {-1, 3});
    TORCH_CHECK(args_in[0].dim() == 2, "NA base indices must be 2D");
    int np = checked_dispatch_size(args_in[0].size(0), "NA poses");
    int nb =
        checked_dispatch_size(kernels::na_pose_blocks<int64_t>(in, np), "NA");
    int na = checked_dispatch_size(coords_in.size(0), "NA atoms");
    bool w = ew.defined();
    if (derivs_on)
      checked_dispatch_product(na, w ? 3 : 6, "na_torsion derivatives");
    if (w) {
      TORCH_CHECK(derivs_on, "NA cotangents require derivs");
      detail::check_same(ew, coords_in, "NA cotangents");
      TORCH_CHECK(
          ew.dim() == 2 && ew.size(0) == 2 && ew.size(1) == args_in[0].numel(),
          "NA cotangents must have shape [2, n_entries]");
    }
    const Real* ewp = w ? ew.const_data_ptr<Real>() : nullptr;
    auto bind = [&] {
      return kernels::bind_na_context<Real, int64_t>(
          in, pt, bbs, np, nb, na, nullptr, nullptr, ewp);
    };
    auto ctx = bind();
    Tensor coords = coords_in;
    detail::TVec a;
    if (needs_copy) {
      coords = ensure_contig(coords_in);
      a = contig_vec(args_in);
      stage_refs(a, refs, coords);
      ctx = bind();
    }
    if (w) {
      ctx.weight_stride_score = ew.stride(0);
      ctx.weight_stride_entry = ew.stride(1);
    }
    auto opts = coords.options();
    auto output = N::zeros({2, np}, opts);
    auto derivs =
        w ? N::zeros({na, 3}, opts)
          : (derivs_on ? N::zeros({2, na, 3}, opts) : N::empty({0}, opts));
    ctx.output = output.data_ptr<Real>();
    ctx.derivatives = derivs_on ? derivs.data_ptr<Real>() : nullptr;
    ContextManager mgr;
    if (w)
      launch_na_torsion_native<true, true, KernelOps, D>(mgr, ctx);
    else if (derivs_on)
      launch_na_torsion_native<true, false, KernelOps, D>(mgr, ctx);
    else
      launch_na_torsion_native<false, false, KernelOps, D>(mgr, ctx);
    return {output, derivs};
  });
}

template <Device D>
Tensor ExactDispatch<D>::na_bwd(const Tensor& d_in, const Tensor& g_out) {
  return dispatch_float_ret<D>(d_in, [&](auto r) -> Tensor {
    using Real = decltype(r);
    TORCH_CHECK(
        d_in.dim() == 3 && d_in.size(0) == 2 && d_in.size(2) == 3
            && g_out.dim() == 2 && g_out.size(0) == 2,
        "na_torsion_backward expects [2, n_atoms, 3] and [2, n_poses]");
    detail::check_same(g_out, d_in, "na_torsion_backward");
    int np =
        score::common::checked_dispatch_size(g_out.size(1), "NA bwd poses");
    int na = score::common::checked_dispatch_size(d_in.size(1), "NA bwd atoms");
    score::common::checked_dispatch_product(na, 6, "NA bwd derivatives");
    if (na == 0) return native::zeros({0, 3}, d_in.options());
    TORCH_CHECK(np > 0 && na % np == 0, "atoms must divide evenly among poses");
    Tensor d = ensure_contig(d_in);
    auto gc = native::empty({na, 3}, d.options());
    ContextManager mgr;
    auto *dp = d.const_data_ptr<Real>(), *gp = g_out.const_data_ptr<Real>();
    auto s0 = g_out.stride(0), s1 = g_out.stride(1);
    score::na_torsion::potentials::
        launch_na_torsion_backward_native<KernelOps, D, Real>(
            mgr, dp, gp, s0, s1, np, na, gc.data_ptr<Real>());
    return gc;
  });
}

template <Device D>
detail::TVec ExactDispatch<D>::na_topo(const detail::TVec& args_in) {
  return with_device_ret<D>(args_in[0], [&] {
    auto a = contig_vec(args_in);
    auto n = a[0].size(0), nt = a[9].size(1), nr = a[10].size(1);
    auto idx = a[0].options(), msk = idx.dtype(native::ScalarType::Bool);
    auto e = [&](native::IntList s, bool m = false) {
      return native::empty(s, m ? msk : idx);
    };
    detail::TVec out{
        e({n}),
        e({n}),
        e({n}, true),
        e({n, nt, 4}),
        e({n, nt, 4}, true),
        e({n, nt}, true),
        e({n, nr}),
        e({n, nr}, true)};
    std::array<TensorRef, 12> inputs;
    std::array<TensorRef, 8> outputs;
    kernels::run_structure<D, kernels::NaRotamerTopologyStage, int64_t>(
        {stage_refs(a, inputs), stage_refs(out, outputs)});
    std::rotate(out.begin() + 1, out.begin() + 2, out.end());
    return out;
  });
}

template <Device D>
detail::TVec ExactDispatch<D>::torsion_angle(const Tensor& coords_in) {
  return dispatch_float_ret<D>(coords_in, [&](auto r) -> detail::TVec {
    using Real = decltype(r);
    Tensor coords = ensure_contig(coords_in);
    TORCH_CHECK(
        coords.dim() == 3 && coords.size(1) == 4 && coords.size(2) == 3,
        "torsion coordinates must have shape (N, 4, 3)");
    int64_t n = coords.size(0);
    bool derivs = coords_in.requires_grad();
    auto ang = TPack<Real, 2, D>::empty({2, n});
    auto dang = TPack<Vec<Real, 3>, 3, D>::empty({2, derivs ? n : 0, 4});
    ContextManager mgr;
    score::constraint::potentials::
        launch_torsion_angle_native<KernelOps, D, Real>(
            mgr, tv<Vec<Real, 3>, 2, D>(coords), ang.view, dang.view, derivs);
    return {ang.tensor, dang.tensor};
  });
}

template <Device D, typename Int>
detail::TVec expand_constraint_typed(const detail::TVec& args_in, bool exp) {
  auto a = contig_vec(args_in);
  std::array<TensorRef, 7> refs;
  TORCH_CHECK(a.size() <= refs.size(), "too many constraint operands");
  for (size_t i = 0; i < a.size(); ++i) {
    detail::check_same(a[i], a[0], "constraint indices");
    refs[i] = to_ref(a[i]);
  }
  auto ctx =
      kernels::bind_constraint_topology<Int, D>({{refs.data(), a.size()}});
  ContextManager mgr;
  if (exp) {
    auto [owners, srcs, atoms, inds] =
        kernels::constraint_rotamer_dispatch<TorchPack, int64_t>(mgr, ctx);
    return {atoms.tensor, srcs.tensor, inds.tensor};
  }
  int n = score::common::checked_dispatch_size(
      ctx.atoms.size(0), "constraint rows");
  auto atoms = TPack<Vec<Int, 4>, 1, D>::empty({n});
  auto srcs = TPack<Int, 1, D>::empty({n});
  auto inds = TPack<Vec<Int, 3>, 1, D>::empty({n});
  score::constraint::potentials::
      constraint_candidate_fill_native<KernelOps, D, Int, Int>(
          mgr, ctx, false, {}, {}, srcs.view, atoms.view, inds.view);
  return {atoms.tensor, srcs.tensor, inds.tensor};
}

template <Device D>
detail::TVec ExactDispatch<D>::pose_fwd(
    int64_t op, const Tensor& x, const detail::TVec& a, bool bp, bool d) {
  return dispatch_float_ret<D>(x, [&](auto r) {
    return score::common::with_pose_energy_accumulation<D, decltype(r)>(
        bp, [&](auto et) {
          return exact_pose_typed<false, D, decltype(r), decltype(et)>(
              op, x, a, bp, d);
        });
  });
}

template <Device D>
Tensor ExactDispatch<D>::pose_bwd(
    int64_t op, const Tensor& x, const detail::TVec& a, const Tensor& g) {
  return dispatch_float_ret<D>(x, [&](auto r) {
    return exact_pose_typed<true, D, decltype(r)>(op, x, a, true, true, g);
  });
}

template <Device D>
detail::TVec ExactDispatch<D>::rot_fwd(
    int64_t op,
    const Tensor& x,
    const detail::TVec& a,
    bool bp,
    bool d,
    bool t) {
  return dispatch_float_ret<D>(x, [&](auto r) {
    return exact_rotamer_typed<false, D, decltype(r)>(op, x, a, bp, d, t);
  });
}

template <Device D>
Tensor ExactDispatch<D>::rot_bwd(
    int64_t op,
    const Tensor& x,
    const detail::TVec& a,
    const detail::TVec& aux,
    const Tensor& g) {
  return dispatch_float_ret<D>(x, [&](auto r) {
    return exact_rotamer_typed<true, D, decltype(r)>(
        op, x, a, true, true, false, aux, g);
  });
}

template <Device D>
detail::TVec ExactDispatch<D>::expand_constraint(
    const detail::TVec& a, bool exp) {
  return with_device_ret<D>(a[0], [&] {
    auto st = a[0].scalar_type();
    TORCH_CHECK(
        st == native::ScalarType::Int || st == native::ScalarType::Long,
        "expand_constraint requires int32 or int64 indices");
    return st == native::ScalarType::Int
               ? expand_constraint_typed<D, int32_t>(a, exp)
               : expand_constraint_typed<D, int64_t>(a, exp);
  });
}

}  // namespace tmol::torch_bridge
