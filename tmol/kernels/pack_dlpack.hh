#pragma once
// Zero-compile DLPack eager packing runners (CPU & CUDA, framework-free).

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <tmol/kernels/dlpack.hh>
#include <tmol/kernels/ops.hh>
#include <tmol/kernels/pack_ig.hh>
#include <tmol/kernels/rotamer_candidates.hh>
#include <tmol/score/common/rotamer_dispatch.hh>

namespace tmol::kernels {

namespace detail {
using DlOut = DLManagedTensor**;

inline void sync_dlpack_cuda() {
#ifdef __CUDACC__
  check_cuda(cudaGetLastError());
  check_cuda(cudaStreamSynchronize(nullptr));
#endif
}
template <class... Packs>
DlOut release_packs(DlOut out, bool u8, Packs&... packs) {
  ((*out++ = std::move(packs).release_dlpack(u8)), ...);
  return out;
}
template <class... Packs>
void release_outputs(DlOut out, bool u8, Packs&... packs) {
  sync_dlpack_cuda();
  release_packs(out, u8, packs...);
}
template <class Topo>
DlOut release_topo_packs(DlOut out, bool u8, Topo& r) {
  out = release_packs(out, u8, r.block_pose_counts, r.rotamer_pose_counts);
  out = release_packs(out, u8, r.rotamer_pose_offsets, r.block_rotamer_counts);
  out = release_packs(out, u8, r.block_rotamer_offsets, r.block_for_rotamer);
  return release_packs(out, u8, r.fixed, r.inverse_rotamers);
}
template <Device D, class T = int32_t>
auto v1(const Views<D>& in, size_t i, int64_t d = -1) {
  return in.template v<T, 1>(i, {d});
}
template <Device D, class T = int32_t>
auto v2(const Views<D>& in, size_t i, int64_t r = -1, int64_t c = -1) {
  return in.template v<T, 2>(i, {r, c});
}
template <Device D, class F>
void par_for(ContextManager& mgr, int n, F f) {
  LAUNCH_BOX_128;
  KernelOps<D>::template forall_independent<launch_t>(mgr, n, f);
}
inline int64_t wide_total(
    int64_t np, int64_t nk, int64_t n2, bool ovf = false) {
  bool ok = np >= 0 && nk >= 0 && n2 >= 0 && nk <= INT32_MAX - np
            && n2 <= INT32_MAX - np - nk;
  if (!ok) {
    if (ovf)
      throw std::overflow_error("graph energy table exceeds int32 dispatch");
    check(false, "stream_ig invalid wide dimensions");
  }
  return np + nk + n2;
}
template <Device D>
double* wide_buf(const Views<D>& in, size_t idx, int64_t n) {
  auto b = v2<D, uint8_t>(in, idx, n, 8);
  auto addr = reinterpret_cast<uintptr_t>(b.data());
  check(
      !addr || addr % alignof(double) == 0,
      "stream_ig wide buffer misaligned for double");
  return reinterpret_cast<double*>(b.data());
}

// Concatenate weighted sparse pages in term order outside XLA compilation.
template <Device D, class Real>
void join_sparse_entries(ContextManager& mgr, const Views<D>& in, DlOut out) {
  using I = int32_t;
  size_t pages = in.size() / 2;
  int64_t total = 0;
  for (size_t k = 0; k < pages; ++k) {
    auto vals = v1<D, Real>(in, k);
    v2(in, pages + k, 3, vals.size(0));
    total += vals.size(0);
    score::common::checked_dispatch_size(total, "joined sparse entries");
  }
  auto values = OwnedPack<Real, 1, D>::empty({total});
  auto indices = OwnedPack<I, 2, D>::empty({3, total});
  TView<Real, 1, D> dst = values.view;
  TView<I, 2, D> ids = indices.view;
  int off = 0;
  for (size_t k = 0; k < pages; ++k) {
    auto src = v1<D, Real>(in, k);
    auto idx = v2(in, pages + k, 3, src.size(0));
    par_for<D>(mgr, src.size(0), [=] TMOL_DEVICE_FUNC(int i) {
      dst[off + i] = src[i];
      for (int r = 0; r < 3; ++r) ids[r][off + i] = idx[r][i];
    });
    off += src.size(0);
  }
  release_outputs(out, false, values, indices);
}

template <Device D, class Real>
void run_nb_candidates(
    ContextManager& mgr,
    const Views<D>& in,
    DlOut out,
    const int64_t* ia,
    const double* fa) {
  using I = int32_t;
  using Ops = KernelOps<D>;
  using Binder = score::common::TViewBinder<D>;
  using namespace score::common::sphere_overlap;
  using tmol::portable::plus_t;
  using tmol::portable::scan_type;
  int64_t begin = ia[0], count = ia[1], k_reaches = ia[2];
  check(
      k_reaches >= 0 && (k_reaches == 0 || fa != nullptr),
      "rot_cand op=1 invalid reaches");
  auto bsph = in.template v<Real, 3>(0, {-1, -1, -1});
  auto rsph = v2<D, Real>(in, 4);
  check(
      (bsph.size(2) == 4 || bsph.size(2) == 10)
          && (rsph.size(1) == 4 || rsph.size(1) == 10),
      "rot_cand op=1 spheres must have 4 or 10 columns");
  int64_t p = bsph.size(0), m = bsph.size(1);
  auto fbt = v2(in, 1, p, m), nrb = v2(in, 2, p, m), rob = v2(in, 3, p, m),
       grp = v2(in, 5, p, m);
  for (int64_t r = 0; r < k_reaches; ++r)
    check(
        std::isfinite(fa[r]) && fa[r] >= 0.0,
        "rot_cand op=1 reach must be finite and nonnegative");
  check(begin >= 0, "rot_cand op=1 invalid window start");
  auto w = rotamer_pair_window(
      score::common::checked_dispatch_size(p, "rotamer pose count"),
      score::common::checked_dispatch_size(m, "rotamer block count"),
      begin,
      count);
  auto counts = OwnedPack<I, 1, D>::empty({w.n_candidates});
  OwnedPack<I, 1, D> off32;
  auto ovf = OwnedPack<int64_t, 1, D>::empty({2});
  std::vector<OwnedPack<I, 2, D>> results;
  results.reserve(size_t(k_reaches));
  struct PairTotals {
    int64_t ovf, sum;
  };
  for (int64_t r = 0; r < k_reaches; ++r) {
    zero_owned_bytes<D>(counts.view.data(), size_t(w.n_candidates) * sizeof(I));
    zero_owned_bytes<D>(ovf.view.data(), sizeof(int64_t));
    RotPairListCtxT<Binder::template View, Real, I> c{
        fbt,
        bsph,
        nrb,
        rob,
        rsph,
        grp,
        counts.view,
        {},
        {},
        ovf.view,
        w.max_n_blocks,
        w.block_pairs_per_pose,
        w.candidate_begin,
        Real(fa[r])};
    launch_rotamer_pairs<false, KernelOps, D, Real, I>(mgr, c);
    PairTotals totals{0, 0};
    if constexpr (D == Device::CPU) {
      totals.ovf = ovf.view[0];
      for (int i = 0; i < w.n_candidates; ++i) totals.sum += counts.view[i];
    }
#ifdef __CUDACC__
    else if (w.n_candidates) {
      auto s = tu_cuda_stream();
      auto* dst = ovf.view.data() + 1;
      run_cub_temp(s, [&](void* tmp, size_t& b) {
        return cub::DeviceReduce::Sum(
            tmp, b, counts.view.data(), dst, w.n_candidates, s);
      });
      auto* host = Ops::scalar_scratch().template host_slot<PairTotals>();
      Ops::copy_scalar_to_host(
          s, host, reinterpret_cast<const PairTotals*>(ovf.view.data()));
      totals = *host;
    }
#endif
    if (totals.ovf != 0)
      throw std::overflow_error("conformer pair count exceeds int32");
    if (totals.sum > INT32_MAX)
      throw std::overflow_error("conformer pair indices exceed int32");
    if (totals.sum == 0) {
      results.push_back(OwnedPack<I, 2, D>::empty({3, 0}));
      continue;
    }
    if (!off32.count) off32 = OwnedPack<I, 1, D>::empty({w.n_candidates});
    Ops::template scan<scan_type::exclusive>(
        mgr,
        counts.view.data(),
        off32.view.data(),
        w.n_candidates,
        plus_t<I>());
    auto idx = OwnedPack<I, 2, D>::zeros({3, totals.sum});
    c.pair_offsets = off32.view;
    c.indices = idx.view;
    launch_rotamer_pairs<true, KernelOps, D, Real, I>(mgr, c);
    results.push_back(std::move(idx));
  }
  sync_dlpack_cuda();
  for (int64_t r = 0; r < k_reaches; ++r)
    out[r] = std::move(results[size_t(r)]).release_dlpack(false);
}
}  // namespace detail

template <Device D, typename Real>
void execute_dlpack_build_ig_typed(
    TensorSpan in, DLManagedTensor** out, int64_t bc, int64_t cs, bool u8) {
  ContextManager mgr;
  auto [ret, g, bg, e1b, e2b] = build_complete_ig<D, Real, int32_t, OwnedPack>(
      mgr, Views<D>{in}, int(cs), bc, 0, true, true);
  detail::sync_dlpack_cuda();
  auto* p = detail::release_topo_packs(out, u8, ret);
  p = detail::release_packs(p, u8, bg, e1b, g.nb_row_off, g.nb_blks);
  detail::release_packs(p, u8, g.nb_ch_off, g.ch_off, e2b);
}

template <Device D>
void execute_dlpack_build_ig(
    TensorSpan in, DLManagedTensor** out, int64_t bc, int64_t cs, bool u8) {
  check(
      in.size() == 8 && cs >= 1 && cs <= INT32_MAX,
      "build_ig expects 8 inputs and positive chunk_size");
  dispatch_real(in[7].dtype, [&](auto rt) {
    execute_dlpack_build_ig_typed<D, decltype(rt)>(in, out, bc, cs, u8);
  });
}

template <Device D>
void execute_dlpack_stream_ig(
    int64_t op,
    TensorSpan in_s,
    detail::DlOut out,
    const int64_t* ia,
    bool u8) {
  using I = int32_t;
  using namespace pack::compiled;
  using detail::v1;
  using detail::v2;
  using score::common::checked_dispatch_product;
  using score::common::checked_dispatch_size;
  Views<D> in{in_s};
  ContextManager mgr;
  auto ok_cs = [&] { return ia && ia[0] >= 1 && ia[0] <= INT32_MAX; };
  auto emit = [&](auto&... p) { detail::release_outputs(out, u8, p...); };
  switch (op) {
    case 0: {
      check(in.size() == 5, "stream_ig op=0 expects 5 inputs");
      auto nr = v2(in, 0);
      int64_t p = nr.size(0), b = nr.size(1);
      auto rb = v2(in, 1, p, b);
      auto rp = v1(in, 2, p), pr = v1(in, 3);
      auto bf = v1(in, 4, pr.size(0));
      checked_dispatch_size(pr.size(0), "retained rotamers");
      checked_dispatch_product(p, b, "retained block cells");
      auto keep = OwnedPack<int64_t, 1, D>::full({pr.size(0)}, int64_t(1));
      auto ret = compute_retained_topology<D, I, OwnedPack>(
          mgr, nr, rb, rp, pr, bf, keep.view);
      detail::sync_dlpack_cuda();
      detail::release_topo_packs(out, u8, ret);
      return;
    }
    case 1: {
      check(in.size() == 2, "stream_ig op=1 expects 2 inputs");
      auto nr = v2(in, 0);
      int64_t p = nr.size(0), b = nr.size(1), m = v2(in, 1, p).size(1);
      checked_dispatch_product(p, b, "stream_ig block cells");
      auto rows = checked_dispatch_product(p, m, "stream_ig molten rows");
      auto words = (m + 31) / 32;
      checked_dispatch_product(rows, words, "stream_ig adjacency words");
      auto adj = OwnedPack<I, 3, D>::zeros({p, m, words});
      auto o2m = OwnedPack<int64_t, 2, D>::full({p, b}, int64_t(-1));
      launch_ig_initialize_pose<KernelOps, D>(mgr, nr, o2m.view);
      return emit(adj, o2m);
    }
    case 2: {
      check(in.size() == 4, "stream_ig op=2 expects 4 inputs");
      LAUNCH_BOX_128;
      run_ig_note<D, launch_t, false>(mgr, bind_ig_blocks<D, I>(in));
      return detail::sync_dlpack_cuda();
    }
    case 3: {
      check(
          in.size() == 2 && ok_cs(),
          "stream_ig op=3 expects 2 inputs and positive chunk_size");
      auto nr = v2(in, 0);
      int64_t p = nr.size(0), m = nr.size(1);
      auto [rows, blks, chunks, offs, adj] =
          stream_ig_finalize_neighbors<D, I, OwnedPack>(
              mgr, int(ia[0]), nr, in(1, {p, m, (m + 31) / 32}));
      return emit(rows, blks, chunks, offs, adj);
    }
    case 4: {
      check(
          in.size() == 9 && ok_cs(),
          "stream_ig op=4 expects 9 inputs and positive chunk_size");
      LAUNCH_BOX_128;
      run_ig_note<D, launch_t, true>(mgr, bind_ig_chunks<D, I>(in, int(ia[0])));
      return detail::sync_dlpack_cuda();
    }
    case 5: {
      check(
          in.size() == 6 && ok_cs() && (ia[1] == 32 || ia[1] == 64)
              && ia[2] >= 0,
          "stream_ig op=5 expects 6 inputs and valid attrs");
      auto nr = v2(in, 0);
      auto nb = v1(in, 2);
      int64_t ne = nb.size(0);
      auto r = stream_ig_finalize_chunks<D, I, OwnedPack>(
          mgr,
          int(ia[0]),
          nr,
          in(1, {-1}),
          nb,
          in(3, {ne}),
          in(4, {ne}),
          in(5, {-1}),
          false);
      if (ia[3] != 0) {
        int64_t tot = detail::wide_total(nr.size(0), ia[2], r.n_2b, true);
        auto e = OwnedPack<uint8_t, 2, D>::zeros({tot, 8});
        return emit(r.ch_off, e);
      }
      dispatch_real(ia[1] == 64 ? DType::F64 : DType::F32, [&](auto rt) {
        auto e = OwnedPack<decltype(rt), 1, D>::zeros({r.n_2b});
        emit(r.ch_off, e);
      });
      return;
    }
    case 6: {
      check(ok_cs(), "stream_ig op=6 requires positive chunk_size");
      int cs = int(ia[0]);
      if (ia[1] != 0) {
        check(in.size() == 13, "stream_ig wide accum expects 13 inputs");
        int64_t np = ia[2], nk = ia[3], n2 = ia[4];
        auto tot = detail::wide_total(np, nk, n2);
        auto c = bind_ig_energies<D, I, float, double>(in, cs);
        check(np == c.orig_block_to_molten.size(0), "invalid IG wide poses");
        double* wp = detail::wide_buf(in, 12, tot);
        auto cv = [](double* p, int64_t n) {
          return contiguous_view<double, 1, D>(p, {n});
        };
        c.bg_bg_energies = cv(wp, np);
        c.energy1b = cv(wp + np, nk);
        c.energy2b = cv(wp + np + nk, n2);
        run_ig_accumulate<D>(mgr, c);
      } else {
        check(in.size() == 15, "stream_ig direct accum expects 15 inputs");
        dispatch_real(in_s[1].dtype, [&](auto rt) {
          run_ig_accumulate<D>(
              mgr, bind_ig_energies<D, I, decltype(rt)>(in, cs));
        });
      }
      return detail::sync_dlpack_cuda();
    }
    case 7: {
      check(in.size() == 1 && ia, "stream_ig op=7 expects 1 input and attrs");
      int64_t np = ia[0], nk = ia[1], n2 = ia[2];
      int64_t tot = detail::wide_total(np, nk, n2);
      const double* src = detail::wide_buf(in, 0, tot);
      auto mk = [](int64_t n) { return OwnedPack<float, 1, D>::empty({n}); };
      auto bg = mk(np), e1 = mk(nk), e2 = mk(n2);
      float *db = bg.view.data(), *d1 = e1.view.data(), *d2 = e2.view.data();
      int n = checked_dispatch_size(tot, "stream wide cast");
      detail::par_for<D>(mgr, n, [=] TMOL_DEVICE_FUNC(int i) {
        int64_t k = i;
        auto& dst =
            k < np ? db[k] : (k < np + nk ? d1[k - np] : d2[k - np - nk]);
        dst = float(src[k]);
      });
      return emit(bg, e1, e2);
    }
    case 8: {
      check(
          !in_s.empty() && in.size() % 2 == 0,
          "expected paired sparse values and indices");
      dispatch_real(in_s[0].dtype, [&](auto r) {
        detail::join_sparse_entries<D, decltype(r)>(mgr, in, out);
      });
      return;
    }
    default:
      throw std::invalid_argument("unknown stream_ig op");
  }
}

template <Device D>
void execute_dlpack_anneal(
    TensorSpan in,
    detail::DlOut out,
    int64_t cs,
    int64_t mr,
    int64_t nt,
    int64_t th) {
  check(
      in.size() == 13 && cs >= 1 && cs <= INT32_MAX && mr >= 0
          && mr <= INT32_MAX && nt >= 4 && nt <= INT32_MAX,
      "anneal expects 13 inputs and valid positive parameters");
  detail::ThreadExecutor exec{th};
  auto [scores, assign] =
      run_anneal_core<D, OwnedPack>(mr, cs, nt, Views<D>{in}, in[12], th, exec);
  detail::release_outputs(out, false, scores, assign);
}

template <Device D>
void execute_dlpack_rotamer_candidates(
    int64_t op,
    TensorSpan in_s,
    detail::DlOut out,
    const int64_t* ia,
    const double* fa) {
  using I = int32_t;
  using detail::v1;
  using detail::v2;
  Views<D> in{in_s};
  ContextManager mgr;
  auto emit = [&](auto&... p) { detail::release_outputs(out, false, p...); };
  switch (op) {
    case 0: {
      check(in.size() == 6, "rot_cand op=0 expects 6 inputs");
      dispatch_real(in_s[0].dtype, [&](auto rt) {
        using Real = decltype(rt);
        using namespace score::common::sphere_overlap;
        using B = score::common::TViewBinder<D>;
        using score::common::checked_dispatch_product;
        using score::common::checked_dispatch_size;
        auto coords = v1<D, Vec<Real, 3>>(in, 0);
        auto rco = v1(in, 1);
        int64_t n = rco.size(0);
        auto bti = v1(in, 2, n), tn = v1(in, 3);
        auto nrb = v2(in, 4);
        int64_t p = nrb.size(0), m = nrb.size(1);
        auto rob = v2(in, 5, p, m);
        checked_dispatch_size(n, "rotamer dispatch stage");
        checked_dispatch_size(m, "rotamer block-sphere stride");
        checked_dispatch_product(p, m, "rotamer block-sphere dispatch");
        auto rsph = OwnedPack<Real, 2, D>::zeros({n, 10});
        auto bsph = OwnedPack<Real, 3, D>::zeros({p, m, 10});
        RotSpheresCtxT<B::template View, Real, I> rc{
            coords, rco, bti, tn, rsph.view};
        launch_rotamer_spheres<KernelOps, D, Real, I>(mgr, rc);
        BlockSpheresFromRotCtxT<B::template View, Real, I> bc{
            rsph.view, nrb, rob, bsph.view, int(m)};
        launch_blocks_from_rotamer_spheres<KernelOps, D, Real, I>(mgr, bc);
        emit(rsph, bsph);
      });
      return;
    }
    case 1: {
      check(in.size() == 6 && ia, "rot_cand op=1 expects 6 inputs and iattrs");
      dispatch_real(in_s[0].dtype, [&](auto rt) {
        detail::run_nb_candidates<D, decltype(rt)>(mgr, in, out, ia, fa);
      });
      return;
    }
    case 2: {
      check(in.size() == 7, "rot_cand op=2 expects 7 inputs");
      auto [owners, idx] = connected_rotamer_dispatch<D, OwnedPack>(mgr, in);
      return emit(owners, idx);
    }
    case 3: {
      check(in.size() == 6, "rot_cand op=3 expects 6 inputs");
      auto nr = v2(in, 0);
      int64_t p = nr.size(0), b = nr.size(1);
      auto [owners, idx] = backbone_rotamer_dispatch<D, OwnedPack>(
          mgr,
          nr,
          in(1, {p, b}),
          in(2, {p, b, -1}),
          in(3, {-1}),
          in(4, {p, b}),
          in(5, {-1, -1}));
      return emit(owners, idx);
    }
    case 4: {
      check(in.size() == 7, "rot_cand op=4 expects 7 inputs");
      auto [owners, c_idx, c_atoms, idx] =
          constraint_rotamer_dispatch<OwnedPack, I>(
              mgr, bind_constraint_topology<I>(in));
      return emit(owners, c_idx, c_atoms, idx);
    }
    case 5: {
      check(in.size() == 1 && ia, "expected a candidate page");
      auto src = v2(in, 0, 3);
      int64_t first = ia[0], count = ia[1];
      check(
          first >= 0 && count >= 0 && first <= src.size(1) - count,
          "invalid candidate page bounds");
      auto page = OwnedPack<I, 2, D>::empty({3, count});
      TView<I, 2, D> dst = page.view;
      detail::par_for<D>(mgr, int(count), [=] TMOL_DEVICE_FUNC(int i) {
        for (int r = 0; r < 3; ++r) dst[r][i] = src[r][first + i];
      });
      return emit(page);
    }
    default:
      throw std::invalid_argument("unknown rotamer_candidates op");
  }
}

template <Device D, typename Real>
void combine_channels_typed(
    TensorSpan in_s,
    detail::DlOut out,
    int32_t n_sel,
    const int32_t* sel_idx,
    const double* weights,
    bool has_accum) {
  Views<D> in{in_s};
  auto vals = detail::v2<D, Real>(in, 0);
  int64_t c = vals.size(0), n = vals.size(1);
  check(n_sel >= 0 && n_sel <= 8, "combine_channels supports up to 8 channels");
  std::array<int32_t, 8> sidx{};
  std::array<Real, 8> warr{};
  for (int i = 0; i < n_sel; ++i) {
    check(sel_idx[i] >= 0 && sel_idx[i] < c, "combine_channels index OOB");
    sidx[i] = sel_idx[i];
    warr[i] = Real(weights[i]);
  }
  int n_d = score::common::checked_dispatch_size(n, "combine_channels");
  auto acc = has_accum ? detail::v1<D, Real>(in, 1, n) : TView<Real, 1, D>{};
  auto res = OwnedPack<Real, 1, D>::empty({n});
  TView<Real, 1, D> ov = res.view;
  ContextManager mgr;
  detail::par_for<D>(mgr, n_d, [=] TMOL_DEVICE_FUNC(int j) {
    Real sum = has_accum ? acc[j] : Real(0);
    for (int k = 0; k < n_sel; ++k) sum += vals[sidx[k]][j] * warr[k];
    ov[j] = sum;
  });
  detail::release_outputs(out, false, res);
}

template <Device D, typename Real>
void index_rows_typed(
    int32_t op, TensorSpan in_s, detail::DlOut out, int64_t p0, int64_t p1) {
  using I = int32_t;
  using Ops = KernelOps<D>;
  using score::common::checked_dispatch_product;
  using score::common::checked_dispatch_size;
  Views<D> in{in_s};
  ContextManager mgr;
  check(op == 0 || op == 1 || op == 2, "invalid index_rows op");
  if (op == 2) {
    auto flag = OwnedPack<I, 1, D>::full({1}, 1);
    TView<I, 1, D> fv = flag.view;
    for (size_t i = 0; i < in.size(); ++i) {
      auto src = detail::v2<D, Real>(in, i);
      int n = checked_dispatch_product(src.size(0), src.size(1), "all_finite");
      const Real* ptr = src.data();
      detail::par_for<D>(mgr, n, [=] TMOL_DEVICE_FUNC(int k) {
        Real val = ptr[k];
        if (!(val == val) || val - val != Real(0))
          Ops::store_idempotent(fv[0], 0);
      });
    }
    return detail::release_outputs(out, false, flag);
  }
  auto src = detail::v2<D, Real>(in, 0);
  int64_t cols = src.size(1);
  checked_dispatch_size(cols, "index_rows");
  auto idx = detail::v1(in, 1);
  int64_t n = idx.size(0);
  bool gather = op == 0;
  int work =
      checked_dispatch_product(n, gather && cols ? cols : 1, "index_rows");
  check(
      gather ? (p0 >= 0 && p0 <= INT32_MAX - n)
             : (p0 >= 0 && p0 <= INT32_MAX && p1 >= 0 && p1 <= src.size(0) - n),
      gather ? "index_rows invalid pad" : "index_rows invalid scatter bounds");
  int64_t out_r = gather ? n + p0 : p0;
  int64_t lim = gather ? src.size(0) : out_r, off = gather ? p0 : p1;
  auto res = OwnedPack<Real, 2, D>::zeros({out_r, cols});
  if (n) {
    auto bad = OwnedPack<I, 1, D>::zeros({gather ? 1 : 1 + (out_r + 31) / 32});
    TView<I, 1, D> bad_v = bad.view;
    TView<Real, 2, D> out_v = res.view;
    int width = gather ? int(cols) : 0;
    detail::par_for<D>(mgr, work, [=] TMOL_DEVICE_FUNC(int k) {
      int i = gather && width ? k / width : k, row = idx[i];
      if (row < 0 || row >= lim) {
        Ops::bitwise_or(bad_v[0], 1);
      } else if (gather) {
        if (width) out_v[i + off][k % width] = src[row][k % width];
      } else {
        uint32_t mask = 1u << (row % 32);
        if (Ops::fetch_bitwise_or(bad_v[1 + row / 32], int32_t(mask)) & mask) {
          Ops::bitwise_or(bad_v[0], 2);
          return;
        }
        for (int64_t c = 0; c < cols; ++c) out_v[row][c] = src[i + off][c];
      }
    });
    int status = Ops::reduce(mgr, bad_v.data(), 1, tmol::portable::plus_t<I>());
    if (status & 1)
      throw std::out_of_range(
          gather ? "index_rows gather index out of bounds"
                 : "index_rows scatter index out of bounds");
    check(!(status & 2), "index_rows duplicate scatter destination");
  }
  detail::release_outputs(out, false, res);
}

}  // namespace tmol::kernels
