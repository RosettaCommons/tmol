#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include <tmol/utility/tensor/native_library.hh>
#ifdef WITH_CUDA
#include <optional>
#include <tmol/utility/tensor/native_cuda.hh>
#endif

#include <tmol/dock/lbfgs_compiled.hh>
#include <tmol/score/common/device_operations.hh>
#include <tmol/utility/function_dispatch/aten.hh>
#include <tmol/utility/tensor/TensorCast.h>

namespace tmol::dock {

using tmol::native::IntList;
using tmol::native::ScalarType;
using tmol::native::Tensor;
ContextManager mgr;

namespace {

using I128 = __int128;
using U64 = uint64_t;
constexpr size_t kNoOmit = ~size_t{0};

int64_t elem_bytes(ScalarType st) {
  if (st == ScalarType::Bool || st == ScalarType::Byte
      || st == ScalarType::Char)
    return 1;
  if (st == ScalarType::Short || st == ScalarType::Half
      || st == ScalarType::BFloat16)
    return 2;
  return (st == ScalarType::Int || st == ScalarType::Float) ? 4 : 8;
}

struct StrideDim {
  U64 abs_stride;
  int64_t size;
  I128 stride;
};

void add_span(I128& lo, I128& hi, int64_t sz, I128 st) {
  I128 const span = I128(sz - 1) * st;
  (span < 0 ? lo : hi) += span;
}

template <typename T>
bool all_distinct(std::vector<T> v) {
  std::sort(v.begin(), v.end());
  return std::adjacent_find(v.begin(), v.end()) == v.end();
}

void extend_offsets(std::vector<I128>& out, int64_t sz, I128 st) {
  size_t const prev = out.size();
  out.resize(prev * size_t(sz));
  for (int64_t k = sz - 1; k >= 0; --k)
    for (size_t p = 0; p < prev; ++p)
      out[size_t(k) * prev + p] = out[p] + I128(k) * st;
}

bool distinct_residues(std::vector<I128> const& offs, U64 mod) {
  I128 const m = I128(mod);
  std::vector<U64> res;
  res.reserve(offs.size());
  for (I128 o : offs) {
    I128 const r = o % m;
    res.push_back(U64(r < 0 ? r + m : r));
  }
  return all_distinct(std::move(res));
}

void suffix_gcd(std::vector<U64>& g) {
  for (size_t i = g.size(); i-- > 1;) g[i - 1] = std::gcd(g[i - 1], g[i]);
}

bool collect_dims(
    Tensor const& t, U64 scale, bool zero_bad, std::vector<StrideDim>& o) {
  o.reserve(t.dim());
  for (int64_t d = 0; d < t.dim(); ++d) {
    int64_t const sz = t.size(d), st = t.stride(d);
    if (sz <= 1) continue;
    if (st == 0) {
      if (zero_bad) return false;
      continue;
    }
    if (st == std::numeric_limits<int64_t>::min()) return false;
    U64 const a = U64(std::llabs(st));
    if (a > std::numeric_limits<U64>::max() / scale) return false;
    o.push_back({a * scale, sz, I128(st) * scale});
  }
  return true;
}

struct DimSlice {
  StrideDim const* d;
  size_t n;

  // Return zero if the nontrivial dimensions exceed the enumeration budget.
  int64_t bounded_numel(int64_t lim, size_t omit = kNoOmit) const {
    int64_t p = 1;
    for (size_t i = 0; i < n; ++i)
      if (i != omit) {
        if (d[i].size > lim / p) return 0;
        p *= d[i].size;
      }
    return p;
  }

  std::vector<I128> offsets(
      int64_t numel, I128 base = 0, size_t omit = kNoOmit) const {
    std::vector<I128> off;
    off.reserve(size_t(numel));
    off.push_back(base);
    for (size_t i = 0; i < n; ++i)
      if (i != omit) extend_offsets(off, d[i].size, d[i].stride);
    return off;
  }

  std::vector<U64> sgcd() const {
    std::vector<U64> g(n);
    for (size_t i = 0; i < n; ++i) g[i] = d[i].abs_stride;
    suffix_gcd(g);
    return g;
  }

  bool has_internal_overlap() const {
    if (n <= 1) return false;
    for (size_t i = 0; i < n; ++i)
      for (size_t j = i + 1; j < n; ++j) {
        U64 const g = std::gcd(d[i].abs_stride, d[j].abs_stride);
        if (d[j].abs_stride / g < U64(d[i].size)
            && d[i].abs_stride / g < U64(d[j].size))
          return true;
      }
    if (n == 2) return false;
    auto const g = sgcd();
    std::vector<I128> inner{0};
    int64_t in_n = 1;
    for (size_t k = 1; k < n; ++k) {
      int64_t const sz = d[k - 1].size;
      if (sz > 4096 / in_n) break;
      in_n *= sz;
      extend_offsets(inner, sz, d[k - 1].stride);
      if (U64(in_n) <= g[k] && distinct_residues(inner, g[k]))
        return DimSlice{d + k, n - k}.has_internal_overlap();
    }
    if (auto const num = bounded_numel(65536))
      return !all_distinct(offsets(num));
    for (size_t o = 0; o < n; ++o) {
      auto const lim = int64_t(std::min<U64>(4096, d[o].abs_stride));
      if (auto const rn = bounded_numel(lim, o))
        if (distinct_residues(offsets(rn, 0, o), d[o].abs_stride)) return false;
    }
    return true;
  }
};

bool has_internal_overlap(Tensor const& t) {
  if (t.numel() <= 1 || t.is_contiguous()) return false;
  std::vector<StrideDim> dims;
  if (!collect_dims(t, 1, true, dims)) return true;
  size_t const m = dims.size();
  if (m <= 1) return false;
  std::sort(dims.begin(), dims.end(), [](auto const& a, auto const& b) {
    return std::tie(a.abs_stride, a.size) < std::tie(b.abs_stride, b.size);
  });
  I128 span = 0;
  auto const g = DimSlice{dims.data(), m}.sgcd();
  // Split wherever outer strides' GCD exceeds inner span.
  size_t s = 0;
  for (size_t k = 1; k < m; ++k) {
    span += I128(dims[k - 1].size - 1) * dims[k - 1].abs_stride;
    if (I128(g[k]) > span) {
      if (DimSlice{dims.data() + s, k - s}.has_internal_overlap()) return true;
      s = k;
    }
  }
  return DimSlice{dims.data() + s, m - s}.has_internal_overlap();
}

struct TensorSpan {
  Tensor const* tensor;
  bool contiguous;
  I128 lo, hi;
};

I128 addr(Tensor const& t) {
  return reinterpret_cast<std::uintptr_t>(t.data_ptr());
}

TensorSpan compute_span(Tensor const& t) {
  int64_t const n = t.numel();
  if (n == 0) return {nullptr, true, 0, 0};
  I128 const el = elem_bytes(t.scalar_type()), base = addr(t);
  bool const contig = t.is_contiguous();
  I128 lo = 0, hi = 0;
  if (!contig)
    for (int64_t d = 0; d < t.dim(); ++d)
      if (auto const sz = t.size(d); sz > 1) add_span(lo, hi, sz, t.stride(d));
  I128 const lo_b = base + lo * el, hi_b = base + (contig ? n : hi + 1) * el;
  constexpr I128 max_a = std::numeric_limits<std::uintptr_t>::max();
  TORCH_CHECK(
      lo_b >= 0 && hi_b <= max_a + 1, "tensor byte span out of address range");
  return {&t, contig, lo_b, hi_b};
}

bool tensors_overlap_periodic(Tensor const& a, Tensor const& b) {
  U64 const ea = elem_bytes(a.scalar_type()), eb = elem_bytes(b.scalar_type());
  std::vector<StrideDim> da, db;
  if (!collect_dims(a, ea, false, da) || !collect_dims(b, eb, false, db))
    return true;
  std::vector<U64> periods;
  periods.reserve(da.size() + db.size());
  for (auto const* ds : {&da, &db})
    for (auto const& d : *ds) periods.push_back(d.abs_stride);
  if (periods.empty()) return true;
  std::sort(periods.begin(), periods.end());
  suffix_gcd(periods);
  periods.erase(std::unique(periods.begin(), periods.end()), periods.end());
  I128 const ba = addr(a), bb = addr(b);
  for (U64 per : periods) {
    I128 const p = I128(per);
    auto inner = [per](auto const& ds, U64 el) {
      I128 lo = 0, hi = el;
      for (auto const& d : ds)
        if (d.abs_stride % per != 0) add_span(lo, hi, d.size, d.stride);
      return std::pair{lo, hi - lo};
    };
    auto const [la, wa] = inner(da, ea);
    if (wa >= p) continue;
    auto const [lb, wb] = inner(db, eb);
    if (wa + wb > p) continue;
    I128 delta = ((bb + lb) - (ba + la)) % p;
    if (delta < 0) delta += p;
    if (delta >= wa && p - delta >= wb) return false;
  }
  DimSlice const sa{da.data(), da.size()}, sb{db.data(), db.size()};
  int64_t const na = sa.bounded_numel(4096), nb = sb.bounded_numel(4096);
  if (!na || !nb || na * nb > 4096) return true;
  auto pa = sa.offsets(na, ba), pb = sb.offsets(nb, bb);
  std::sort(pa.begin(), pa.end());
  std::sort(pb.begin(), pb.end());
  for (size_t ia = 0, ib = 0; ia < pa.size() && ib < pb.size();) {
    if (pa[ia] + I128(ea) <= pb[ib])
      ++ia;
    else if (pb[ib] + I128(eb) <= pa[ia])
      ++ib;
    else
      return true;
  }
  return false;
}

bool tensors_overlap(TensorSpan const& a, TensorSpan const& b) {
  if (!a.tensor || !b.tensor || a.lo >= b.hi || b.lo >= a.hi) return false;
  return (a.contiguous && b.contiguous)
         || tensors_overlap_periodic(*a.tensor, *b.tensor);
}

struct LbfgsCheck {
  char const* op;
  Tensor const& x;
  int64_t np = 0, nd = 0;

  template <typename... Args>
  void chk(bool ok, Args const&... args) const {
    TORCH_CHECK(ok, op, ": ", args...);
  }
  void shape(Tensor const& t, IntList s, char const* msg) const {
    chk(t.sizes() == s, msg);
  }
  void dtype(TCast t, ScalarType st) const {
    chk(t.tensor.device() == x.device(),
        t.name,
        " must be on the same device as x");
    chk(t.tensor.scalar_type() == st, t.name, " has mismatched dtype");
  }
  template <typename... Ts>
  void floats(Ts... ts) const {
    (dtype(ts, x.scalar_type()), ...);
  }
  void pose1d(TCast t, ScalarType st) const {
    chk(t.tensor.sizes() == IntList{np}, t.name, " must have shape [pose]");
    dtype(t, st);
  }
  template <typename... Ts>
  void pose1d_f(Ts... ts) const {
    (pose1d(ts, x.scalar_type()), ...);
  }

  void core_state(
      Tensor const& g,
      Tensor const& s_hist,
      Tensor const& y_hist,
      Tensor const& rho,
      int64_t n_trials) {
    chk(x.dim() == 2, "x must be 2D [pose, dof]");
    np = x.size(0);
    nd = x.size(1);
    constexpr int64_t kMax = std::numeric_limits<int>::max();
    chk(np <= kMax && nd <= kMax && n_trials <= kMax,
        "dimension exceeds 32-bit index range");
    shape(g, x.sizes(), "g must match x shape [pose, dof]");
    chk(s_hist.dim() == 3 && s_hist.size(0) == np && s_hist.size(2) == nd,
        "s_hist must have shape [pose, history, dof]");
    int64_t const h = s_hist.size(1);
    TORCH_CHECK(h <= MAX_HISTORY, "L-BFGS history is too long");
    shape(y_hist, s_hist.sizes(), "y_hist must match s_hist shape");
    shape(rho, IntList{np, h}, "rho must have shape [pose, history]");
    floats(TCAST(g), TCAST(s_hist), TCAST(y_hist), TCAST(rho));
  }

  void ring_state(Tensor const& hist_state, Tensor const& pose_scalars) const {
    shape(hist_state, IntList{2, np}, "hist_state must have shape [2, pose]");
    shape(
        pose_scalars, IntList{4, np}, "pose_scalars must have shape [4, pose]");
    dtype(TCAST(hist_state), ScalarType::Int);
    dtype(TCAST(pose_scalars), x.scalar_type());
  }

  void update_trials(
      Tensor const& g,
      Tensor const& s_hist,
      Tensor const& y_hist,
      Tensor const& rho,
      Tensor const& trial_x,
      Tensor const& trial_f,
      Tensor const& trial_g,
      Tensor const& alpha) {
    TORCH_CHECK(
        trial_f.dim() == 2 && trial_f.size(1) > 0, "n_trials must be positive");
    int64_t const nt = trial_f.size(1);
    core_state(g, s_hist, y_hist, rho, nt);
    TORCH_CHECK(
        (trial_f.sizes() == IntList{np, nt}) && alpha.sizes() == trial_f.sizes()
            && (trial_x.sizes() == IntList{np, nt, nd})
            && trial_g.sizes() == trial_x.sizes(),
        "expected trial coordinates/gradients [pose, trial, dof] and "
        "energies/steps [pose, trial]");
    floats(TCAST(trial_x), TCAST(trial_f), TCAST(trial_g), TCAST(alpha));
  }

  void update_masks(Tensor const& small, Tensor const& active) const {
    pose1d(TCAST(small), ScalarType::Long);
    pose1d(TCAST(active), ScalarType::Bool);
  }

  void no_overlap(
      std::initializer_list<Tensor const*> state,
      std::initializer_list<Tensor const*> inputs,
      char const* imsg = "mutable state tensors must be non-overlapping",
      char const* amsg =
          "mutable state tensors must not alias other operands") const {
    std::array<TensorSpan, 16> sp;
    size_t const m = state.size(), n = m + inputs.size();
    TORCH_INTERNAL_ASSERT(n <= sp.size());
    size_t k = 0;
    for (auto l : {state, inputs})
      for (Tensor const* t : l) sp[k++] = compute_span(*t);
    for (size_t i = 0; i < m; ++i) {
      chk(sp[i].contiguous || !has_internal_overlap(*state.begin()[i]), imsg);
      for (size_t j = i + 1; j < n; ++j)
        chk(!tensors_overlap(sp[i], sp[j]), amsg);
    }
  }
};

template <typename Fn>
void dispatch_lbfgs(Tensor const& x, char const* name, Fn&& fn) {
#ifdef WITH_CUDA
  // TView drops the device index, so guard before CUDA dispatch.
  std::optional<tmol::native::CUDAGuard> guard;
  if (x.is_cuda()) guard.emplace(x.device());
#endif
  TMOL_DISPATCH_FLOATING_DEVICE(
      x.options(), name, ([&] {
        fn(LBFGSDispatch<score::common::DeviceOperations, device_t, scalar_t>{},
           scalar_t{});
      }));
}

template <bool Ring, typename... Args>
void run_update(
    char const* op,
    Tensor const& x,
    double c1,
    double atol,
    int64_t pat,
    Args... args) {
  dispatch_lbfgs(x, op, [&](auto d, auto r) {
    using R = decltype(r);
    if constexpr (Ring)
      d.update_ring(mgr, TCAST(x), args..., R(c1), R(atol), pat);
    else
      d.update(mgr, TCAST(x), args..., R(c1), R(atol), pat);
  });
}

}  // namespace

std::tuple<Tensor, Tensor, Tensor> lbfgs_direction(
    Tensor x,
    Tensor g,
    Tensor s_hist,
    Tensor y_hist,
    Tensor rho,
    Tensor gamma,
    Tensor shrink,
    int64_t n_trials) {
  constexpr char op[] = "lbfgs_direction";
  TORCH_CHECK(n_trials > 0, "n_trials must be positive");
  LbfgsCheck c{op, x};
  c.core_state(g, s_hist, y_hist, rho, n_trials);
  c.pose1d_f(TCAST(gamma), TCAST(shrink));
  c.no_overlap(
      {&rho},
      {&x, &g, &s_hist, &y_hist, &gamma, &shrink},
      "rho must be non-overlapping",
      "rho must not overlap any other operand");
  std::tuple<Tensor, Tensor, Tensor> out;
  dispatch_lbfgs(x, op, [&](auto d, auto) {
    auto [tx, al, gdv] = d.direction(
        mgr,
        TCAST(x),
        TCAST(g),
        TCAST(s_hist),
        TCAST(y_hist),
        TCAST(rho),
        TCAST(gamma),
        TCAST(shrink),
        n_trials);
    out = {tx.tensor, al.tensor, gdv.tensor};
  });
  return out;
}

// Updates its state arguments in place; returns the active mask for chaining.
Tensor lbfgs_update(
    Tensor x,
    Tensor f,
    Tensor g,
    Tensor s_hist,
    Tensor y_hist,
    Tensor rho,
    Tensor gamma,
    Tensor shrink,
    Tensor small,
    Tensor active,
    Tensor trial_x,
    Tensor trial_f,
    Tensor trial_g,
    Tensor alpha,
    Tensor gd,
    double c1,
    double atol,
    int64_t patience) {
  constexpr char op[] = "lbfgs_update";
  LbfgsCheck c{op, x};
  c.update_trials(g, s_hist, y_hist, rho, trial_x, trial_f, trial_g, alpha);
  c.pose1d_f(TCAST(f), TCAST(gamma), TCAST(shrink));
  c.update_masks(small, active);
  c.pose1d(TCAST(gd), x.scalar_type());
  c.no_overlap(
      {&x, &f, &g, &s_hist, &y_hist, &rho, &gamma, &shrink, &small, &active},
      {&trial_x, &trial_f, &trial_g, &alpha, &gd});
  run_update<false>(
      op,
      x,
      c1,
      atol,
      patience,
      TCAST(f),
      TCAST(g),
      TCAST(s_hist),
      TCAST(y_hist),
      TCAST(rho),
      TCAST(gamma),
      TCAST(shrink),
      TCAST(small),
      TCAST(active),
      TCAST(trial_x),
      TCAST(trial_f),
      TCAST(trial_g),
      TCAST(alpha),
      TCAST(gd));
  return active;
}

void lbfgs_direction_ring(
    Tensor x,
    Tensor g,
    Tensor s_hist,
    Tensor y_hist,
    Tensor rho,
    Tensor hist_state,
    Tensor pose_scalars,
    Tensor trial_x,
    Tensor alpha) {
  TORCH_CHECK(
      trial_x.dim() == 3 && trial_x.size(1) > 0, "n_trials must be positive");
  constexpr char op[] = "lbfgs_direction_ring";
  int64_t const nt = trial_x.size(1);
  LbfgsCheck c{op, x};
  c.core_state(g, s_hist, y_hist, rho, nt);
  c.ring_state(hist_state, pose_scalars);
  c.chk(
      trial_x.sizes() == IntList{c.np, nt, c.nd}
          && alpha.sizes() == IntList{c.np, nt},
      "output buffer shapes must match [pose, trial, dof] and [pose, trial]");
  c.floats(TCAST(trial_x), TCAST(alpha));
  c.no_overlap(
      {&hist_state, &pose_scalars, &trial_x, &alpha},
      {&x, &g, &s_hist, &y_hist, &rho},
      "mutable tensors must be non-overlapping",
      "mutable tensors must not alias other operands");
  dispatch_lbfgs(x, op, [&](auto d, auto) {
    d.direction_ring(
        mgr,
        TCAST(x),
        TCAST(g),
        TCAST(s_hist),
        TCAST(y_hist),
        TCAST(rho),
        TCAST(hist_state),
        TCAST(pose_scalars),
        TCAST(trial_x),
        TCAST(alpha));
  });
}

void lbfgs_update_ring(
    Tensor x,
    Tensor g,
    Tensor s_hist,
    Tensor y_hist,
    Tensor rho,
    Tensor hist_state,
    Tensor pose_scalars,
    Tensor small,
    Tensor active,
    Tensor trial_x,
    Tensor trial_f,
    Tensor trial_g,
    Tensor alpha,
    double c1,
    double atol,
    int64_t patience) {
  constexpr char op[] = "lbfgs_update_ring";
  LbfgsCheck c{op, x};
  c.update_trials(g, s_hist, y_hist, rho, trial_x, trial_f, trial_g, alpha);
  c.ring_state(hist_state, pose_scalars);
  c.update_masks(small, active);
  c.no_overlap(
      {&x,
       &g,
       &s_hist,
       &y_hist,
       &rho,
       &hist_state,
       &pose_scalars,
       &small,
       &active},
      {&trial_x, &trial_f, &trial_g, &alpha});
  run_update<true>(
      op,
      x,
      c1,
      atol,
      patience,
      TCAST(g),
      TCAST(s_hist),
      TCAST(y_hist),
      TCAST(rho),
      TCAST(hist_state),
      TCAST(pose_scalars),
      TCAST(small),
      TCAST(active),
      TCAST(trial_x),
      TCAST(trial_f),
      TCAST(trial_g),
      TCAST(alpha));
}

Tensor greedy_diverse_mask(Tensor too_close) {
  TORCH_CHECK(
      too_close.dim() == 2 && too_close.size(0) == too_close.size(1),
      "too_close must be a square 2D tensor");
  TORCH_CHECK(
      too_close.scalar_type() == ScalarType::Bool,
      "too_close must have bool dtype");
  auto contig = too_close.contiguous();
  if (!contig.is_cuda())
    return DiversityDispatch<Device::CPU>::greedy_diverse_mask(
               mgr, TCAST(contig))
        .tensor;
#ifdef WITH_CUDA
  tmol::native::CUDAGuard guard(contig.device());
  return DiversityDispatch<Device::CUDA>::greedy_diverse_mask(
             mgr, TCAST(contig))
      .tensor;
#else
  TORCH_CHECK(false, "greedy_diverse_mask: CUDA support was not compiled in");
#endif
}

TMOL_LIBRARY(tmol_dock, m) {
#define L_BASE "Tensor x, Tensor g, Tensor s_hist, Tensor y_hist, "
#define L_TR "Tensor trial_x, Tensor trial_f, Tensor trial_g, Tensor alpha"
  m.def(
      "lbfgs_direction(" L_BASE
      "Tensor(a!) rho, Tensor gamma, Tensor shrink, int n_trials) "
      "-> (Tensor, Tensor, Tensor)",
      TMOL_FN(&lbfgs_direction));
  m.def(
      "lbfgs_update(Tensor(a!) x, Tensor(b!) f, Tensor(c!) g, "
      "Tensor(d!) s_hist, Tensor(e!) y_hist, Tensor(f!) rho, "
      "Tensor(g!) gamma, Tensor(h!) shrink, Tensor(i!) small, "
      "Tensor(j!) active, " L_TR
      ", Tensor gd, float c1, float atol, int patience) -> Tensor(j!)",
      TMOL_FN(&lbfgs_update));
  m.def(
      "lbfgs_direction_ring(" L_BASE
      "Tensor rho, Tensor(a!) hist_state, Tensor(b!) pose_scalars, "
      "Tensor(c!) trial_x, Tensor(d!) alpha) -> ()",
      TMOL_FN(&lbfgs_direction_ring));
  m.def(
      "lbfgs_update_ring(Tensor(a!) x, Tensor(b!) g, "
      "Tensor(c!) s_hist, Tensor(d!) y_hist, Tensor(e!) rho, "
      "Tensor(f!) hist_state, Tensor(g!) pose_scalars, "
      "Tensor(h!) small, Tensor(i!) active, " L_TR
      ", float c1, float atol, int patience) -> ()",
      TMOL_FN(&lbfgs_update_ring));
#undef L_TR
#undef L_BASE
  m.def("greedy_diverse_mask", TMOL_FN(&greedy_diverse_mask));
}

}  // namespace tmol::dock
