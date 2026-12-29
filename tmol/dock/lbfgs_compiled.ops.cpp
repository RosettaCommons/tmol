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

int64_t element_size_bytes(ScalarType st) {
  if (st == ScalarType::Bool || st == ScalarType::Byte
      || st == ScalarType::Char)
    return 1;
  if (st == ScalarType::Short || st == ScalarType::Half
      || st == ScalarType::BFloat16)
    return 2;
  return (st == ScalarType::Int || st == ScalarType::Float) ? 4 : 8;
}

template <typename Magnitude, typename Offset>
struct Dimension {
  Magnitude abs_stride;
  int64_t size;
  Offset stride;
};
using StrideDim = Dimension<int64_t, int64_t>;
using ByteDim = Dimension<uint64_t, __int128>;

void add_span(__int128& lo, __int128& hi, int64_t size, __int128 stride) {
  __int128 const span = static_cast<__int128>(size - 1) * stride;
  (span < 0 ? lo : hi) += span;
}

template <typename T>
bool all_distinct(std::vector<T>& v) {
  std::sort(v.begin(), v.end());
  return std::adjacent_find(v.begin(), v.end()) == v.end();
}

void extend_offsets(
    std::vector<__int128>& offsets, int64_t size, __int128 stride) {
  size_t const prev = offsets.size();
  offsets.resize(prev * static_cast<size_t>(size));
  for (int64_t k = size - 1; k >= 0; --k) {
    __int128 const delta = static_cast<__int128>(k) * stride;
    for (size_t p = 0; p < prev; ++p)
      offsets[static_cast<size_t>(k) * prev + p] = offsets[p] + delta;
  }
}

bool distinct_residues(std::vector<__int128> const& offsets, int64_t modulus) {
  std::vector<int64_t> residues;
  residues.reserve(offsets.size());
  for (__int128 const offset : offsets) {
    int64_t const r = static_cast<int64_t>(offset % modulus);
    residues.push_back(r < 0 ? r + modulus : r);
  }
  return all_distinct(residues);
}

std::vector<int64_t> stride_suffix_gcd(StrideDim const* dims, size_t n) {
  std::vector<int64_t> gcd(n);
  gcd[n - 1] = dims[n - 1].abs_stride;
  for (size_t i = n - 1; i-- > 0;)
    gcd[i] = std::gcd(dims[i].abs_stride, gcd[i + 1]);
  return gcd;
}

// Return zero if the nontrivial dimensions exceed the enumeration budget.
template <typename Dim>
int64_t bounded_numel(
    Dim const* block, size_t n_dims, int64_t limit, size_t omit = ~size_t{0}) {
  int64_t n = 1;
  for (size_t i = 0; i < n_dims; ++i)
    if (i != omit) {
      if (block[i].size > limit / n) return 0;
      n *= block[i].size;
    }
  return n;
}

template <typename Dim>
std::vector<__int128> block_offsets(
    Dim const* block,
    size_t n_dims,
    int64_t numel,
    __int128 base = 0,
    size_t omit = ~size_t{0}) {
  std::vector<__int128> offsets;
  offsets.reserve(static_cast<size_t>(numel));
  offsets.push_back(base);
  for (size_t i = 0; i < n_dims; ++i)
    if (i != omit) extend_offsets(offsets, block[i].size, block[i].stride);
  return offsets;
}

bool block_has_internal_overlap(StrideDim const* block, size_t n_dims) {
  if (n_dims <= 1) return false;
  for (size_t i = 0; i < n_dims; ++i)
    for (size_t j = i + 1; j < n_dims; ++j) {
      int64_t const g = std::gcd(block[i].abs_stride, block[j].abs_stride);
      if (block[j].abs_stride / g < block[i].size
          && block[i].abs_stride / g < block[j].size)
        return true;
    }
  if (n_dims == 2) return false;
  auto const suffix_gcd = stride_suffix_gcd(block, n_dims);
  std::vector<__int128> inner_offsets{0};
  int64_t inner_numel = 1;
  for (size_t k = 1; k < n_dims; ++k) {
    int64_t const sz = block[k - 1].size;
    if (sz > 4096 / inner_numel) break;
    inner_numel *= sz;
    extend_offsets(inner_offsets, sz, block[k - 1].stride);
    if (inner_numel <= suffix_gcd[k]
        && distinct_residues(inner_offsets, suffix_gcd[k]))
      return block_has_internal_overlap(block + k, n_dims - k);
  }
  if (auto const n = bounded_numel(block, n_dims, 65536)) {
    auto offsets = block_offsets(block, n_dims, n);
    return !all_distinct(offsets);
  }
  for (size_t outer = 0; outer < n_dims; ++outer) {
    int64_t const s_outer = block[outer].abs_stride;
    if (auto const rest_n = bounded_numel(
            block, n_dims, std::min<int64_t>(4096, s_outer), outer))
      if (distinct_residues(
              block_offsets(block, n_dims, rest_n, 0, outer), s_outer))
        return false;
  }
  return true;
}

bool has_internal_overlap(Tensor const& t) {
  if (t.numel() <= 1 || t.is_contiguous()) return false;
  std::vector<StrideDim> dims;
  dims.reserve(t.dim());
  for (int64_t d = 0; d < t.dim(); ++d) {
    int64_t const sz = t.size(d), st = t.stride(d);
    if (sz <= 1) continue;
    if (st == 0 || st == std::numeric_limits<int64_t>::min()) return true;
    dims.push_back({std::llabs(st), sz, st});
  }
  size_t const m = dims.size();
  if (m <= 1) return false;
  std::sort(
      dims.begin(), dims.end(), [](StrideDim const& a, StrideDim const& b) {
        return a.abs_stride != b.abs_stride ? a.abs_stride < b.abs_stride
                                            : a.size < b.size;
      });
  __int128 prefix_span = 0;
  auto const suffix_gcd = stride_suffix_gcd(dims.data(), m);
  // Split wherever outer strides' GCD exceeds inner span (subsumes outer-dim
  // peeling).
  size_t start = 0;
  for (size_t k = 1; k < m; ++k) {
    prefix_span +=
        static_cast<__int128>(dims[k - 1].size - 1) * dims[k - 1].abs_stride;
    if (suffix_gcd[k] > prefix_span) {
      if (block_has_internal_overlap(dims.data() + start, k - start))
        return true;
      start = k;
    }
  }
  return block_has_internal_overlap(dims.data() + start, m - start);
}

struct TensorSpan {
  Tensor const* tensor;
  bool contiguous;
  __int128 lo, hi;
};

__int128 address(Tensor const& t) {
  return reinterpret_cast<std::uintptr_t>(t.data_ptr());
}

TensorSpan compute_tensor_span(Tensor const& t) {
  int64_t const n = t.numel();
  if (n == 0) return {nullptr, true, 0, 0};
  __int128 const elem = element_size_bytes(t.scalar_type()), base = address(t);
  bool const contig = t.is_contiguous();
  __int128 lo = 0, hi = 0;
  if (!contig) {
    for (int64_t d = 0; d < t.dim(); ++d)
      if (auto const sz = t.size(d); sz > 1) add_span(lo, hi, sz, t.stride(d));
  }
  hi = contig ? n : hi + 1;
  __int128 const lo_byte = base + lo * elem, hi_byte = base + hi * elem;
  constexpr __int128 last_address = std::numeric_limits<std::uintptr_t>::max();
  TORCH_CHECK(
      lo_byte >= 0 && hi_byte <= last_address + 1,
      "tensor byte span out of address range");
  return {&t, contig, lo_byte, hi_byte};
}

bool tensors_overlap_periodic(Tensor const& a, Tensor const& b) {
  uint64_t const elem_a = element_size_bytes(a.scalar_type());
  uint64_t const elem_b = element_size_bytes(b.scalar_type());
  std::vector<ByteDim> dims_a, dims_b;
  std::vector<uint64_t> pos_strides;
  auto collect_dims =
      [&](Tensor const& t, uint64_t elem, std::vector<ByteDim>& out) -> bool {
    out.reserve(t.dim());
    for (int64_t d = 0; d < t.dim(); ++d) {
      int64_t const sz = t.size(d), st = t.stride(d);
      // Broadcast axes duplicate addresses and contribute no span.
      if (sz <= 1 || st == 0) continue;
      if (st == std::numeric_limits<int64_t>::min()) return false;
      uint64_t const abs_st = static_cast<uint64_t>(std::llabs(st));
      if (abs_st > std::numeric_limits<uint64_t>::max() / elem) return false;
      out.push_back({abs_st * elem, sz, static_cast<__int128>(st) * elem});
      pos_strides.push_back(abs_st * elem);
    }
    return true;
  };
  if (!collect_dims(a, elem_a, dims_a) || !collect_dims(b, elem_b, dims_b)
      || pos_strides.empty())
    return true;
  std::sort(pos_strides.begin(), pos_strides.end());
  __int128 const base_a = address(a), base_b = address(b);
  // Suffix GCDs are nondecreasing. Test each candidate period once.
  for (size_t i = pos_strides.size() - 1; i > 0; --i)
    pos_strides[i - 1] = std::gcd(pos_strides[i - 1], pos_strides[i]);
  pos_strides.erase(
      std::unique(pos_strides.begin(), pos_strides.end()), pos_strides.end());
  for (uint64_t period : pos_strides) {
    __int128 const p128 = static_cast<__int128>(period);
    auto inner_span = [period](
                          std::vector<ByteDim> const& dims, uint64_t elem) {
      __int128 lo = 0, hi = elem;
      for (auto const& d : dims)
        if (d.abs_stride % period != 0) add_span(lo, hi, d.size, d.stride);
      return std::pair{lo, hi - lo};
    };
    auto const [inner_lo_a, width_a] = inner_span(dims_a, elem_a);
    if (width_a >= p128) continue;
    auto const [inner_lo_b, width_b] = inner_span(dims_b, elem_b);
    if (width_a + width_b > p128) continue;
    __int128 delta = ((base_b + inner_lo_b) - (base_a + inner_lo_a)) % p128;
    if (delta < 0) delta += p128;
    if (delta >= width_a && (p128 - delta) >= width_b) return false;
  }
  int64_t const na = bounded_numel(dims_a.data(), dims_a.size(), 4096);
  int64_t const nb = bounded_numel(dims_b.data(), dims_b.size(), 4096);
  if (!na || !nb || na * nb > 4096) return true;
  auto ptrs_a = block_offsets(dims_a.data(), dims_a.size(), na, base_a);
  auto ptrs_b = block_offsets(dims_b.data(), dims_b.size(), nb, base_b);
  std::sort(ptrs_a.begin(), ptrs_a.end());
  std::sort(ptrs_b.begin(), ptrs_b.end());
  for (size_t ia = 0, ib = 0; ia < ptrs_a.size() && ib < ptrs_b.size();) {
    if (ptrs_a[ia] + static_cast<__int128>(elem_a) <= ptrs_b[ib])
      ++ia;
    else if (ptrs_b[ib] + static_cast<__int128>(elem_b) <= ptrs_a[ia])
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
  int64_t n_poses = 0, n_dofs = 0;
  using Named = std::pair<char const*, Tensor const*>;

  template <typename... Args>
  void check(bool cond, Args const&... args) const {
    TORCH_CHECK(cond, op, ": ", args...);
  }

  void device_dtype(Tensor const& t, char const* name, ScalarType expected) {
    check(t.device() == x.device(), name, " must be on the same device as x");
    check(t.scalar_type() == expected, name, " has mismatched dtype");
  }

  void same_floats(std::initializer_list<Named> items) {
    for (auto [name, t] : items) device_dtype(*t, name, x.scalar_type());
  }

  void pose_1d(Tensor const& t, char const* name, ScalarType dtype) {
    check(t.sizes() == IntList{n_poses}, name, " must have shape [pose]");
    device_dtype(t, name, dtype);
  }

  void pose_1d_floats(std::initializer_list<Named> items) {
    for (auto [name, t] : items) pose_1d(*t, name, x.scalar_type());
  }

  void core_state(
      Tensor const& g,
      Tensor const& s_hist,
      Tensor const& y_hist,
      Tensor const& rho,
      int64_t n_trials) {
    check(x.dim() == 2, "x must be 2D [pose, dof]");
    n_poses = x.size(0);
    n_dofs = x.size(1);
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    check(
        n_poses <= kMaxInt && n_dofs <= kMaxInt && n_trials <= kMaxInt,
        "dimension exceeds 32-bit index range");
    check(g.sizes() == x.sizes(), "g must match x shape [pose, dof]");
    check(
        s_hist.dim() == 3 && s_hist.size(0) == n_poses
            && s_hist.size(2) == n_dofs,
        "s_hist must have shape [pose, history, dof]");
    int64_t const history = s_hist.size(1);
    TORCH_CHECK(history <= MAX_HISTORY, "L-BFGS history is too long");
    check(y_hist.sizes() == s_hist.sizes(), "y_hist must match s_hist shape");
    check(
        rho.sizes() == IntList{n_poses, history},
        "rho must have shape [pose, history]");
    same_floats(
        {{"g", &g}, {"s_hist", &s_hist}, {"y_hist", &y_hist}, {"rho", &rho}});
  }

  void ring_state(Tensor const& hist_state, Tensor const& pose_scalars) {
    check(
        hist_state.sizes() == IntList{2, n_poses},
        "hist_state must have shape [2, pose]");
    check(
        pose_scalars.sizes() == IntList{4, n_poses},
        "pose_scalars must have shape [4, pose]");
    device_dtype(hist_state, "hist_state", ScalarType::Int);
    device_dtype(pose_scalars, "pose_scalars", x.scalar_type());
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
    int64_t const n_trials = trial_f.size(1);
    core_state(g, s_hist, y_hist, rho, n_trials);
    TORCH_CHECK(
        (trial_f.sizes() == IntList{n_poses, n_trials})
            && alpha.sizes() == trial_f.sizes()
            && (trial_x.sizes() == IntList{n_poses, n_trials, n_dofs})
            && trial_g.sizes() == trial_x.sizes(),
        "expected trial coordinates/gradients [pose, trial, dof] and "
        "energies/steps [pose, trial]");
    same_floats(
        {{"trial_x", &trial_x},
         {"trial_f", &trial_f},
         {"trial_g", &trial_g},
         {"alpha", &alpha}});
  }

  void update_masks(Tensor const& small, Tensor const& active) {
    pose_1d(small, "small", ScalarType::Long);
    pose_1d(active, "active", ScalarType::Bool);
  }

  void no_overlap(
      std::initializer_list<Tensor const*> state,
      std::initializer_list<Tensor const*> inputs,
      char const* internal_msg =
          "mutable state tensors must be non-overlapping",
      char const* alias_msg =
          "mutable state tensors must not alias other operands") {
    std::array<TensorSpan, 16> spans;
    size_t const m = state.size(), n = m + inputs.size();
    TORCH_INTERNAL_ASSERT(n <= spans.size());
    size_t k = 0;
    for (Tensor const* t : state) spans[k++] = compute_tensor_span(*t);
    for (Tensor const* t : inputs) spans[k++] = compute_tensor_span(*t);
    for (size_t i = 0; i < m; ++i) {
      check(
          spans[i].contiguous || !has_internal_overlap(*state.begin()[i]),
          internal_msg);
      for (size_t j = i + 1; j < n; ++j)
        check(!tensors_overlap(spans[i], spans[j]), alias_msg);
    }
  }
};

}  // namespace

template <typename Fn>
static void dispatch_lbfgs(const Tensor& x, const char* name, Fn&& fn) {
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

#define TMOL_LBFGS_HISTORY Tensor g, Tensor s_hist, Tensor y_hist, Tensor rho
#define TMOL_LBFGS_HISTORY_ARGS g, s_hist, y_hist, rho
#define TMOL_LBFGS_HISTORY_CAST \
  TCAST(g), TCAST(s_hist), TCAST(y_hist), TCAST(rho)
#define TMOL_LBFGS_SCALARS Tensor gamma, Tensor shrink
#define TMOL_LBFGS_SCALARS_CAST TCAST(gamma), TCAST(shrink)
#define TMOL_LBFGS_RING Tensor hist_state, Tensor pose_scalars
#define TMOL_LBFGS_RING_CAST TCAST(hist_state), TCAST(pose_scalars)
#define TMOL_LBFGS_TRIALS                                                      \
  Tensor small, Tensor active, Tensor trial_x, Tensor trial_f, Tensor trial_g, \
      Tensor alpha
#define TMOL_LBFGS_TRIALS_CAST                                                 \
  TCAST(small), TCAST(active), TCAST(trial_x), TCAST(trial_f), TCAST(trial_g), \
      TCAST(alpha)
#define TMOL_LBFGS_UPDATE_PARAMS double c1, double atol, int64_t patience
#define TMOL_LBFGS_UPDATE_CAST(Real) \
  static_cast<Real>(c1), static_cast<Real>(atol), patience

std::tuple<Tensor, Tensor, Tensor> lbfgs_direction(
    Tensor x, TMOL_LBFGS_HISTORY, TMOL_LBFGS_SCALARS, int64_t n_trials) {
  constexpr char op[] = "lbfgs_direction";
  TORCH_CHECK(n_trials > 0, "n_trials must be positive");
  LbfgsCheck c{op, x};
  c.core_state(TMOL_LBFGS_HISTORY_ARGS, n_trials);
  c.pose_1d_floats({{"gamma", &gamma}, {"shrink", &shrink}});
  c.no_overlap(
      {&rho},
      {&x, &g, &s_hist, &y_hist, &gamma, &shrink},
      "rho must be non-overlapping",
      "rho must not overlap any other operand");

  std::tuple<Tensor, Tensor, Tensor> out;
  dispatch_lbfgs(x, op, [&](auto dispatch, auto) {
    auto [tx, al, gdv] = dispatch.direction(
        mgr,
        TCAST(x),
        TMOL_LBFGS_HISTORY_CAST,
        TMOL_LBFGS_SCALARS_CAST,
        n_trials);
    out = {tx.tensor, al.tensor, gdv.tensor};
  });
  return out;
}

// Updates its state arguments in place; returns the active mask for chaining.
Tensor lbfgs_update(
    Tensor x,
    Tensor f,
    TMOL_LBFGS_HISTORY,
    TMOL_LBFGS_SCALARS,
    TMOL_LBFGS_TRIALS,
    Tensor gd,
    TMOL_LBFGS_UPDATE_PARAMS) {
  constexpr char op[] = "lbfgs_update";
  LbfgsCheck c{op, x};
  c.update_trials(TMOL_LBFGS_HISTORY_ARGS, trial_x, trial_f, trial_g, alpha);
  c.pose_1d_floats({{"f", &f}, {"gamma", &gamma}, {"shrink", &shrink}});
  c.update_masks(small, active);
  c.pose_1d(gd, "gd", x.scalar_type());
  c.no_overlap(
      {&x, &f, &g, &s_hist, &y_hist, &rho, &gamma, &shrink, &small, &active},
      {&trial_x, &trial_f, &trial_g, &alpha, &gd});

  dispatch_lbfgs(x, op, [&](auto dispatch, auto real) {
    dispatch.update(
        mgr,
        TCAST(x),
        TCAST(f),
        TMOL_LBFGS_HISTORY_CAST,
        TMOL_LBFGS_SCALARS_CAST,
        TMOL_LBFGS_TRIALS_CAST,
        TCAST(gd),
        TMOL_LBFGS_UPDATE_CAST(decltype(real)));
  });
  return active;
}

void lbfgs_direction_ring(
    Tensor x,
    TMOL_LBFGS_HISTORY,
    TMOL_LBFGS_RING,
    Tensor trial_x,
    Tensor alpha) {
  TORCH_CHECK(
      trial_x.dim() == 3 && trial_x.size(1) > 0, "n_trials must be positive");
  constexpr char op[] = "lbfgs_direction_ring";
  int64_t const n_trials = trial_x.size(1);
  LbfgsCheck c{op, x};
  c.core_state(TMOL_LBFGS_HISTORY_ARGS, n_trials);
  c.ring_state(hist_state, pose_scalars);
  c.check(
      trial_x.sizes() == IntList{c.n_poses, n_trials, c.n_dofs}
          && alpha.sizes() == IntList{c.n_poses, n_trials},
      "output buffer shapes must match [pose, trial, dof] and [pose, trial]");
  c.same_floats({{"trial_x", &trial_x}, {"alpha", &alpha}});
  c.no_overlap(
      {&hist_state, &pose_scalars, &trial_x, &alpha},
      {&x, &g, &s_hist, &y_hist, &rho},
      "mutable tensors must be non-overlapping",
      "mutable tensors must not alias other operands");

  dispatch_lbfgs(x, op, [&](auto dispatch, auto) {
    dispatch.direction_ring(
        mgr,
        TCAST(x),
        TMOL_LBFGS_HISTORY_CAST,
        TMOL_LBFGS_RING_CAST,
        TCAST(trial_x),
        TCAST(alpha));
  });
}

void lbfgs_update_ring(
    Tensor x,
    TMOL_LBFGS_HISTORY,
    TMOL_LBFGS_RING,
    TMOL_LBFGS_TRIALS,
    TMOL_LBFGS_UPDATE_PARAMS) {
  constexpr char op[] = "lbfgs_update_ring";
  LbfgsCheck c{op, x};
  c.update_trials(TMOL_LBFGS_HISTORY_ARGS, trial_x, trial_f, trial_g, alpha);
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

  dispatch_lbfgs(x, op, [&](auto dispatch, auto real) {
    dispatch.update_ring(
        mgr,
        TCAST(x),
        TMOL_LBFGS_HISTORY_CAST,
        TMOL_LBFGS_RING_CAST,
        TMOL_LBFGS_TRIALS_CAST,
        TMOL_LBFGS_UPDATE_CAST(decltype(real)));
  });
}

#undef TMOL_LBFGS_HISTORY
#undef TMOL_LBFGS_HISTORY_ARGS
#undef TMOL_LBFGS_HISTORY_CAST
#undef TMOL_LBFGS_SCALARS
#undef TMOL_LBFGS_SCALARS_CAST
#undef TMOL_LBFGS_RING
#undef TMOL_LBFGS_RING_CAST
#undef TMOL_LBFGS_TRIALS
#undef TMOL_LBFGS_TRIALS_CAST
#undef TMOL_LBFGS_UPDATE_PARAMS
#undef TMOL_LBFGS_UPDATE_CAST

Tensor greedy_diverse_mask(Tensor too_close) {
  TORCH_CHECK(
      too_close.dim() == 2 && too_close.size(0) == too_close.size(1),
      "too_close must be a square 2D tensor");
  TORCH_CHECK(
      too_close.scalar_type() == ScalarType::Bool,
      "too_close must have bool dtype");
  auto contiguous = too_close.contiguous();
  if (contiguous.is_cuda()) {
#ifdef WITH_CUDA
    tmol::native::CUDAGuard guard(contiguous.device());
    return DiversityDispatch<Device::CUDA>::greedy_diverse_mask(
               mgr, TCAST(contiguous))
        .tensor;
#else
    TORCH_CHECK(false, "greedy_diverse_mask: CUDA support was not compiled in");
#endif
  }
  return DiversityDispatch<Device::CPU>::greedy_diverse_mask(
             mgr, TCAST(contiguous))
      .tensor;
}

TMOL_LIBRARY(tmol_dock, m) {
  m.def(
      "lbfgs_direction("
      "Tensor x, Tensor g, Tensor s_hist, Tensor y_hist, "
      "Tensor(a!) rho, Tensor gamma, Tensor shrink, int n_trials) "
      "-> (Tensor, Tensor, Tensor)",
      TMOL_FN(&lbfgs_direction));
  m.def(
      "lbfgs_update("
      "Tensor(a!) x, Tensor(b!) f, Tensor(c!) g, "
      "Tensor(d!) s_hist, Tensor(e!) y_hist, Tensor(f!) rho, "
      "Tensor(g!) gamma, Tensor(h!) shrink, Tensor(i!) small, "
      "Tensor(j!) active, Tensor trial_x, Tensor trial_f, Tensor trial_g, "
      "Tensor alpha, Tensor gd, float c1, float atol, int patience) "
      "-> Tensor(j!)",
      TMOL_FN(&lbfgs_update));
  m.def(
      "lbfgs_direction_ring("
      "Tensor x, Tensor g, Tensor s_hist, Tensor y_hist, Tensor rho, "
      "Tensor(a!) hist_state, Tensor(b!) pose_scalars, "
      "Tensor(c!) trial_x, Tensor(d!) alpha) -> ()",
      TMOL_FN(&lbfgs_direction_ring));
  m.def(
      "lbfgs_update_ring("
      "Tensor(a!) x, Tensor(b!) g, "
      "Tensor(c!) s_hist, Tensor(d!) y_hist, Tensor(e!) rho, "
      "Tensor(f!) hist_state, Tensor(g!) pose_scalars, "
      "Tensor(h!) small, Tensor(i!) active, "
      "Tensor trial_x, Tensor trial_f, Tensor trial_g, "
      "Tensor alpha, float c1, float atol, int patience) -> ()",
      TMOL_FN(&lbfgs_update_ring));
  m.def("greedy_diverse_mask", TMOL_FN(&greedy_diverse_mask));
}

}  // namespace tmol::dock
