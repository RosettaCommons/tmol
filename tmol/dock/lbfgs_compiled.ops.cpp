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

namespace tmol {
namespace dock {

using tmol::native::Tensor;
ContextManager mgr;

namespace {

int64_t element_size_bytes(tmol::native::ScalarType st) {
  switch (st) {
    case tmol::native::ScalarType::Bool:
    case tmol::native::ScalarType::Byte:
    case tmol::native::ScalarType::Char:
      return 1;
    case tmol::native::ScalarType::Short:
    case tmol::native::ScalarType::Half:
    case tmol::native::ScalarType::BFloat16:
      return 2;
    case tmol::native::ScalarType::Int:
    case tmol::native::ScalarType::Float:
      return 4;
    default:
      return 8;
  }
}

struct StrideDim {
  int64_t abs_stride;
  int64_t size;
  int64_t stride;
};

bool block_has_internal_overlap(StrideDim const* block, size_t n_dims) {
  if (n_dims <= 1) return false;
  if (n_dims == 2) {
    int64_t const s0 = block[0].abs_stride;
    int64_t const n0 = block[0].size;
    int64_t const s1 = block[1].abs_stride;
    int64_t const n1 = block[1].size;
    int64_t const g = std::gcd(s0, s1);
    return (s1 / g) < n0 && (s0 / g) < n1;
  }
  for (size_t i = 0; i < n_dims; ++i) {
    int64_t const s0 = block[i].abs_stride;
    int64_t const n0 = block[i].size;
    for (size_t j = i + 1; j < n_dims; ++j) {
      int64_t const s1 = block[j].abs_stride;
      int64_t const n1 = block[j].size;
      int64_t const g = std::gcd(s0, s1);
      if ((s1 / g) < n0 && (s0 / g) < n1) return true;
    }
  }
  std::vector<int64_t> suffix_gcd(n_dims, 0);
  suffix_gcd[n_dims - 1] = block[n_dims - 1].abs_stride;
  for (size_t i = n_dims - 1; i-- > 0;) {
    suffix_gcd[i] = std::gcd(block[i].abs_stride, suffix_gcd[i + 1]);
  }
  std::vector<__int128> inner_offsets;
  inner_offsets.push_back(0);
  int64_t inner_numel = 1;
  for (size_t k = 1; k < n_dims; ++k) {
    int64_t const sz = block[k - 1].size;
    if (sz > 4096 / inner_numel) break;
    inner_numel *= sz;
    __int128 const st = static_cast<__int128>(block[k - 1].stride);
    size_t const prev = inner_offsets.size();
    inner_offsets.resize(prev * static_cast<size_t>(sz));
    for (int64_t j = sz - 1; j >= 0; --j) {
      __int128 const delta = static_cast<__int128>(j) * st;
      for (size_t p = 0; p < prev; ++p) {
        inner_offsets[static_cast<size_t>(j) * prev + p] =
            inner_offsets[p] + delta;
      }
    }
    int64_t const g = suffix_gcd[k];
    if (inner_numel <= g) {
      std::vector<int64_t> residues;
      residues.reserve(inner_offsets.size());
      __int128 const g128 = static_cast<__int128>(g);
      for (__int128 const o : inner_offsets) {
        int64_t r = static_cast<int64_t>(o % g128);
        if (r < 0) r += g;
        residues.push_back(r);
      }
      std::sort(residues.begin(), residues.end());
      if (std::adjacent_find(residues.begin(), residues.end())
          == residues.end()) {
        return block_has_internal_overlap(block + k, n_dims - k);
      }
    }
  }
  int64_t block_numel = 1;
  bool too_large = false;
  for (size_t i = 0; i < n_dims; ++i) {
    if (block[i].size > 65536 / block_numel) {
      too_large = true;
      break;
    }
    block_numel *= block[i].size;
  }
  if (too_large) {
    for (size_t outer_idx = 0; outer_idx < n_dims; ++outer_idx) {
      int64_t const s_outer = block[outer_idx].abs_stride;
      int64_t const limit = std::min<int64_t>(4096, s_outer);
      int64_t rest_numel = 1;
      bool fits = true;
      for (size_t i = 0; i < n_dims; ++i) {
        if (i == outer_idx) continue;
        if (block[i].size > limit / rest_numel) {
          fits = false;
          break;
        }
        rest_numel *= block[i].size;
      }
      if (!fits) continue;
      std::vector<__int128> rest_offsets;
      rest_offsets.reserve(static_cast<size_t>(rest_numel));
      rest_offsets.push_back(0);
      for (size_t i = 0; i < n_dims; ++i) {
        if (i == outer_idx) continue;
        int64_t const sz = block[i].size;
        __int128 const st = static_cast<__int128>(block[i].stride);
        size_t const prev = rest_offsets.size();
        rest_offsets.resize(prev * static_cast<size_t>(sz));
        for (int64_t j = sz - 1; j >= 0; --j) {
          __int128 const delta = static_cast<__int128>(j) * st;
          for (size_t p = 0; p < prev; ++p) {
            rest_offsets[static_cast<size_t>(j) * prev + p] =
                rest_offsets[p] + delta;
          }
        }
      }
      std::vector<int64_t> residues;
      residues.reserve(rest_offsets.size());
      __int128 const s128 = static_cast<__int128>(s_outer);
      for (__int128 const o : rest_offsets) {
        int64_t r = static_cast<int64_t>(o % s128);
        if (r < 0) r += s_outer;
        residues.push_back(r);
      }
      std::sort(residues.begin(), residues.end());
      if (std::adjacent_find(residues.begin(), residues.end())
          == residues.end()) {
        return false;
      }
    }
    return true;
  }
  std::vector<__int128> offsets;
  offsets.reserve(static_cast<size_t>(block_numel));
  offsets.push_back(0);
  for (size_t i = 0; i < n_dims; ++i) {
    int64_t const sz = block[i].size;
    __int128 const st = static_cast<__int128>(block[i].stride);
    size_t const prev = offsets.size();
    offsets.resize(prev * static_cast<size_t>(sz));
    for (int64_t k = sz - 1; k >= 0; --k) {
      __int128 const delta = static_cast<__int128>(k) * st;
      for (size_t p = 0; p < prev; ++p) {
        offsets[static_cast<size_t>(k) * prev + p] = offsets[p] + delta;
      }
    }
  }
  std::sort(offsets.begin(), offsets.end());
  return std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end();
}

bool has_internal_overlap(Tensor const& t) {
  if (t.numel() <= 1 || t.is_contiguous()) return false;
  std::vector<StrideDim> dims;
  dims.reserve(t.dim());
  for (int64_t d = 0; d < t.dim(); ++d) {
    int64_t const sz = t.size(d);
    if (sz > 1) {
      int64_t const st = t.stride(d);
      if (st == 0 || st == std::numeric_limits<int64_t>::min()) return true;
      dims.push_back({std::llabs(st), sz, st});
    }
  }
  size_t const m = dims.size();
  if (m <= 1) return false;
  std::sort(
      dims.begin(), dims.end(), [](StrideDim const& a, StrideDim const& b) {
        if (a.abs_stride != b.abs_stride) return a.abs_stride < b.abs_stride;
        return a.size < b.size;
      });
  std::vector<__int128> prefix_span(m + 1, 0);
  for (size_t i = 0; i < m; ++i) {
    prefix_span[i + 1] =
        prefix_span[i]
        + static_cast<__int128>(dims[i].size - 1) * dims[i].abs_stride;
  }
  std::vector<int64_t> suffix_gcd(m, 0);
  suffix_gcd[m - 1] = dims[m - 1].abs_stride;
  for (size_t i = m - 1; i-- > 0;) {
    suffix_gcd[i] = std::gcd(dims[i].abs_stride, suffix_gcd[i + 1]);
  }
  // Split wherever outer strides' GCD exceeds inner span (subsumes outer-dim
  // peeling).
  size_t start = 0;
  for (size_t k = 1; k < m; ++k) {
    if (static_cast<__int128>(suffix_gcd[k]) > prefix_span[k]) {
      if (block_has_internal_overlap(dims.data() + start, k - start)) {
        return true;
      }
      start = k;
    }
  }
  return block_has_internal_overlap(dims.data() + start, m - start);
}

struct TensorSpan {
  bool valid;
  __int128 lo;
  __int128 hi;
  decltype(std::declval<Tensor const&>().device()) device;
};

TensorSpan compute_tensor_span(Tensor const& t) {
  auto const dev = t.device();
  int64_t const n = t.numel();
  if (n == 0) return {false, 0, 0, dev};
  __int128 const elem = element_size_bytes(t.scalar_type());
  __int128 const base =
      static_cast<__int128>(reinterpret_cast<std::uintptr_t>(t.data_ptr()));
  __int128 lo_byte = 0;
  __int128 hi_byte = 0;
  if (t.is_contiguous()) {
    lo_byte = base;
    hi_byte = base + static_cast<__int128>(n) * elem;
  } else {
    __int128 lo = 0, hi = 0;
    for (int64_t d = 0; d < t.dim(); ++d) {
      int64_t const sz = t.size(d);
      if (sz > 1) {
        __int128 const span =
            static_cast<__int128>(sz - 1) * static_cast<__int128>(t.stride(d));
        if (span < 0) {
          lo += span;
        } else {
          hi += span;
        }
      }
    }
    lo_byte = base + lo * elem;
    hi_byte = base + (hi + 1) * elem;
  }
  TORCH_CHECK(
      lo_byte >= 0
          && hi_byte <= static_cast<__int128>(
                            std::numeric_limits<std::uintptr_t>::max())
                            + 1,
      "tensor byte span out of address range");
  return {true, lo_byte, hi_byte, dev};
}

bool tensors_overlap_periodic(Tensor const& a, Tensor const& b) {
  struct ByteDim {
    uint64_t abs_bs;
    __int128 bs;
    int64_t sz;
  };
  uint64_t const elem_a =
      static_cast<uint64_t>(element_size_bytes(a.scalar_type()));
  uint64_t const elem_b =
      static_cast<uint64_t>(element_size_bytes(b.scalar_type()));
  std::vector<ByteDim> dims_a, dims_b;
  std::vector<uint64_t> pos_strides;
  auto collect_dims =
      [&](Tensor const& t, uint64_t elem, std::vector<ByteDim>& out) -> bool {
    out.reserve(t.dim());
    for (int64_t d = 0; d < t.dim(); ++d) {
      int64_t const sz = t.size(d);
      if (sz > 1) {
        int64_t const st = t.stride(d);
        if (st == std::numeric_limits<int64_t>::min()) return false;
        uint64_t const abs_st = static_cast<uint64_t>(std::llabs(st));
        if (abs_st > std::numeric_limits<uint64_t>::max() / elem) return false;
        uint64_t const abs_bs = abs_st * elem;
        __int128 const bs =
            static_cast<__int128>(st) * static_cast<__int128>(elem);
        out.push_back({abs_bs, bs, sz});
        if (abs_bs > 0) pos_strides.push_back(abs_bs);
      }
    }
    return true;
  };
  if (!collect_dims(a, elem_a, dims_a) || !collect_dims(b, elem_b, dims_b)) {
    return true;
  }
  if (pos_strides.empty()) return true;
  std::sort(pos_strides.begin(), pos_strides.end());
  pos_strides.erase(
      std::unique(pos_strides.begin(), pos_strides.end()), pos_strides.end());
  __int128 const base_a =
      static_cast<__int128>(reinterpret_cast<std::uintptr_t>(a.data_ptr()));
  __int128 const base_b =
      static_cast<__int128>(reinterpret_cast<std::uintptr_t>(b.data_ptr()));
  uint64_t prev_period = 0;
  for (size_t idx = 0; idx < pos_strides.size(); ++idx) {
    uint64_t period = 0;
    for (size_t k = idx; k < pos_strides.size(); ++k) {
      period = std::gcd(period, pos_strides[k]);
    }
    if (period == 0 || period == prev_period) continue;
    prev_period = period;
    __int128 const p128 = static_cast<__int128>(period);
    __int128 inner_lo_a = 0;
    __int128 inner_hi_a = static_cast<__int128>(elem_a);
    for (auto const& d : dims_a) {
      if (d.abs_bs % period != 0) {
        __int128 const span = static_cast<__int128>(d.sz - 1) * d.bs;
        if (span < 0) {
          inner_lo_a += span;
        } else {
          inner_hi_a += span;
        }
      }
    }
    __int128 const width_a = inner_hi_a - inner_lo_a;
    if (width_a >= p128) continue;
    __int128 inner_lo_b = 0;
    __int128 inner_hi_b = static_cast<__int128>(elem_b);
    for (auto const& d : dims_b) {
      if (d.abs_bs % period != 0) {
        __int128 const span = static_cast<__int128>(d.sz - 1) * d.bs;
        if (span < 0) {
          inner_lo_b += span;
        } else {
          inner_hi_b += span;
        }
      }
    }
    __int128 const width_b = inner_hi_b - inner_lo_b;
    if (width_a + width_b > p128) continue;
    __int128 delta = ((base_b + inner_lo_b) - (base_a + inner_lo_a)) % p128;
    if (delta < 0) delta += p128;
    if (delta >= width_a && (p128 - delta) >= width_b) {
      return false;
    }
  }
  auto effective_numel = [](std::vector<ByteDim> const& dims) -> int64_t {
    int64_t n = 1;
    for (auto const& d : dims) {
      if (d.abs_bs > 0) {
        if (d.sz > 4096 / n) return 4097;
        n *= d.sz;
      }
    }
    return n;
  };
  int64_t const na = effective_numel(dims_a);
  int64_t const nb = effective_numel(dims_b);
  if (na <= 4096 && nb <= 4096 && na * nb <= 4096) {
    auto collect_ptrs =
        [](__int128 base, std::vector<ByteDim> const& dims, int64_t n) {
          std::vector<__int128> ptrs;
          ptrs.reserve(static_cast<size_t>(n));
          ptrs.push_back(base);
          for (auto const& d : dims) {
            if (d.abs_bs == 0) continue;
            size_t const prev = ptrs.size();
            ptrs.resize(prev * static_cast<size_t>(d.sz));
            for (int64_t k = d.sz - 1; k >= 0; --k) {
              __int128 const delta = static_cast<__int128>(k) * d.bs;
              for (size_t p = 0; p < prev; ++p) {
                ptrs[static_cast<size_t>(k) * prev + p] = ptrs[p] + delta;
              }
            }
          }
          std::sort(ptrs.begin(), ptrs.end());
          return ptrs;
        };
    auto const ptrs_a = collect_ptrs(base_a, dims_a, na);
    auto const ptrs_b = collect_ptrs(base_b, dims_b, nb);
    __int128 const ea = static_cast<__int128>(elem_a);
    __int128 const eb = static_cast<__int128>(elem_b);
    size_t ia = 0, ib = 0;
    while (ia < ptrs_a.size() && ib < ptrs_b.size()) {
      __int128 const a_lo = ptrs_a[ia];
      __int128 const b_lo = ptrs_b[ib];
      if (a_lo + ea <= b_lo) {
        ++ia;
      } else if (b_lo + eb <= a_lo) {
        ++ib;
      } else {
        return true;
      }
    }
    return false;
  }
  return true;
}

bool spans_may_overlap(TensorSpan const& a, TensorSpan const& b) {
  return a.valid && b.valid && a.device == b.device && a.lo < b.hi
         && b.lo < a.hi;
}

bool tensors_overlap(
    Tensor const& a,
    TensorSpan const& sa,
    Tensor const& b,
    TensorSpan const& sb) {
  if (!spans_may_overlap(sa, sb)) return false;
  return tensors_overlap_periodic(a, b);
}

void check_same_device_dtype(
    Tensor const& ref,
    Tensor const& t,
    char const* op,
    char const* name,
    tmol::native::ScalarType expected_dtype) {
  TORCH_CHECK(
      t.device() == ref.device(),
      op,
      ": ",
      name,
      " must be on the same device as x");
  TORCH_CHECK(
      t.scalar_type() == expected_dtype,
      op,
      ": ",
      name,
      " has mismatched dtype");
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
  TORCH_CHECK(n_trials > 0, "n_trials must be positive");
  TORCH_CHECK(x.dim() == 2, "lbfgs_direction: x must be 2D [pose, dof]");
  int64_t const n_poses = x.size(0);
  int64_t const n_dofs = x.size(1);
  TORCH_CHECK(
      n_poses <= std::numeric_limits<int>::max()
          && n_dofs <= std::numeric_limits<int>::max()
          && n_trials <= std::numeric_limits<int>::max(),
      "lbfgs_direction: dimension exceeds 32-bit index range");
  TORCH_CHECK(
      g.dim() == 2 && g.size(0) == n_poses && g.size(1) == n_dofs,
      "lbfgs_direction: g must match x shape [pose, dof]");
  TORCH_CHECK(
      s_hist.dim() == 3 && s_hist.size(0) == n_poses
          && s_hist.size(2) == n_dofs,
      "lbfgs_direction: s_hist must have shape [pose, history, dof]");
  int64_t const history = s_hist.size(1);
  TORCH_CHECK(history <= MAX_HISTORY, "L-BFGS history is too long");
  TORCH_CHECK(
      y_hist.dim() == 3 && y_hist.size(0) == n_poses
          && y_hist.size(1) == history && y_hist.size(2) == n_dofs,
      "lbfgs_direction: y_hist must match s_hist shape");
  TORCH_CHECK(
      rho.dim() == 2 && rho.size(0) == n_poses && rho.size(1) == history,
      "lbfgs_direction: rho must have shape [pose, history]");
  TORCH_CHECK(
      gamma.dim() == 1 && gamma.size(0) == n_poses,
      "lbfgs_direction: gamma must have shape [pose]");
  TORCH_CHECK(
      shrink.dim() == 1 && shrink.size(0) == n_poses,
      "lbfgs_direction: shrink must have shape [pose]");

  auto const ftype = x.scalar_type();
  check_same_device_dtype(x, g, "lbfgs_direction", "g", ftype);
  check_same_device_dtype(x, s_hist, "lbfgs_direction", "s_hist", ftype);
  check_same_device_dtype(x, y_hist, "lbfgs_direction", "y_hist", ftype);
  check_same_device_dtype(x, rho, "lbfgs_direction", "rho", ftype);
  check_same_device_dtype(x, gamma, "lbfgs_direction", "gamma", ftype);
  check_same_device_dtype(x, shrink, "lbfgs_direction", "shrink", ftype);

  TORCH_CHECK(
      !has_internal_overlap(rho),
      "lbfgs_direction: rho must be non-overlapping");
  TensorSpan const rho_span = compute_tensor_span(rho);
  std::array<Tensor const*, 6> const other_tensors = {
      &x, &g, &s_hist, &y_hist, &gamma, &shrink};
  for (Tensor const* other : other_tensors) {
    TensorSpan const other_span = compute_tensor_span(*other);
    TORCH_CHECK(
        !tensors_overlap(rho, rho_span, *other, other_span),
        "lbfgs_direction: rho must not overlap any other operand");
  }

#ifdef WITH_CUDA
  // TView drops the device index, so guard before CUDA dispatch.
  std::optional<tmol::native::CUDAGuard> guard;
  if (x.is_cuda()) guard.emplace(x.device());
#endif
  Tensor trial_x, alpha, gd;
  TMOL_DISPATCH_FLOATING_DEVICE(
      x.options(), "lbfgs_direction", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        auto result =
            LBFGSDispatch<score::common::DeviceOperations, Dev, Real>::
                direction(
                    mgr,
                    TCAST(x),
                    TCAST(g),
                    TCAST(s_hist),
                    TCAST(y_hist),
                    TCAST(rho),
                    TCAST(gamma),
                    TCAST(shrink),
                    n_trials);
        trial_x = std::get<0>(result).tensor;
        alpha = std::get<1>(result).tensor;
        gd = std::get<2>(result).tensor;
      }));
  return {trial_x, alpha, gd};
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
  TORCH_CHECK(x.dim() == 2, "lbfgs_update: x must be 2D [pose, dof]");
  int64_t const n_poses = x.size(0);
  int64_t const n_dofs = x.size(1);
  TORCH_CHECK(
      trial_f.dim() == 2 && trial_f.size(1) > 0, "n_trials must be positive");
  int64_t const n_trials = trial_f.size(1);
  TORCH_CHECK(
      n_poses <= std::numeric_limits<int>::max()
          && n_dofs <= std::numeric_limits<int>::max()
          && n_trials <= std::numeric_limits<int>::max(),
      "lbfgs_update: dimension exceeds 32-bit index range");
  TORCH_CHECK(
      trial_f.size(0) == n_poses && alpha.dim() == 2 && alpha.size(0) == n_poses
          && alpha.size(1) == n_trials && trial_x.dim() == 3
          && trial_x.size(0) == n_poses && trial_x.size(1) == n_trials
          && trial_x.size(2) == n_dofs && trial_g.dim() == 3
          && trial_g.size(0) == n_poses && trial_g.size(1) == n_trials
          && trial_g.size(2) == n_dofs,
      "expected trial coordinates/gradients [pose, trial, dof] and "
      "energies/steps [pose, trial]");
  TORCH_CHECK(
      f.dim() == 1 && f.size(0) == n_poses,
      "lbfgs_update: f must have shape [pose]");
  TORCH_CHECK(
      g.dim() == 2 && g.size(0) == n_poses && g.size(1) == n_dofs,
      "lbfgs_update: g must match x shape [pose, dof]");
  TORCH_CHECK(
      s_hist.dim() == 3 && s_hist.size(0) == n_poses
          && s_hist.size(2) == n_dofs,
      "lbfgs_update: s_hist must have shape [pose, history, dof]");
  int64_t const history = s_hist.size(1);
  TORCH_CHECK(history <= MAX_HISTORY, "L-BFGS history is too long");
  TORCH_CHECK(
      y_hist.dim() == 3 && y_hist.size(0) == n_poses
          && y_hist.size(1) == history && y_hist.size(2) == n_dofs,
      "lbfgs_update: y_hist must match s_hist shape");
  TORCH_CHECK(
      rho.dim() == 2 && rho.size(0) == n_poses && rho.size(1) == history,
      "lbfgs_update: rho must have shape [pose, history]");
  TORCH_CHECK(
      gamma.dim() == 1 && gamma.size(0) == n_poses,
      "lbfgs_update: gamma must have shape [pose]");
  TORCH_CHECK(
      shrink.dim() == 1 && shrink.size(0) == n_poses,
      "lbfgs_update: shrink must have shape [pose]");
  TORCH_CHECK(
      small.dim() == 1 && small.size(0) == n_poses,
      "lbfgs_update: small must have shape [pose]");
  TORCH_CHECK(
      active.dim() == 1 && active.size(0) == n_poses,
      "lbfgs_update: active must have shape [pose]");
  TORCH_CHECK(
      gd.dim() == 1 && gd.size(0) == n_poses,
      "lbfgs_update: gd must have shape [pose]");

  auto const ftype = x.scalar_type();
  check_same_device_dtype(x, f, "lbfgs_update", "f", ftype);
  check_same_device_dtype(x, g, "lbfgs_update", "g", ftype);
  check_same_device_dtype(x, s_hist, "lbfgs_update", "s_hist", ftype);
  check_same_device_dtype(x, y_hist, "lbfgs_update", "y_hist", ftype);
  check_same_device_dtype(x, rho, "lbfgs_update", "rho", ftype);
  check_same_device_dtype(x, gamma, "lbfgs_update", "gamma", ftype);
  check_same_device_dtype(x, shrink, "lbfgs_update", "shrink", ftype);
  check_same_device_dtype(
      x, small, "lbfgs_update", "small", tmol::native::ScalarType::Long);
  check_same_device_dtype(
      x, active, "lbfgs_update", "active", tmol::native::ScalarType::Bool);
  check_same_device_dtype(x, trial_x, "lbfgs_update", "trial_x", ftype);
  check_same_device_dtype(x, trial_f, "lbfgs_update", "trial_f", ftype);
  check_same_device_dtype(x, trial_g, "lbfgs_update", "trial_g", ftype);
  check_same_device_dtype(x, alpha, "lbfgs_update", "alpha", ftype);
  check_same_device_dtype(x, gd, "lbfgs_update", "gd", ftype);

  std::array<Tensor const*, 15> const all_tensors = {
      &x,
      &f,
      &g,
      &s_hist,
      &y_hist,
      &rho,
      &gamma,
      &shrink,
      &small,
      &active,
      &trial_x,
      &trial_f,
      &trial_g,
      &alpha,
      &gd,
  };
  std::array<TensorSpan, 15> spans = {
      compute_tensor_span(*all_tensors[0]),
      compute_tensor_span(*all_tensors[1]),
      compute_tensor_span(*all_tensors[2]),
      compute_tensor_span(*all_tensors[3]),
      compute_tensor_span(*all_tensors[4]),
      compute_tensor_span(*all_tensors[5]),
      compute_tensor_span(*all_tensors[6]),
      compute_tensor_span(*all_tensors[7]),
      compute_tensor_span(*all_tensors[8]),
      compute_tensor_span(*all_tensors[9]),
      compute_tensor_span(*all_tensors[10]),
      compute_tensor_span(*all_tensors[11]),
      compute_tensor_span(*all_tensors[12]),
      compute_tensor_span(*all_tensors[13]),
      compute_tensor_span(*all_tensors[14]),
  };
  for (size_t i = 0; i < 10; ++i) {
    TORCH_CHECK(
        !has_internal_overlap(*all_tensors[i]),
        "lbfgs_update: mutable state tensors must be non-overlapping");
    for (size_t j = i + 1; j < all_tensors.size(); ++j) {
      TORCH_CHECK(
          !tensors_overlap(
              *all_tensors[i], spans[i], *all_tensors[j], spans[j]),
          "lbfgs_update: mutable state tensors must not alias other operands");
    }
  }

#ifdef WITH_CUDA
  // TView drops the device index, so guard before CUDA dispatch.
  std::optional<tmol::native::CUDAGuard> guard;
  if (x.is_cuda()) guard.emplace(x.device());
#endif
  TMOL_DISPATCH_FLOATING_DEVICE(
      x.options(), "lbfgs_update", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        LBFGSDispatch<score::common::DeviceOperations, Dev, Real>::update(
            mgr,
            TCAST(x),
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
            TCAST(gd),
            Real(c1),
            Real(atol),
            patience);
      }));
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
  TORCH_CHECK(x.dim() == 2, "lbfgs_direction_ring: x must be 2D [pose, dof]");
  int64_t const n_poses = x.size(0);
  int64_t const n_dofs = x.size(1);
  TORCH_CHECK(
      trial_x.dim() == 3 && trial_x.size(1) > 0, "n_trials must be positive");
  int64_t const n_trials = trial_x.size(1);
  TORCH_CHECK(
      n_poses <= std::numeric_limits<int>::max()
          && n_dofs <= std::numeric_limits<int>::max()
          && n_trials <= std::numeric_limits<int>::max(),
      "lbfgs_direction_ring: dimension exceeds 32-bit index range");
  TORCH_CHECK(
      g.dim() == 2 && g.size(0) == n_poses && g.size(1) == n_dofs,
      "lbfgs_direction_ring: g must match x shape [pose, dof]");
  TORCH_CHECK(
      s_hist.dim() == 3 && s_hist.size(0) == n_poses
          && s_hist.size(2) == n_dofs,
      "lbfgs_direction_ring: s_hist must have shape [pose, history, dof]");
  int64_t const history = s_hist.size(1);
  TORCH_CHECK(history <= MAX_HISTORY, "L-BFGS history is too long");
  TORCH_CHECK(
      y_hist.dim() == 3 && y_hist.size(0) == n_poses
          && y_hist.size(1) == history && y_hist.size(2) == n_dofs,
      "lbfgs_direction_ring: y_hist must match s_hist shape");
  TORCH_CHECK(
      rho.dim() == 2 && rho.size(0) == n_poses && rho.size(1) == history,
      "lbfgs_direction_ring: rho must have shape [pose, history]");
  TORCH_CHECK(
      hist_state.dim() == 2 && hist_state.size(0) == 2
          && hist_state.size(1) == n_poses,
      "lbfgs_direction_ring: hist_state must have shape [2, pose]");
  TORCH_CHECK(
      pose_scalars.dim() == 2 && pose_scalars.size(0) == 4
          && pose_scalars.size(1) == n_poses,
      "lbfgs_direction_ring: pose_scalars must have shape [4, pose]");
  TORCH_CHECK(
      trial_x.size(0) == n_poses && trial_x.size(2) == n_dofs
          && alpha.dim() == 2 && alpha.size(0) == n_poses
          && alpha.size(1) == n_trials,
      "lbfgs_direction_ring: output buffer shapes must match "
      "[pose, trial, dof] and [pose, trial]");

  auto const ftype = x.scalar_type();
  check_same_device_dtype(x, g, "lbfgs_direction_ring", "g", ftype);
  check_same_device_dtype(x, s_hist, "lbfgs_direction_ring", "s_hist", ftype);
  check_same_device_dtype(x, y_hist, "lbfgs_direction_ring", "y_hist", ftype);
  check_same_device_dtype(x, rho, "lbfgs_direction_ring", "rho", ftype);
  check_same_device_dtype(
      x,
      hist_state,
      "lbfgs_direction_ring",
      "hist_state",
      tmol::native::ScalarType::Int);
  check_same_device_dtype(
      x, pose_scalars, "lbfgs_direction_ring", "pose_scalars", ftype);
  check_same_device_dtype(x, trial_x, "lbfgs_direction_ring", "trial_x", ftype);
  check_same_device_dtype(x, alpha, "lbfgs_direction_ring", "alpha", ftype);

  // First 4 are mutable outputs/state: hist_state, pose_scalars, trial_x,
  // alpha.
  std::array<Tensor const*, 9> const all_tensors = {
      &hist_state,
      &pose_scalars,
      &trial_x,
      &alpha,
      &x,
      &g,
      &s_hist,
      &y_hist,
      &rho,
  };
  std::array<TensorSpan, 9> spans = {
      compute_tensor_span(*all_tensors[0]),
      compute_tensor_span(*all_tensors[1]),
      compute_tensor_span(*all_tensors[2]),
      compute_tensor_span(*all_tensors[3]),
      compute_tensor_span(*all_tensors[4]),
      compute_tensor_span(*all_tensors[5]),
      compute_tensor_span(*all_tensors[6]),
      compute_tensor_span(*all_tensors[7]),
      compute_tensor_span(*all_tensors[8]),
  };
  for (size_t i = 0; i < 4; ++i) {
    TORCH_CHECK(
        !has_internal_overlap(*all_tensors[i]),
        "lbfgs_direction_ring: mutable tensors must be non-overlapping");
    for (size_t j = i + 1; j < all_tensors.size(); ++j) {
      TORCH_CHECK(
          !tensors_overlap(
              *all_tensors[i], spans[i], *all_tensors[j], spans[j]),
          "lbfgs_direction_ring: mutable tensors must not alias other "
          "operands");
    }
  }

#ifdef WITH_CUDA
  std::optional<tmol::native::CUDAGuard> guard;
  if (x.is_cuda()) guard.emplace(x.device());
#endif
  TMOL_DISPATCH_FLOATING_DEVICE(
      x.options(), "lbfgs_direction_ring", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        LBFGSDispatch<score::common::DeviceOperations, Dev, Real>::
            direction_ring(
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
      }));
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
  TORCH_CHECK(x.dim() == 2, "lbfgs_update_ring: x must be 2D [pose, dof]");
  int64_t const n_poses = x.size(0);
  int64_t const n_dofs = x.size(1);
  TORCH_CHECK(
      trial_f.dim() == 2 && trial_f.size(1) > 0, "n_trials must be positive");
  int64_t const n_trials = trial_f.size(1);
  TORCH_CHECK(
      n_poses <= std::numeric_limits<int>::max()
          && n_dofs <= std::numeric_limits<int>::max()
          && n_trials <= std::numeric_limits<int>::max(),
      "lbfgs_update_ring: dimension exceeds 32-bit index range");
  TORCH_CHECK(
      trial_f.size(0) == n_poses && alpha.dim() == 2 && alpha.size(0) == n_poses
          && alpha.size(1) == n_trials && trial_x.dim() == 3
          && trial_x.size(0) == n_poses && trial_x.size(1) == n_trials
          && trial_x.size(2) == n_dofs && trial_g.dim() == 3
          && trial_g.size(0) == n_poses && trial_g.size(1) == n_trials
          && trial_g.size(2) == n_dofs,
      "expected trial coordinates/gradients [pose, trial, dof] and "
      "energies/steps [pose, trial]");
  TORCH_CHECK(
      g.dim() == 2 && g.size(0) == n_poses && g.size(1) == n_dofs,
      "lbfgs_update_ring: g must match x shape [pose, dof]");
  TORCH_CHECK(
      s_hist.dim() == 3 && s_hist.size(0) == n_poses
          && s_hist.size(2) == n_dofs,
      "lbfgs_update_ring: s_hist must have shape [pose, history, dof]");
  int64_t const history = s_hist.size(1);
  TORCH_CHECK(history <= MAX_HISTORY, "L-BFGS history is too long");
  TORCH_CHECK(
      y_hist.dim() == 3 && y_hist.size(0) == n_poses
          && y_hist.size(1) == history && y_hist.size(2) == n_dofs,
      "lbfgs_update_ring: y_hist must match s_hist shape");
  TORCH_CHECK(
      rho.dim() == 2 && rho.size(0) == n_poses && rho.size(1) == history,
      "lbfgs_update_ring: rho must have shape [pose, history]");
  TORCH_CHECK(
      hist_state.dim() == 2 && hist_state.size(0) == 2
          && hist_state.size(1) == n_poses,
      "lbfgs_update_ring: hist_state must have shape [2, pose]");
  TORCH_CHECK(
      pose_scalars.dim() == 2 && pose_scalars.size(0) == 4
          && pose_scalars.size(1) == n_poses,
      "lbfgs_update_ring: pose_scalars must have shape [4, pose]");
  TORCH_CHECK(
      small.dim() == 1 && small.size(0) == n_poses,
      "lbfgs_update_ring: small must have shape [pose]");
  TORCH_CHECK(
      active.dim() == 1 && active.size(0) == n_poses,
      "lbfgs_update_ring: active must have shape [pose]");

  auto const ftype = x.scalar_type();
  check_same_device_dtype(x, g, "lbfgs_update_ring", "g", ftype);
  check_same_device_dtype(x, s_hist, "lbfgs_update_ring", "s_hist", ftype);
  check_same_device_dtype(x, y_hist, "lbfgs_update_ring", "y_hist", ftype);
  check_same_device_dtype(x, rho, "lbfgs_update_ring", "rho", ftype);
  check_same_device_dtype(
      x,
      hist_state,
      "lbfgs_update_ring",
      "hist_state",
      tmol::native::ScalarType::Int);
  check_same_device_dtype(
      x, pose_scalars, "lbfgs_update_ring", "pose_scalars", ftype);
  check_same_device_dtype(
      x, small, "lbfgs_update_ring", "small", tmol::native::ScalarType::Long);
  check_same_device_dtype(
      x, active, "lbfgs_update_ring", "active", tmol::native::ScalarType::Bool);
  check_same_device_dtype(x, trial_x, "lbfgs_update_ring", "trial_x", ftype);
  check_same_device_dtype(x, trial_f, "lbfgs_update_ring", "trial_f", ftype);
  check_same_device_dtype(x, trial_g, "lbfgs_update_ring", "trial_g", ftype);
  check_same_device_dtype(x, alpha, "lbfgs_update_ring", "alpha", ftype);

  // First 9 are mutable state tensors.
  std::array<Tensor const*, 13> const all_tensors = {
      &x,
      &g,
      &s_hist,
      &y_hist,
      &rho,
      &hist_state,
      &pose_scalars,
      &small,
      &active,
      &trial_x,
      &trial_f,
      &trial_g,
      &alpha,
  };
  std::array<TensorSpan, 13> spans = {
      compute_tensor_span(*all_tensors[0]),
      compute_tensor_span(*all_tensors[1]),
      compute_tensor_span(*all_tensors[2]),
      compute_tensor_span(*all_tensors[3]),
      compute_tensor_span(*all_tensors[4]),
      compute_tensor_span(*all_tensors[5]),
      compute_tensor_span(*all_tensors[6]),
      compute_tensor_span(*all_tensors[7]),
      compute_tensor_span(*all_tensors[8]),
      compute_tensor_span(*all_tensors[9]),
      compute_tensor_span(*all_tensors[10]),
      compute_tensor_span(*all_tensors[11]),
      compute_tensor_span(*all_tensors[12]),
  };
  for (size_t i = 0; i < 9; ++i) {
    TORCH_CHECK(
        !has_internal_overlap(*all_tensors[i]),
        "lbfgs_update_ring: mutable state tensors must be non-overlapping");
    for (size_t j = i + 1; j < all_tensors.size(); ++j) {
      TORCH_CHECK(
          !tensors_overlap(
              *all_tensors[i], spans[i], *all_tensors[j], spans[j]),
          "lbfgs_update_ring: mutable state tensors must not alias other "
          "operands");
    }
  }

#ifdef WITH_CUDA
  std::optional<tmol::native::CUDAGuard> guard;
  if (x.is_cuda()) guard.emplace(x.device());
#endif
  TMOL_DISPATCH_FLOATING_DEVICE(
      x.options(), "lbfgs_update_ring", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        LBFGSDispatch<score::common::DeviceOperations, Dev, Real>::update_ring(
            mgr,
            TCAST(x),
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
            TCAST(alpha),
            Real(c1),
            Real(atol),
            patience);
      }));
}

Tensor greedy_diverse_mask(Tensor too_close) {
  TORCH_CHECK(
      too_close.dim() == 2 && too_close.size(0) == too_close.size(1),
      "too_close must be a square 2D tensor");
  TORCH_CHECK(
      too_close.scalar_type() == tmol::native::ScalarType::Bool,
      "too_close must have bool dtype");
  auto contiguous = too_close.contiguous();
  if (contiguous.is_cuda()) {
#ifdef WITH_CUDA
    tmol::native::CUDAGuard guard(contiguous.device());
    return DiversityDispatch<tmol::Device::CUDA>::greedy_diverse_mask(
               mgr, TCAST(contiguous))
        .tensor;
#else
    TORCH_CHECK(false, "greedy_diverse_mask: CUDA support was not compiled in");
#endif
  }
  return DiversityDispatch<tmol::Device::CPU>::greedy_diverse_mask(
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

}  // namespace dock
}  // namespace tmol
