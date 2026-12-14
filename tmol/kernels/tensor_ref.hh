// Framework-free tensor descriptors, workspace allocation, and typed views.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include <tmol/score/common/counting.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/unresolved_atom_types.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/TensorAccessor.h>

namespace tmol::kernels {

using tmol::Device;
using tmol::TView;
using tmol::portable::Vec;

enum class DType : uint8_t { F32, F64, I32, I64, I8, U8, Bool };

struct TensorRef {
  void* data = nullptr;
  int64_t shape[6] = {0, 0, 0, 0, 0, 0};
  uint8_t ndim = 0;
  DType dtype = DType::F32;

  size_t numel() const {
    constexpr size_t maximum = std::numeric_limits<size_t>::max();
    size_t n = 1;
    for (uint8_t i = 0; i < ndim; ++i) {
      if (shape[i] < 0)
        throw std::invalid_argument("TensorRef has negative dimension");
      size_t const d = size_t(shape[i]);
      if (d != 0 && n > maximum / d)
        throw std::overflow_error("TensorRef element count overflow");
      n *= d;
    }
    return n;
  }
  size_t itemsize() const {
    switch (dtype) {
      case DType::F32:
      case DType::I32:
        return 4;
      case DType::F64:
      case DType::I64:
        return 8;
      case DType::I8:
      case DType::U8:
      case DType::Bool:
        return 1;
    }
    return 1;
  }
  size_t size_bytes() const { return numel() * itemsize(); }
};

struct TensorSpan {
  const TensorRef* ptr = nullptr;
  size_t count = 0;
  const TensorRef& operator[](size_t i) const { return ptr[i]; }
  size_t size() const { return count; }
  bool empty() const { return count == 0; }
};

inline void check(bool ok, const char* msg = "invalid native kernel operands") {
  if (!ok) throw std::invalid_argument(msg);
}

inline double bitcast_double(int64_t bits) {
  double value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// Exact-alignment workspace (no trailing cache-line round-up), matching
// per-kernel XLA workspace size contracts.
struct PackedWorkspace {
  uint8_t* base = nullptr;
  size_t offset = 0;
  explicit PackedWorkspace(void* data = nullptr)
      : base(static_cast<uint8_t*>(data)) {}

  template <typename T>
  T* take(size_t count) {
    constexpr size_t maximum = std::numeric_limits<size_t>::max();
    if (offset > maximum - (alignof(T) - 1))
      throw std::overflow_error("native workspace alignment overflow");
    offset = (offset + alignof(T) - 1) & ~(alignof(T) - 1);
    if (count > (maximum - offset) / sizeof(T))
      throw std::overflow_error("native workspace extent overflow");
    T* out = base ? reinterpret_cast<T*>(base + offset) : nullptr;
    offset += count * sizeof(T);
    return out;
  }
  size_t size_bytes() const { return offset; }
};

struct ByteWorkspace {
  uint8_t* base = nullptr;
  size_t offset = 0;
  explicit ByteWorkspace(void* data = nullptr)
      : base(static_cast<uint8_t*>(data)) {}

  template <typename T>
  T* take(size_t count) {
    constexpr size_t maximum = std::numeric_limits<size_t>::max();
    size_t align = std::max<size_t>(alignof(T), 64);
    if (offset > maximum - (align - 1))
      throw std::overflow_error("native workspace alignment overflow");
    offset = (offset + align - 1) & ~(align - 1);
    T* out = base ? reinterpret_cast<T*>(base + offset) : nullptr;
    if (count > (maximum - offset) / sizeof(T))
      throw std::overflow_error("native workspace size overflow");
    offset += count * sizeof(T);
    return out;
  }
  size_t size_bytes() const {
    constexpr size_t maximum = std::numeric_limits<size_t>::max();
    if (offset > maximum - 63)
      throw std::overflow_error("native workspace size overflow");
    return (offset + 63) & ~size_t(63);
  }
};

template <typename T, size_t Rank, Device D>
TView<T, Rank, D> contiguous_view(void* data, const int64_t (&shape)[Rank]) {
  int64_t strides[Rank];
  int64_t stride = 1;
  for (int i = int(Rank) - 1; i >= 0; --i) {
    strides[i] = stride;
    stride *= shape[i];
  }
  return TView<T, Rank, D>(static_cast<T*>(data), shape, strides);
}

template <typename T>
struct ElemSpec;

template <>
struct ElemSpec<float> {
  static constexpr DType dtype = DType::F32;
  static constexpr int lanes = 1;
  static constexpr size_t align = alignof(float);
};
template <>
struct ElemSpec<double> {
  static constexpr DType dtype = DType::F64;
  static constexpr int lanes = 1;
  static constexpr size_t align = alignof(double);
};
template <>
struct ElemSpec<int32_t> {
  static constexpr DType dtype = DType::I32;
  static constexpr int lanes = 1;
  static constexpr size_t align = alignof(int32_t);
};
template <>
struct ElemSpec<int64_t> {
  static constexpr DType dtype = DType::I64;
  static constexpr int lanes = 1;
  static constexpr size_t align = alignof(int64_t);
};
template <>
struct ElemSpec<int8_t> {
  static constexpr DType dtype = DType::I8;
  static constexpr int lanes = 1;
  static constexpr size_t align = 1;
};
template <>
struct ElemSpec<uint8_t> {
  static constexpr DType dtype = DType::U8;
  static constexpr int lanes = 1;
  static constexpr size_t align = 1;
};
template <>
struct ElemSpec<bool> {
  static_assert(sizeof(bool) == 1);
  static constexpr DType dtype = DType::Bool;
  static constexpr int lanes = 1;
  static constexpr size_t align = 1;
};
template <typename T, int N>
struct ElemSpec<Vec<T, N>> {
  static constexpr DType dtype = ElemSpec<T>::dtype;
  static constexpr int lanes = N;
  static constexpr size_t align = alignof(T);
};
template <>
struct ElemSpec<tmol::UnresolvedAtomID<int32_t>> {
  static_assert(sizeof(tmol::UnresolvedAtomID<int32_t>) == 3 * sizeof(int32_t));
  static constexpr DType dtype = DType::I32;
  static constexpr int lanes = 3;
  static constexpr size_t align = alignof(int32_t);
};

#define TMOL_KERNEL_ELEM(TYPE, SCALAR, LANES)                \
  template <>                                                \
  struct ElemSpec<TYPE> {                                    \
    static_assert(sizeof(TYPE) == (LANES) * sizeof(SCALAR)); \
    static constexpr DType dtype = ElemSpec<SCALAR>::dtype;  \
    static constexpr int lanes = (LANES);                    \
    static constexpr size_t align = ElemSpec<SCALAR>::align; \
  }

#define TMOL_KERNEL_ELEM_T(TYPE, LANES)                          \
  template <typename Real>                                       \
  struct ElemSpec<TYPE<Real>> {                                  \
    static_assert(sizeof(TYPE<Real>) == (LANES) * sizeof(Real)); \
    static constexpr DType dtype = ElemSpec<Real>::dtype;        \
    static constexpr int lanes = (LANES);                        \
    static constexpr size_t align = alignof(Real);               \
  }

inline void require_shape(
    const TensorRef& b, DType dtype, std::initializer_list<int64_t> dims) {
  check(
      b.dtype == dtype && size_t(b.ndim) == dims.size(),
      "native kernel buffer dtype/rank mismatch");
  size_t i = 0;
  for (int64_t d : dims) {
    check(
        b.shape[i] >= 0 && (d < 0 || b.shape[i] == d)
            && b.shape[i] <= INT32_MAX,
        "native kernel buffer shape mismatch");
    ++i;
  }
  check(
      b.data != nullptr || b.numel() == 0,
      "native kernel buffer null data pointer");
}

inline void require_i64_shape(
    const TensorRef& b, std::initializer_list<int64_t> dims) {
  size_t rank = dims.size();
  if (b.dtype == DType::I64) {
    check(size_t(b.ndim) == rank, "i64 buffer rank mismatch");
  } else {
    check(
        b.dtype == DType::U8 && size_t(b.ndim) == rank + 1
            && b.shape[rank] == 8,
        "i64 buffer must be int64[...] or u8[..., 8]");
  }
  size_t i = 0;
  for (int64_t d : dims) {
    check(
        b.shape[i] >= 0 && (d < 0 || b.shape[i] == d)
            && b.shape[i] <= INT32_MAX,
        "i64 buffer shape mismatch");
    ++i;
  }
  check(b.data != nullptr || b.numel() == 0, "i64 buffer null data pointer");
  if (b.data != nullptr)
    check(
        reinterpret_cast<uintptr_t>(b.data) % alignof(int64_t) == 0,
        "i64 buffer alignment mismatch");
}

inline void require_workspace(const TensorRef& b, size_t bytes) {
  check(
      b.dtype == DType::U8 && b.ndim == 1 && b.shape[0] >= 0
          && b.size_bytes() == bytes && (b.data != nullptr || bytes == 0)
          && (b.data == nullptr
              || reinterpret_cast<uintptr_t>(b.data) % alignof(double) == 0),
      "native workspace size, dtype or alignment mismatch");
}

inline DType require_real(
    const TensorRef& b, const char* msg = "native kernel requires float32/64") {
  check(b.dtype == DType::F32 || b.dtype == DType::F64, msg);
  return b.dtype;
}

template <typename T, size_t Rank, Device D, PtrTag P = PtrTag::Restricted>
TView<T, Rank, D, P> ref_view(const TensorRef& b) {
  static_assert(Rank <= 6, "TensorRef supports at most 6 dimensions");
  int64_t shape[Rank];
  for (size_t i = 0; i < Rank; ++i) shape[i] = b.shape[i];
  int64_t strides[Rank];
  int64_t stride = 1;
  for (int i = int(Rank) - 1; i >= 0; --i) {
    strides[i] = stride;
    stride *= shape[i];
  }
  return TView<T, Rank, D, P>(static_cast<T*>(b.data), shape, strides);
}

inline void check_ref(
    const TensorRef& b,
    DType dtype,
    const int64_t* dims,
    size_t ndims,
    int lanes = 1,
    size_t align = 1) {
  size_t extra = size_t(lanes > 1);
  check(
      b.dtype == dtype && size_t(b.ndim) == ndims + extra,
      "native kernel buffer dtype/rank mismatch");
  for (size_t i = 0; i < ndims; ++i)
    check(
        b.shape[i] >= 0 && (dims[i] < 0 || b.shape[i] == dims[i])
            && b.shape[i] <= INT32_MAX,
        "native kernel buffer shape mismatch");
  if (lanes > 1)
    check(b.shape[ndims] == lanes, "native kernel vector width mismatch");
  check(
      b.data != nullptr || b.numel() == 0,
      "native kernel buffer null data pointer");
  if (align > 1 && b.data != nullptr)
    check(
        reinterpret_cast<uintptr_t>(b.data) % align == 0,
        "native kernel buffer alignment mismatch");
}

template <typename T>
struct IsDualPoly : std::false_type {};

template <Device D>
struct CheckedRef {
  TensorRef ref;
  int64_t dims[6] = {};
  uint8_t ndims = 0;
  bool check_dims = false;

  template <typename T, size_t R, PtrTag P = PtrTag::Restricted>
  operator TView<T, R, D, P>() const {
    check(!check_dims || ndims == R, "native kernel buffer rank mismatch");
    if constexpr (IsDualPoly<T>::value) {
      check(size_t(ref.ndim) == R + 1, "poly buffer rank mismatch");
      if (ref.dtype == DType::F64) {
        check(ref.shape[R] == 48, "poly f64 buffer requires 48 lanes");
      } else {
        check(
            ref.dtype == DType::U8 && ref.shape[R] == 48 * 8,
            "poly buffer must be f64[..., 48] or u8[..., 384]");
      }
      for (size_t i = 0; i < R; ++i)
        check(
            ref.shape[i] >= 0
                && (!check_dims || dims[i] < 0 || ref.shape[i] == dims[i])
                && ref.shape[i] <= INT32_MAX,
            "poly buffer shape mismatch");
      check(
          ref.data != nullptr || ref.numel() == 0,
          "non-empty poly buffer has null data");
      if (ref.data != nullptr)
        check(
            reinterpret_cast<uintptr_t>(ref.data) % alignof(double) == 0,
            "poly buffer misaligned");
      return ref_view<T, R, D, P>(ref);
    } else if constexpr (ElemSpec<T>::dtype == DType::I64) {
      using S = ElemSpec<T>;
      constexpr size_t extra = size_t(S::lanes > 1);
      if (ref.dtype == DType::I64) {
        check(size_t(ref.ndim) == R + extra, "i64 buffer rank mismatch");
      } else {
        check(
            ref.dtype == DType::U8 && size_t(ref.ndim) == R + extra + 1
                && ref.shape[R + extra] == 8,
            "i64 buffer must be int64[...] or u8[..., 8]");
      }
      for (size_t i = 0; i < R; ++i)
        check(
            ref.shape[i] >= 0
                && (!check_dims || dims[i] < 0 || ref.shape[i] == dims[i])
                && ref.shape[i] <= INT32_MAX,
            "i64 buffer shape mismatch");
      if constexpr (S::lanes > 1)
        check(ref.shape[R] == S::lanes, "native kernel vector width mismatch");
      check(
          ref.data != nullptr || ref.numel() == 0,
          "non-empty i64 buffer has null data");
      if (ref.data != nullptr)
        check(
            reinterpret_cast<uintptr_t>(ref.data) % S::align == 0,
            "i64 buffer misaligned");
      return ref_view<T, R, D, P>(ref);
    } else {
      using S = ElemSpec<T>;
      if (check_dims) {
        check_ref(ref, S::dtype, dims, R, S::lanes, S::align);
      } else {
        int64_t wild[6] = {-1, -1, -1, -1, -1, -1};
        check_ref(ref, S::dtype, wild, R, S::lanes, S::align);
      }
      return ref_view<T, R, D, P>(ref);
    }
  }
};

template <Device D>
struct Views {
  TensorSpan span;

  CheckedRef<D> operator()(size_t idx) const {
    check(idx < span.count, "native kernel operand index out of range");
    return {span[idx], {}, 0, false};
  }
  CheckedRef<D> operator()(
      size_t idx, std::initializer_list<int64_t> dims) const {
    check(idx < span.count, "native kernel operand index out of range");
    check(dims.size() <= 6, "native kernel rank exceeds 6");
    CheckedRef<D> r{span[idx], {}, uint8_t(dims.size()), true};
    size_t i = 0;
    for (int64_t d : dims) r.dims[i++] = d;
    return r;
  }
  const TensorRef& operator[](size_t idx) const {
    check(idx < span.count, "native kernel operand index out of range");
    return span[idx];
  }
  size_t size() const { return span.count; }

  template <typename T, size_t Rank>
  TView<T, Rank, D> v(size_t idx, std::initializer_list<int64_t> dims) const {
    return (*this)(idx, dims);
  }
  template <typename T, size_t Rank>
  TView<T, Rank, D> v(size_t idx) const {
    return (*this)(idx);
  }
  template <size_t Rank = 1>
  TView<int64_t, Rank, D> w(
      size_t idx, std::initializer_list<int64_t> dims) const {
    return i64_v<Rank>(idx, dims);
  }
  template <size_t Rank = 1>
  TView<int64_t, Rank, D> w(size_t idx) const {
    check(idx < span.count, "native kernel operand index out of range");
    return CheckedRef<D>{span[idx], {}, 0, false};
  }

  template <typename T, size_t Rank>
  TView<T, Rank, D> poly_v(
      size_t idx, std::initializer_list<int64_t> dims) const {
    // Accept either double[..., 48] (Torch) or uint8[..., 384] (JAX).
    check(idx < span.count && dims.size() == Rank, "invalid poly operand");
    const auto& b = span[idx];
    check(size_t(b.ndim) == Rank + 1, "poly buffer rank mismatch");
    if (b.dtype == DType::F64) {
      check(b.shape[Rank] == 48, "poly f64 buffer requires 48 lanes");
    } else {
      check(
          b.dtype == DType::U8 && b.shape[Rank] == 48 * 8,
          "poly buffer must be f64[..., 48] or u8[..., 384]");
    }
    int64_t shape[Rank];
    auto it = dims.begin();
    for (size_t i = 0; i < Rank; ++i, ++it) {
      check(
          b.shape[i] >= 0 && (*it < 0 || b.shape[i] == *it)
              && b.shape[i] <= INT32_MAX,
          "poly buffer shape mismatch");
      shape[i] = b.shape[i];
    }
    check(
        b.data != nullptr || b.numel() == 0,
        "non-empty poly buffer has null data");
    if (b.data != nullptr)
      check(
          reinterpret_cast<uintptr_t>(b.data) % alignof(double) == 0,
          "poly buffer misaligned");
    return contiguous_view<T, Rank, D>(b.data, shape);
  }

  template <size_t Rank>
  TView<int64_t, Rank, D> i64_v(
      size_t idx, std::initializer_list<int64_t> dims) const {
    // Accept either int64[...] or JAX x64=False opaque uint8[..., 8].
    check(idx < span.count && dims.size() == Rank, "invalid i64 operand");
    const auto& b = span[idx];
    if (b.dtype == DType::I64) {
      check(size_t(b.ndim) == Rank, "i64 buffer rank mismatch");
    } else {
      check(
          b.dtype == DType::U8 && size_t(b.ndim) == Rank + 1
              && b.shape[Rank] == 8,
          "i64 buffer must be int64[...] or u8[..., 8]");
    }
    int64_t shape[Rank];
    auto it = dims.begin();
    for (size_t i = 0; i < Rank; ++i, ++it) {
      check(
          b.shape[i] >= 0 && (*it < 0 || b.shape[i] == *it)
              && b.shape[i] <= INT32_MAX,
          "i64 buffer shape mismatch");
      shape[i] = b.shape[i];
    }
    check(
        b.data != nullptr || b.numel() == 0,
        "non-empty i64 buffer has null data");
    if (b.data != nullptr)
      check(
          reinterpret_cast<uintptr_t>(b.data) % alignof(int64_t) == 0,
          "i64 buffer misaligned");
    return contiguous_view<int64_t, Rank, D>(b.data, shape);
  }
};

template <typename F>
decltype(auto) dispatch_real(DType dtype, F&& fn) {
  if (dtype == DType::F32) return fn(float{});
  if (dtype == DType::F64) return fn(double{});
  throw std::invalid_argument("native kernel requires float32 or float64");
}

template <typename F>
decltype(auto) dispatch_real_bool(DType dtype, bool flag, F&& fn) {
  return dispatch_real(dtype, [&](auto real) -> decltype(auto) {
    if (flag) return fn(real, std::true_type{});
    return fn(real, std::false_type{});
  });
}

}  // namespace tmol::kernels
