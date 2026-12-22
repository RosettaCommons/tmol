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
#include <utility>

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

inline size_t dtype_bytes(DType dtype) {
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
  throw std::invalid_argument("unknown native dtype");
}

// Start with the element width to check the complete byte count in one pass.
inline size_t tensor_size(const int64_t* shape, size_t rank, size_t width = 1) {
  size_t n = width;
  for (size_t i = 0; i < rank; ++i) {
    if (shape[i] < 0) throw std::invalid_argument("negative tensor dimension");
    size_t d = size_t(shape[i]);
    if (d && n > std::numeric_limits<size_t>::max() / d)
      throw std::overflow_error("tensor size overflow");
    n *= d;
  }
  return n;
}

struct TensorRef {
  void* data = nullptr;
  int64_t shape[6] = {};
  uint8_t ndim = 0;
  DType dtype = DType::F32;

  size_t numel() const { return tensor_size(shape, ndim); }
  size_t size_bytes() const {
    return tensor_size(shape, ndim, dtype_bytes(dtype));
  }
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

template <size_t Alignment>
inline size_t align_bytes(size_t offset) {
  static_assert(Alignment && !(Alignment & (Alignment - 1)));
  constexpr size_t mask = Alignment - 1;
  if (offset > std::numeric_limits<size_t>::max() - mask)
    throw std::overflow_error("native buffer alignment overflow");
  return (offset + mask) & ~mask;
}

// A null base measures the very same layout used to bind real storage.
template <size_t Alignment>
struct Workspace {
  uint8_t* base;
  size_t offset = 0;
  explicit Workspace(void* data = nullptr)
      : base(static_cast<uint8_t*>(data)) {}

  template <typename T>
  T* take(size_t count) {
    size_t start = align_bytes<std::max(Alignment, alignof(T))>(offset);
    if (count > (std::numeric_limits<size_t>::max() - start) / sizeof(T))
      throw std::overflow_error("native workspace extent overflow");
    offset = start + count * sizeof(T);
    return base ? reinterpret_cast<T*>(base + start) : nullptr;
  }
  size_t size_bytes() const { return align_bytes<Alignment>(offset); }
};

// XLA uses natural alignment. The whole-pose plan pads each region and total.
using PackedWorkspace = Workspace<1>;
using ByteWorkspace = Workspace<64>;

template <typename T, size_t Rank, Device D, PtrTag P = PtrTag::Restricted>
TView<T, Rank, D, P> contiguous_view(void* data, const int64_t (&shape)[Rank]) {
  int64_t strides[Rank];
  strides[Rank - 1] = 1;
  for (size_t i = Rank - 1; i > 0; --i) {
    strides[i - 1] = score::common::checked_count_product(
        strides[i], shape[i], "contiguous stride");
  }
  return TView<T, Rank, D, P>(static_cast<T*>(data), shape, strides);
}

template <typename T, typename = void>
struct ElemSpec;

template <typename T, DType Type>
struct ScalarSpec {
  static constexpr DType dtype = Type;
  static constexpr int lanes = 1;
  static constexpr size_t align = alignof(T);
};

template <>
struct ElemSpec<float> : ScalarSpec<float, DType::F32> {};
template <>
struct ElemSpec<double> : ScalarSpec<double, DType::F64> {};
template <>
struct ElemSpec<int32_t> : ScalarSpec<int32_t, DType::I32> {};
template <>
struct ElemSpec<int64_t> : ScalarSpec<int64_t, DType::I64> {};
template <>
struct ElemSpec<int8_t> : ScalarSpec<int8_t, DType::I8> {};
template <>
struct ElemSpec<uint8_t> : ScalarSpec<uint8_t, DType::U8> {};
template <>
struct ElemSpec<bool> : ScalarSpec<bool, DType::Bool> {
  static_assert(sizeof(bool) == 1);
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

// A record of N scalars declares "Real tensor_lane(Record<Real>);" beside it;
// argument-dependent lookup finds it and it is never defined.
template <typename T>
using TensorLane = decltype(tensor_lane(std::declval<T>()));

template <typename T>
struct ElemSpec<T, std::void_t<TensorLane<T>>> {
  using Lane = TensorLane<T>;
  static_assert(sizeof(T) % sizeof(Lane) == 0);
  static constexpr DType dtype = ElemSpec<Lane>::dtype;
  static constexpr int lanes = sizeof(T) / sizeof(Lane);
  static constexpr size_t align = alignof(Lane);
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

inline void check_ref(
    const TensorRef& b,
    DType dtype,
    const int64_t* dims,
    size_t ndims,
    int lanes = 1,
    size_t align = 1) {
  size_t extra = size_t(lanes > 1);
  check(
      b.ndim <= 6 && b.dtype == dtype && size_t(b.ndim) == ndims + extra,
      "native kernel buffer dtype/rank mismatch");
  for (size_t i = 0; i < ndims; ++i)
    check(
        b.shape[i] >= 0 && (!dims || dims[i] < 0 || b.shape[i] == dims[i])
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

inline void require_shape(
    const TensorRef& b, DType dtype, std::initializer_list<int64_t> dims) {
  check_ref(b, dtype, dims.begin(), dims.size());
}

// JAX with x64 disabled transports each int64 lane as eight opaque bytes.
inline void check_i64_ref(
    const TensorRef& b, const int64_t* dims, size_t rank, int lanes = 1) {
  if (b.dtype == DType::U8) {
    check(
        b.ndim > 0 && b.ndim <= 6 && b.shape[b.ndim - 1] == 8,
        "i64 buffer must be int64[...] or u8[..., 8]");
    TensorRef scalar = b;
    --scalar.ndim;
    check_ref(scalar, DType::U8, dims, rank, lanes, alignof(int64_t));
  } else {
    check_ref(b, DType::I64, dims, rank, lanes, alignof(int64_t));
  }
}

inline void require_i64_shape(
    const TensorRef& b, std::initializer_list<int64_t> dims) {
  check_i64_ref(b, dims.begin(), dims.size());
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
  return contiguous_view<T, Rank, D, P>(b.data, shape);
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
    const auto* shape = check_dims ? dims : nullptr;
    if constexpr (IsDualPoly<T>::value) {
      // Each polynomial record holds 48 doubles, optionally packed as bytes.
      if (ref.dtype == DType::U8)
        check_ref(ref, DType::U8, shape, R, 384, alignof(double));
      else
        check_ref(ref, DType::F64, shape, R, 48, alignof(double));
    } else if constexpr (ElemSpec<T>::dtype == DType::I64) {
      check_i64_ref(ref, shape, R, ElemSpec<T>::lanes);
    } else {
      using S = ElemSpec<T>;
      check_ref(ref, S::dtype, shape, R, S::lanes, S::align);
    }
    return ref_view<T, R, D, P>(ref);
  }
};

template <Device D>
struct Views {
  TensorSpan span;

  Views tail(size_t offset) const {
    check(offset <= span.size(), "native kernel operand offset out of range");
    return {{offset ? span.ptr + offset : span.ptr, span.size() - offset}};
  }

  CheckedRef<D> operator()(size_t idx) const {
    return {(*this)[idx], {}, 0, false};
  }
  CheckedRef<D> operator()(
      size_t idx, std::initializer_list<int64_t> dims) const {
    check(dims.size() <= 6, "native kernel rank exceeds 6");
    CheckedRef<D> r{(*this)[idx], {}, uint8_t(dims.size()), true};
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
