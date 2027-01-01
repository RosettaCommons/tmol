#pragma once

// Freestanding, so a Metal translation unit can include it: portable math
// only, and coefficient grids reached through whatever view type the caller
// holds (TView on the host and CUDA, MetalView in a shader).

#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>

#include <tmol/score/common/diamond_macros.hh>

#if !defined(__METAL_VERSION__)
#include <cstdint>
#include <cstring>
#include <type_traits>
#endif
#if defined(__CUDA_ARCH__)
#include <cuda_fp16.h>
#endif

namespace tmol {
namespace score {
namespace gridscore {
namespace potentials {

#if !defined(__METAL_VERSION__)
struct GridHalf {
  uint16_t bits;
};
struct GridBFloat16 {
  uint16_t bits;
};
struct GridFP8E4M3 {
  uint8_t bits;
};

namespace detail {

template <
    typename Dst,
    typename Src,
    std::enable_if_t<
        (std::is_same_v<Dst, float> && std::is_same_v<Src, uint32_t>)
            || (std::is_same_v<Dst, uint32_t> && std::is_same_v<Src, float>),
        int> = 0>
TMOL_HOST_DEVICE_FUNC Dst grid_bit_cast(Src src) {
#if defined(__CUDA_ARCH__)
  if constexpr (std::is_same_v<Dst, float>)
    return __uint_as_float(src);
  else
    return __float_as_uint(src);
#else
  Dst dst;
  std::memcpy(&dst, &src, sizeof(dst));
  return dst;
#endif
}

TMOL_HOST_DEVICE_FUNC float half_bits_to_float(uint16_t h) {
#if defined(__CUDA_ARCH__)
  return __half2float(__ushort_as_half(h));
#else
  uint32_t const sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t const exp = (h >> 10) & 0x1Fu, mant = h & 0x03FFu;
  if (exp == 0u) {
    if (mant == 0u) return grid_bit_cast<float>(sign);
    float const val = static_cast<float>(mant) * (1.0f / 16777216.0f);
    return (h & 0x8000u) ? -val : val;
  }
  uint32_t const e = exp == 31u ? 0x7F800000u : ((exp + 112u) << 23);
  return grid_bit_cast<float>(sign | e | (mant << 13));
#endif
}

// OCP FP8 E4M3FN (matches torch.float8_e4m3fn) -> IEEE float32 (branchless).
TMOL_HOST_DEVICE_FUNC float fp8_e4m3_bits_to_float(uint8_t b) {
  uint32_t const sign = static_cast<uint32_t>(b & 0x80u) << 24;
  uint32_t const em = static_cast<uint32_t>(b & 0x7Fu);
  uint32_t const normal_bits = (em + (120u << 3)) << 20;
  float const sub = grid_bit_cast<float>(0x3C800000u | (em << 20)) - 0.015625f;
  uint32_t const mag =
      (em >= 0x08u) ? normal_bits : grid_bit_cast<uint32_t>(sub);
  return grid_bit_cast<float>((em == 0x7Fu) ? 0x7FC00000u : (sign | mag));
}

}  // namespace detail
#endif

template <typename Real, typename Storage>
TMOL_HOST_DEVICE_FUNC Real load_grid_coeff(Storage v) {
#if !defined(__METAL_VERSION__)
  if constexpr (std::is_same_v<Storage, GridHalf>)
    return static_cast<Real>(detail::half_bits_to_float(v.bits));
  else if constexpr (std::is_same_v<Storage, GridBFloat16>)
    return static_cast<Real>(
        detail::grid_bit_cast<float>(static_cast<uint32_t>(v.bits) << 16));
  else if constexpr (std::is_same_v<Storage, GridFP8E4M3>)
    return static_cast<Real>(detail::fp8_e4m3_bits_to_float(v.bits));
  else
#endif
    return static_cast<Real>(v);
}

#if !defined(__METAL_VERSION__) && defined(__CUDA_ARCH__)
template <typename Storage>
__device__ __forceinline__ Storage ldg_grid_raw(Storage const* p) {
  if constexpr (
      std::is_same_v<Storage, GridHalf> || std::is_same_v<Storage, GridBFloat16>
      || std::is_same_v<Storage, GridFP8E4M3>)
    return Storage{__ldg(&p->bits)};
  else
    return __ldg(p);
}
#endif

// Branchless mirror for cubic B-spline stencil taps in [-1, size + 1].
TMOL_HOST_DEVICE_FUNC int mirror_stencil_tap(int index, int size) {
  if (size <= 1) return 0;
  unsigned const a = index < 0 ? (0u - static_cast<unsigned>(index))
                               : static_cast<unsigned>(index);
  unsigned const period = 2u * static_cast<unsigned>(size - 1);
  unsigned const m = a > period ? (a - period) : (period - a);
  return static_cast<int>(a < m ? a : m);
}

template <typename T>
struct GridRow {
  T c0, c1, c2, c3;
  TMOL_HOST_DEVICE_FUNC GridRow scaled(T w) const {
    return {w * c0, w * c1, w * c2, w * c3};
  }
  TMOL_HOST_DEVICE_FUNC void add(GridRow r) {
    c0 += r.c0;
    c1 += r.c1;
    c2 += r.c2;
    c3 += r.c3;
  }
  template <typename Real>
  TMOL_HOST_DEVICE_FUNC T dot(TMOL_THREAD Real const* w) const {
    return w[0] * c0 + w[1] * c1 + w[2] * c2 + w[3] * c3;
  }
};

#if !defined(__METAL_VERSION__) && defined(__CUDA_ARCH__)
template <typename Real, typename Storage>
__device__ __forceinline__ GridRow<Real> load_grid_row(
    Storage const* __restrict__ row_p, bool z_contig, int first_z, int nz) {
  Storage r0, r1, r2, r3;
  if (z_contig) {
    Storage const* __restrict__ p = row_p + uint32_t(first_z);
    r0 = ldg_grid_raw(p);
    r1 = ldg_grid_raw(p + 1);
    r2 = ldg_grid_raw(p + 2);
    r3 = ldg_grid_raw(p + 3);
  } else {
    r0 = ldg_grid_raw(row_p + uint32_t(mirror_stencil_tap(first_z, nz)));
    r1 = ldg_grid_raw(row_p + uint32_t(mirror_stencil_tap(first_z + 1, nz)));
    r2 = ldg_grid_raw(row_p + uint32_t(mirror_stencil_tap(first_z + 2, nz)));
    r3 = ldg_grid_raw(row_p + uint32_t(mirror_stencil_tap(first_z + 3, nz)));
  }
  return {
      load_grid_coeff<Real>(r0),
      load_grid_coeff<Real>(r1),
      load_grid_coeff<Real>(r2),
      load_grid_coeff<Real>(r3)};
}
#endif

// Reuse the mirrored z taps across every row and coefficient channel.
struct GridTaps {
  int z0, z1, z2, z3;
  template <typename Real, typename Row>
#if defined(__GNUC__) && !defined(__METAL_VERSION__) && !defined(__CUDACC__)
  [[gnu::always_inline]]
#endif
  TMOL_HOST_DEVICE_FUNC GridRow<Real> load(Row row) const {
    return {
        load_grid_coeff<Real>(row[z0]),
        load_grid_coeff<Real>(row[z1]),
        load_grid_coeff<Real>(row[z2]),
        load_grid_coeff<Real>(row[z3])};
  }
};
TMOL_HOST_DEVICE_FUNC GridTaps grid_taps(int z, int nz) {
  if (z >= 0 && z + 3 < nz) return {z, z + 1, z + 2, z + 3};
  return {
      mirror_stencil_tap(z, nz),
      mirror_stencil_tap(z + 1, nz),
      mirror_stencil_tap(z + 2, nz),
      mirror_stencil_tap(z + 3, nz)};
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC void cubic_bspline_weights(
    Real fraction, Real weights[4]) {
  weights[3] = fraction * fraction * fraction / Real(6);
  weights[0] = Real(1) / Real(6) + fraction * (fraction - Real(1)) / Real(2)
               - weights[3];
  weights[2] = fraction + weights[0] - Real(2) * weights[3];
  weights[1] = Real(1) - weights[0] - weights[2] - weights[3];
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC void cubic_bspline_weights_and_derivatives(
    Real fraction, Real weights[4], Real derivatives[4]) {
  cubic_bspline_weights(fraction, weights);
  derivatives[3] = fraction * fraction / Real(2);
  derivatives[0] = fraction - Real(1) / Real(2) - derivatives[3];
  derivatives[2] = Real(1) + derivatives[0] - fraction * fraction;
  derivatives[1] = -derivatives[0] - derivatives[2] - derivatives[3];
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC void cubic_bspline_weight_and_deriv_tap(
    Real f, int tap, TMOL_THREAD Real& w, TMOL_THREAD Real& dw) {
  Real const f2 = f * f, f3 = f2 * f, half_f2 = f2 * Real(0.5);
  if (tap == 0) {
    w = Real(1) / Real(6) + (f2 - f) * Real(0.5) - f3 / Real(6);
    dw = f - Real(0.5) - half_f2;
  } else if (tap == 1) {
    w = Real(2) / Real(3) - f2 + Real(0.5) * f3;
    dw = Real(1.5) * f2 - Real(2) * f;
  } else if (tap == 2) {
    w = Real(1) / Real(6) + Real(0.5) * (f + f2 - f3);
    dw = Real(0.5) + f - Real(1.5) * f2;
  } else {
    w = f3 / Real(6);
    dw = half_f2;
  }
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real cubic_bspline_weight_tap(Real fraction, int tap) {
  Real weight, derivative;
  cubic_bspline_weight_and_deriv_tap(fraction, tap, weight, derivative);
  return weight;
}

// Cubic B-spline stencil of one grid point, shared by every channel sampled
// there. Out-of-bounds indices are clamped; the quadratic penalty supplies the
// only slope outside.
template <typename Real, bool NeedGrad = true>
struct GridStencil {
  int first[3];
  Real weight[3][4], weight_derivative[3][4];
  bool outside[3];
  Real penalty, penalty_gradient[3];
  bool valid;
};

template <typename Real>
struct GridStencil<Real, false> {
  int first[3];
  Real weight[3][4];
  bool valid;
};

template <typename Real, bool NeedGrad = true>
TMOL_HOST_DEVICE_FUNC GridStencil<Real, NeedGrad> make_grid_stencil(
    Real const position[3], int const dims[3], Real out_of_bounds_penalty) {
  GridStencil<Real, NeedGrad> s;
  Real const max_index = Real(1 << 30);
  s.valid = true;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
  for (int axis = 0; axis < 3; ++axis)
    s.valid = s.valid && tmol::portable::math::isfinite(position[axis])
              && tmol::portable::math::abs(position[axis]) <= max_index;
  if constexpr (NeedGrad) s.penalty = 0;
  if (!s.valid) return s;

#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
  for (int axis = 0; axis < 3; ++axis) {
    Real idx = position[axis], offset = 0;
    Real const upper = Real(dims[axis] - 1);
    if constexpr (NeedGrad) s.outside[axis] = idx < Real(0) || idx > upper;
    if (idx < Real(0)) {
      offset = idx;
      idx = Real(0);
    } else if (idx > upper) {
      offset = idx - upper;
      idx = upper;
    }
    Real const first = tmol::portable::math::floor(idx - Real(1));
    if constexpr (NeedGrad) {
      s.penalty += out_of_bounds_penalty * offset * offset;
      s.penalty_gradient[axis] = Real(2) * out_of_bounds_penalty * offset;
      cubic_bspline_weights_and_derivatives(
          idx - first - Real(1), s.weight[axis], s.weight_derivative[axis]);
    } else {
      cubic_bspline_weights(idx - first - Real(1), s.weight[axis]);
    }
    s.first[axis] = static_cast<int>(first);
  }
  return s;
}

// Keep tap indices static so CUDA can keep stencil weights in registers.
template <typename T>
TMOL_HOST_DEVICE_FUNC T select4(int i, TMOL_THREAD T const* w) {
  return i == 0 ? w[0] : (i == 1 ? w[1] : (i == 2 ? w[2] : w[3]));
}

// Scalar and paired channels share the same z -> y -> x contraction order.
template <typename T>
struct GridContraction {
  T val{}, gx{}, gy{}, gz{};
};

template <typename T, typename Real, bool NeedGrad, typename Loader>
#if defined(__CUDA_ARCH__)
__device__ __forceinline__
#else
TMOL_HOST_DEVICE_FUNC
#endif
    GridContraction<T> contract_stencil_4x4(
        int nx,
        int ny,
        TMOL_THREAD GridStencil<Real, NeedGrad> const& s,
        TMOL_THREAD Loader const& loader) {
  GridContraction<T> out;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
  for (int i = 0; i < 4; ++i) {
    int const ix = mirror_stencil_tap(s.first[0] + i, nx);
    T value{}, dy{}, dz{};
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int j = 0; j < 4; ++j) {
      int const iy = mirror_stencil_tap(s.first[1] + j, ny);
      GridRow<T> const row = loader(ix, iy);
      T const cz = row.dot(s.weight[2]);
      Real const wy = select4(j, s.weight[1]);
      value += wy * cz;
      if constexpr (NeedGrad) {
        T const dz_ij = row.dot(s.weight_derivative[2]);
        dy += select4(j, s.weight_derivative[1]) * cz;
        dz += wy * dz_ij;
      }
    }
    Real const wx = select4(i, s.weight[0]);
    out.val += wx * value;
    if constexpr (NeedGrad) {
      out.gx += select4(i, s.weight_derivative[0]) * value;
      out.gy += wx * dy;
      out.gz += wx * dz;
    }
  }
  return out;
}

#if defined(__CUDA_ARCH__)
// Check actual address alignment and mirrored taps before 16-byte loads.
__device__ __forceinline__ GridRow<tmol::portable::Vec<float, 2>> load_pair_row(
    float2 const* row, bool z_contig, GridTaps t) {
  auto p2 = [](float2 u) -> tmol::portable::Vec<float, 2> {
    return {{u.x, u.y}};
  };
  if (z_contig && (reinterpret_cast<uintptr_t>(row + t.z0) & 15) == 0) {
    auto p = reinterpret_cast<float4 const*>(row + t.z0);
    float4 const a = __ldg(p), b = __ldg(p + 1);
    return {p2({a.x, a.y}), p2({a.z, a.w}), p2({b.x, b.y}), p2({b.z, b.w})};
  }
  if (z_contig) {
    float2 const* p = row + t.z0;
    return {p2(__ldg(p)), p2(__ldg(p + 1)), p2(__ldg(p + 2)), p2(__ldg(p + 3))};
  }
  return {
      p2(__ldg(row + t.z0)),
      p2(__ldg(row + t.z1)),
      p2(__ldg(row + t.z2)),
      p2(__ldg(row + t.z3))};
}

template <bool NeedGrad>
__device__ __forceinline__ void contract_grid_pair(
    float2 const* plane,
    int nx,
    int ny,
    int nz,
    GridStencil<float, NeedGrad> const& s,
    float& water,
    float (&sw)[3],
    float& bridge,
    float (&sb)[3]) {
  bool const z_contig = (s.first[2] >= 0 && s.first[2] + 3 < nz);
  GridTaps const taps = grid_taps(s.first[2], nz);
  auto const r = contract_stencil_4x4<tmol::portable::Vec<float, 2>>(
      nx, ny, s, [&](int ix, int iy) {
        return load_pair_row(
            plane + uint32_t((ix * ny + iy) * nz), z_contig, taps);
      });
  water = r.val[0];
  bridge = r.val[1];
  if constexpr (NeedGrad) {
    sw[0] = s.outside[0] ? 0 : r.gx[0];
    sb[0] = s.outside[0] ? 0 : r.gx[1];
    sw[1] = s.outside[1] ? 0 : r.gy[0];
    sb[1] = s.outside[1] ? 0 : r.gy[1];
    sw[2] = s.outside[2] ? 0 : r.gz[0];
    sb[2] = s.outside[2] ? 0 : r.gz[1];
  }
}
#endif

template <typename Real, typename Plane>
struct PlaneRowLoader {
  Plane plane;
  GridTaps taps;
  TMOL_HOST_DEVICE_FUNC GridRow<Real> operator()(int ix, int iy) const {
    return taps.load<Real>(plane[ix][iy]);
  }
};

// Value and index-space gradient of one coefficient grid at a stencil,
// factored into 3-stage separable 1D contractions (z -> y -> x).
template <tmol::Device D, typename Real, typename Coefficients, bool NeedGrad>
TMOL_HOST_DEVICE_FUNC void contract_grid(
    TMOL_THREAD Coefficients const& coefficients,
    int64_t grid,
    TMOL_THREAD GridStencil<Real, NeedGrad> const& s,
    TMOL_THREAD Real& value,
    TMOL_THREAD Real* gradient) {
  int const nx = int(coefficients.size(1)), ny = int(coefficients.size(2)),
            nz = int(coefficients.size(3));
#if defined(__CUDA_ARCH__)
  bool const z_contig = (s.first[2] >= 0 && s.first[2] + 3 < nz);
  auto const* __restrict__ base_p =
      coefficients.data() + int64_t(grid) * coefficients.stride(0);
  auto const r = contract_stencil_4x4<Real>(nx, ny, s, [&](int ix, int iy) {
    return load_grid_row<Real>(
        base_p + uint32_t((ix * ny + iy) * nz), z_contig, s.first[2], nz);
  });
#else
  auto plane = coefficients[grid];
  PlaneRowLoader<Real, decltype(plane)> const loader{
      plane, grid_taps(s.first[2], nz)};
  auto const r = contract_stencil_4x4<Real>(nx, ny, s, loader);
#endif
  value = r.val;
  if constexpr (NeedGrad) {
    gradient[0] = s.outside[0] ? Real(0) : r.gx;
    gradient[1] = s.outside[1] ? Real(0) : r.gy;
    gradient[2] = s.outside[2] ? Real(0) : r.gz;
  }
}

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
