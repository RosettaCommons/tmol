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

TMOL_HOST_DEVICE_FUNC float grid_bits_to_float(uint32_t u) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(u);
#else
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
#endif
}

TMOL_HOST_DEVICE_FUNC float half_bits_to_float(uint16_t h) {
#if defined(__CUDA_ARCH__)
  return __half2float(__ushort_as_half(h));
#else
  uint32_t const sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t const exp = (h >> 10) & 0x1Fu;
  uint32_t const mant = h & 0x03FFu;
  if (exp == 0u) {
    if (mant == 0u) return grid_bits_to_float(sign);
    float const val = static_cast<float>(mant) * (1.0f / 16777216.0f);
    return (h & 0x8000u) ? -val : val;
  }
  if (exp == 31u) return grid_bits_to_float(sign | 0x7F800000u | (mant << 13));
  return grid_bits_to_float(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}

TMOL_HOST_DEVICE_FUNC float bf16_bits_to_float(uint16_t b) {
  return grid_bits_to_float(static_cast<uint32_t>(b) << 16);
}

// OCP FP8 E4M3FN (matches torch.float8_e4m3fn) -> IEEE float32 (branchless).
TMOL_HOST_DEVICE_FUNC float fp8_e4m3_bits_to_float(uint8_t b) {
  uint32_t const sign = static_cast<uint32_t>(b & 0x80u) << 24;
  uint32_t const em = static_cast<uint32_t>(b & 0x7Fu);
  uint32_t const normal_bits = (em + (120u << 3)) << 20;
  float const sub = grid_bits_to_float(0x3C800000u | (em << 20)) - 0.015625f;
#if defined(__CUDA_ARCH__)
  uint32_t const sub_bits = __float_as_uint(sub);
#else
  uint32_t sub_bits;
  std::memcpy(&sub_bits, &sub, sizeof(sub_bits));
#endif
  uint32_t const mag_bits = (em >= 0x08u) ? normal_bits : sub_bits;
  return grid_bits_to_float((em == 0x7Fu) ? 0x7FC00000u : (sign | mag_bits));
}

}  // namespace detail
#endif

template <typename Real, typename Storage>
TMOL_HOST_DEVICE_FUNC Real load_grid_coeff(Storage v) {
#if !defined(__METAL_VERSION__)
  if constexpr (std::is_same_v<Storage, GridHalf>)
    return static_cast<Real>(detail::half_bits_to_float(v.bits));
  else if constexpr (std::is_same_v<Storage, GridBFloat16>)
    return static_cast<Real>(detail::bf16_bits_to_float(v.bits));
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

TMOL_HOST_DEVICE_FUNC int mirror_grid_index(int index, int size) {
  if (size <= 1) return 0;
  // The period may exceed INT_MAX even when the voxel offset fits int.
  unsigned const period = 2u * unsigned(size - 1);
  unsigned const mag = index < 0 ? (0u - static_cast<unsigned>(index))
                                 : static_cast<unsigned>(index);
  unsigned const tap = mag % period;
  return int(tap < unsigned(size) ? tap : period - tap);
}

// Branchless mirror for cubic B-spline stencil taps where index is in
// [-1, size + 1] (guaranteed by clamping the stencil coordinate to [0, size -
// 1]).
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
  TMOL_HOST_DEVICE_FUNC GridRow scaled(T weight) const {
    return {weight * c0, weight * c1, weight * c2, weight * c3};
  }
  TMOL_HOST_DEVICE_FUNC void add(GridRow row) {
    c0 += row.c0;
    c1 += row.c1;
    c2 += row.c2;
    c3 += row.c3;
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
  // GCC otherwise emits a call for each of the five channels per stencil row.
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
    Real fraction, int tap, TMOL_THREAD Real& w, TMOL_THREAD Real& dw) {
  Real const f2 = fraction * fraction;
  Real const f3 = f2 * fraction;
  Real const half_f2 = f2 * Real(0.5);
  if (tap == 0) {
    w = Real(1) / Real(6) + (f2 - fraction) * Real(0.5) - f3 / Real(6);
    dw = fraction - Real(0.5) - half_f2;
  } else if (tap == 1) {
    w = Real(2) / Real(3) - f2 + Real(0.5) * f3;
    dw = Real(1.5) * f2 - Real(2) * fraction;
  } else if (tap == 2) {
    w = Real(1) / Real(6) + Real(0.5) * (fraction + f2 - f3);
    dw = Real(0.5) + fraction - Real(1.5) * f2;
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
// there. Out-of-bounds indices are clamped; the quadratic penalty (index units)
// supplies the only slope outside, and the spline is constant along such axes.
template <typename Real, bool NeedGrad = true>
struct GridStencil {
  int first[3];
  Real weight[3][4];
  Real weight_derivative[3][4];
  bool outside[3];
  Real penalty;
  Real penalty_gradient[3];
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
  GridStencil<Real, NeedGrad> stencil;
  Real const max_index = Real(1 << 30);
  stencil.valid = true;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
  for (int axis = 0; axis < 3; ++axis) {
    stencil.valid = stencil.valid
                    && tmol::portable::math::isfinite(position[axis])
                    && tmol::portable::math::abs(position[axis]) <= max_index;
  }
  if constexpr (NeedGrad) stencil.penalty = 0;
  if (!stencil.valid) return stencil;

#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
  for (int axis = 0; axis < 3; ++axis) {
    Real idx = position[axis];
    Real offset = 0;
    Real const upper = Real(dims[axis] - 1);
    if constexpr (NeedGrad)
      stencil.outside[axis] = idx < Real(0) || idx > upper;
    if (idx < Real(0)) {
      offset = idx;
      idx = Real(0);
    } else if (idx > upper) {
      offset = idx - upper;
      idx = upper;
    }
    Real const first = tmol::portable::math::floor(idx - Real(1));
    if constexpr (NeedGrad) {
      stencil.penalty += out_of_bounds_penalty * offset * offset;
      stencil.penalty_gradient[axis] = Real(2) * out_of_bounds_penalty * offset;
      cubic_bspline_weights_and_derivatives(
          idx - first - Real(1),
          stencil.weight[axis],
          stencil.weight_derivative[axis]);
    } else {
      cubic_bspline_weights(idx - first - Real(1), stencil.weight[axis]);
    }
    stencil.first[axis] = static_cast<int>(first);
  }
  return stencil;
}

// Keep tap indices static so CUDA can keep stencil weights in registers.
template <typename T>
TMOL_HOST_DEVICE_FUNC T select4(int i, TMOL_THREAD T const* w) {
  return i == 0 ? w[0] : (i == 1 ? w[1] : (i == 2 ? w[2] : w[3]));
}

// Scalar and paired channels share the same z -> y -> x contraction order.
template <typename T>
struct GridSlice {
  T value{}, dy{}, dz{};
  template <typename Real, bool NeedGrad>
  TMOL_HOST_DEVICE_FUNC void add(
      TMOL_THREAD GridStencil<Real, NeedGrad> const& s, int j, GridRow<T> row) {
    T const cz = row.dot(s.weight[2]);
    Real const wy = select4(j, s.weight[1]);
    value += wy * cz;
    if constexpr (NeedGrad) {
      T const dz_ij = row.dot(s.weight_derivative[2]);
      dy += select4(j, s.weight_derivative[1]) * cz;
      dz += wy * dz_ij;
    }
  }
  template <typename Real, bool NeedGrad>
  TMOL_HOST_DEVICE_FUNC void accumulate(
      TMOL_THREAD GridStencil<Real, NeedGrad> const& s,
      int i,
      TMOL_THREAD T& val,
      TMOL_THREAD T& gx,
      TMOL_THREAD T& gy,
      TMOL_THREAD T& gz) const {
    Real const wx = select4(i, s.weight[0]);
    val += wx * value;
    if constexpr (NeedGrad) {
      gx += select4(i, s.weight_derivative[0]) * value;
      gy += wx * dy;
      gz += wx * dz;
    }
  }
};

#if defined(__CUDA_ARCH__)
// A contiguous allocation can start at an odd voxel (or row). Check the
// actual address and mirrored taps before reading 16 bytes at a time.
__device__ __forceinline__ GridRow<tmol::portable::Vec<float, 2>> load_pair_row(
    float2 const* row, bool z_contig, GridTaps t) {
  using Pair = tmol::portable::Vec<float, 2>;
  auto p2 = [](float2 u) -> Pair { return {{u.x, u.y}}; };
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

// Contract both channels with the same separable stencil. Keep scalar tap
// selections outside the z dot products so nvcc can keep the stencil in GPRs.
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
  using Pair = tmol::portable::Vec<float, 2>;
  bool const z_contig = (s.first[2] >= 0 && s.first[2] + 3 < nz);
  GridTaps const taps = grid_taps(s.first[2], nz);
  Pair val{}, gx{}, gy{}, gz{};
#pragma unroll 1
  for (int i = 0; i < 4; ++i) {
    int const ix = mirror_stencil_tap(s.first[0] + i, nx);
    GridSlice<Pair> sums;
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
      int const iy = mirror_stencil_tap(s.first[1] + j, ny);
      sums.add(
          s,
          j,
          load_pair_row(plane + uint32_t((ix * ny + iy) * nz), z_contig, taps));
    }
    sums.accumulate(s, i, val, gx, gy, gz);
  }
  water = val[0];
  bridge = val[1];
  if constexpr (NeedGrad) {
    sw[0] = s.outside[0] ? 0 : gx[0];
    sb[0] = s.outside[0] ? 0 : gx[1];
    sw[1] = s.outside[1] ? 0 : gy[0];
    sb[1] = s.outside[1] ? 0 : gy[1];
    sw[2] = s.outside[2] ? 0 : gz[0];
    sb[2] = s.outside[2] ? 0 : gz[1];
  }
}
#endif

// Value and index-space gradient of one coefficient grid at a stencil,
// factored into 3-stage separable 1D contractions (z -> y -> x).
template <tmol::Device D, typename Real, typename Coefficients, bool NeedGrad>
TMOL_HOST_DEVICE_FUNC void contract_grid(
    TMOL_THREAD Coefficients const& coefficients,
    int grid,
    TMOL_THREAD GridStencil<Real, NeedGrad> const& s,
    TMOL_THREAD Real& value,
    TMOL_THREAD Real* gradient) {
  int const nx = int(coefficients.size(1)), ny = int(coefficients.size(2)),
            nz = int(coefficients.size(3));
#if defined(__CUDA_ARCH__)
  bool const z_contig = (s.first[2] >= 0 && s.first[2] + 3 < nz);
  auto const* __restrict__ base_p =
      coefficients.data() + int64_t(grid) * coefficients.stride(0);
#else
  GridTaps const taps = grid_taps(s.first[2], nz);
  auto const plane = coefficients[grid];
#endif
  Real val{}, gx{}, gy{}, gz{};

#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
  for (int i = 0; i < 4; ++i) {
    int const ix = mirror_stencil_tap(s.first[0] + i, nx);
#if defined(__CUDA_ARCH__)
    int const x_base = ix * ny;
#else
    auto const slice = plane[ix];
#endif
    GridSlice<Real> sums;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int j = 0; j < 4; ++j) {
      int const iy = mirror_stencil_tap(s.first[1] + j, ny);
#if defined(__CUDA_ARCH__)
      auto row = load_grid_row<Real>(
          base_p + uint32_t((x_base + iy) * nz), z_contig, s.first[2], nz);
#else
      auto row = taps.load<Real>(slice[iy]);
#endif
      sums.add(s, j, row);
    }
    sums.accumulate(s, i, val, gx, gy, gz);
  }

  value = val;
  if constexpr (NeedGrad) {
    gradient[0] = s.outside[0] ? Real(0) : gx;
    gradient[1] = s.outside[1] ? Real(0) : gy;
    gradient[2] = s.outside[2] ? Real(0) : gz;
  }
}

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
