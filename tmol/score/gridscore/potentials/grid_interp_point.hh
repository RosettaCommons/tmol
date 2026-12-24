#pragma once

// Freestanding, so a Metal translation unit can include it: portable math
// only, and coefficient grids reached through whatever view type the caller
// holds (TView on the host and CUDA, MetalView in a shader).

#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/utility/portable/matrix.hh>

#include <tmol/score/common/diamond_macros.hh>

#if defined(__CUDA_ARCH__)
#include <cuda_fp16.h>
#elif !defined(__METAL_VERSION__)
#include <cstdint>
#include <cstring>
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
  if (exp == 31u) {
    return grid_bits_to_float(sign | 0x7F800000u | (mant << 13));
  }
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
  uint32_t const normal_bits = sign | ((em + (120u << 3)) << 20);
  uint32_t const norm_or_nan = (em == 0x7Fu) ? 0x7FC00000u : normal_bits;
  float const sub =
      grid_bits_to_float(sign | 0x3B000000u) * static_cast<float>(em);
  return (em >= 0x08u) ? grid_bits_to_float(norm_or_nan) : sub;
}

}  // namespace detail
#endif

template <typename Real, typename Storage>
TMOL_HOST_DEVICE_FUNC Real load_grid_coeff(Storage v) {
  return static_cast<Real>(v);
}

#if !defined(__METAL_VERSION__)
template <typename Real>
TMOL_HOST_DEVICE_FUNC Real load_grid_coeff(GridHalf v) {
  return static_cast<Real>(detail::half_bits_to_float(v.bits));
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real load_grid_coeff(GridBFloat16 v) {
  return static_cast<Real>(detail::bf16_bits_to_float(v.bits));
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC Real load_grid_coeff(GridFP8E4M3 v) {
  return static_cast<Real>(detail::fp8_e4m3_bits_to_float(v.bits));
}

#if defined(__CUDA_ARCH__)
template <typename Real, typename Storage>
__device__ __forceinline__ Real ldg_grid_coeff(Storage const* p) {
  return static_cast<Real>(__ldg(p));
}

template <typename Real>
__device__ __forceinline__ Real ldg_grid_coeff(GridHalf const* p) {
  return static_cast<Real>(detail::half_bits_to_float(__ldg(&p->bits)));
}

template <typename Real>
__device__ __forceinline__ Real ldg_grid_coeff(GridBFloat16 const* p) {
  return static_cast<Real>(detail::bf16_bits_to_float(__ldg(&p->bits)));
}

template <typename Real>
__device__ __forceinline__ Real ldg_grid_coeff(GridFP8E4M3 const* p) {
  return static_cast<Real>(detail::fp8_e4m3_bits_to_float(__ldg(&p->bits)));
}
#endif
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

// Cubic B-spline stencil of one grid point, shared by every channel sampled
// there. Out-of-bounds indices are clamped; the quadratic penalty (index units)
// supplies the only slope outside, and the spline is constant along such axes.
template <typename Real>
struct GridStencil {
  int index[3][4];
  Real weight[3][4];
  Real weight_derivative[3][4];
  bool outside[3];
  Real penalty;
  Real penalty_gradient[3];
  bool valid;
};

template <typename Real>
TMOL_HOST_DEVICE_FUNC GridStencil<Real> make_grid_stencil(
    Real const position[3], int const dims[3], Real out_of_bounds_penalty) {
  GridStencil<Real> stencil;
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
  stencil.penalty = 0;
  if (!stencil.valid) return stencil;

#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
  for (int axis = 0; axis < 3; ++axis) {
    Real idx = position[axis];
    Real offset = 0;
    Real const upper = Real(dims[axis] - 1);
    stencil.outside[axis] = idx < Real(0) || idx > upper;
    if (idx < Real(0)) {
      offset = idx;
      idx = Real(0);
    } else if (idx > upper) {
      offset = idx - upper;
      idx = upper;
    }
    stencil.penalty += out_of_bounds_penalty * offset * offset;
    stencil.penalty_gradient[axis] = Real(2) * out_of_bounds_penalty * offset;
    Real const first = tmol::portable::math::floor(idx - Real(1));
    cubic_bspline_weights_and_derivatives(
        idx - first - Real(1),
        stencil.weight[axis],
        stencil.weight_derivative[axis]);
    int const first_i = static_cast<int>(first);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int tap = 0; tap < 4; ++tap) {
      stencil.index[axis][tap] = mirror_grid_index(first_i + tap, dims[axis]);
    }
  }
  return stencil;
}

template <typename T>
TMOL_HOST_DEVICE_FUNC T select4(int i, T v0, T v1, T v2, T v3) {
  return i == 0 ? v0 : (i == 1 ? v1 : (i == 2 ? v2 : v3));
}

#ifdef __CUDACC__
// A contiguous allocation can start at an odd voxel (or row). Check the
// actual address and mirrored taps before reading 16 bytes at a time.
__device__ __forceinline__ void load_pair_row(
    float2 const* row, int z0, int z1, int z2, int z3, float2 (&v)[4]) {
  if (z3 == z0 + 3 && (reinterpret_cast<uintptr_t>(row + z0) & 15) == 0) {
    // Adjacent mirrored indices differ by at most one, so all four ascend.
    auto p = reinterpret_cast<float4 const*>(row + z0);
    float4 a = __ldg(p), b = __ldg(p + 1);
    v[0] = {a.x, a.y};
    v[1] = {a.z, a.w};
    v[2] = {b.x, b.y};
    v[3] = {b.z, b.w};
  } else {
    v[0] = __ldg(row + z0);
    v[1] = __ldg(row + z1);
    v[2] = __ldg(row + z2);
    v[3] = __ldg(row + z3);
  }
}

// Contract both channels with the same separable stencil. Keep scalar tap
// selections outside the z dot products so nvcc can keep the stencil in GPRs.
__device__ __forceinline__ void contract_grid_pair(
    float2 const* plane,
    int ny,
    int nz,
    GridStencil<float> const& s,
    float& water,
    float (&sw)[3],
    float& bridge,
    float (&sb)[3]) {
  using Pair = tmol::portable::Vec<float, 2>;
  Pair val{}, gx{}, gy{}, gz{};
#pragma unroll 1
  for (int i = 0; i < 4; ++i) {
    int const ix =
        select4(i, s.index[0][0], s.index[0][1], s.index[0][2], s.index[0][3]);
    Pair cy{}, dy{}, dz{};
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
      int const iy = select4(
          j, s.index[1][0], s.index[1][1], s.index[1][2], s.index[1][3]);
      int const row_off = (ix * ny + iy) * nz;
      float2 v[4];
      load_pair_row(
          plane + row_off,
          s.index[2][0],
          s.index[2][1],
          s.index[2][2],
          s.index[2][3],
          v);
      Pair const c0{{v[0].x, v[0].y}}, c1{{v[1].x, v[1].y}},
          c2{{v[2].x, v[2].y}}, c3{{v[3].x, v[3].y}};
      auto const& w = s.weight[2];
      auto const& dw = s.weight_derivative[2];
      Pair const cz = w[0] * c0 + w[1] * c1 + w[2] * c2 + w[3] * c3;
      Pair const dz_ij = dw[0] * c0 + dw[1] * c1 + dw[2] * c2 + dw[3] * c3;
      float const wy = select4(
          j, s.weight[1][0], s.weight[1][1], s.weight[1][2], s.weight[1][3]);
      float const dwy = select4(
          j,
          s.weight_derivative[1][0],
          s.weight_derivative[1][1],
          s.weight_derivative[1][2],
          s.weight_derivative[1][3]);
      cy += wy * cz;
      dy += dwy * cz;
      dz += wy * dz_ij;
    }
    float const wx = select4(
        i, s.weight[0][0], s.weight[0][1], s.weight[0][2], s.weight[0][3]);
    float const dwx = select4(
        i,
        s.weight_derivative[0][0],
        s.weight_derivative[0][1],
        s.weight_derivative[0][2],
        s.weight_derivative[0][3]);
    val += wx * cy;
    gx += dwx * cy;
    gy += wx * dy;
    gz += wx * dz;
  }
  water = val[0];
  bridge = val[1];
  sw[0] = s.outside[0] ? 0 : gx[0];
  sb[0] = s.outside[0] ? 0 : gx[1];
  sw[1] = s.outside[1] ? 0 : gy[0];
  sb[1] = s.outside[1] ? 0 : gy[1];
  sw[2] = s.outside[2] ? 0 : gz[0];
  sb[2] = s.outside[2] ? 0 : gz[1];
}
#endif

// Value and index-space gradient of one coefficient grid at a stencil,
// factored into 3-stage separable 1D contractions (z -> y -> x).
template <tmol::Device D, typename Real, typename Coefficients>
TMOL_HOST_DEVICE_FUNC void contract_grid(
    TMOL_THREAD Coefficients const& coefficients,
    int grid,
    TMOL_THREAD GridStencil<Real> const& s,
    TMOL_THREAD Real& value,
    TMOL_THREAD Real* gradient) {
  int const ix0 = s.index[0][0], ix1 = s.index[0][1], ix2 = s.index[0][2],
            ix3 = s.index[0][3];
  int const iy0 = s.index[1][0], iy1 = s.index[1][1], iy2 = s.index[1][2],
            iy3 = s.index[1][3];
  int const iz0 = s.index[2][0], iz1 = s.index[2][1], iz2 = s.index[2][2],
            iz3 = s.index[2][3];
  Real const wx0 = s.weight[0][0], wx1 = s.weight[0][1], wx2 = s.weight[0][2],
             wx3 = s.weight[0][3];
  Real const wy0 = s.weight[1][0], wy1 = s.weight[1][1], wy2 = s.weight[1][2],
             wy3 = s.weight[1][3];
  Real const wz0 = s.weight[2][0], wz1 = s.weight[2][1], wz2 = s.weight[2][2],
             wz3 = s.weight[2][3];
  Real const dwx0 = s.weight_derivative[0][0], dwx1 = s.weight_derivative[0][1],
             dwx2 = s.weight_derivative[0][2], dwx3 = s.weight_derivative[0][3];
  Real const dwy0 = s.weight_derivative[1][0], dwy1 = s.weight_derivative[1][1],
             dwy2 = s.weight_derivative[1][2], dwy3 = s.weight_derivative[1][3];
  Real const dwz0 = s.weight_derivative[2][0], dwz1 = s.weight_derivative[2][1],
             dwz2 = s.weight_derivative[2][2], dwz3 = s.weight_derivative[2][3];

#if defined(__CUDA_ARCH__)
  auto const* __restrict__ base_p =
      coefficients.data() + int64_t(grid) * coefficients.stride(0);
  int const ny = int(coefficients.size(2));
  int const nz = int(coefficients.size(3));
#else
  auto const plane = coefficients[grid];
#endif
  Real val = Real(0);
  Real gx = Real(0);
  Real gy = Real(0);
  Real gz = Real(0);

#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
  for (int i = 0; i < 4; ++i) {
    int const ix = select4(i, ix0, ix1, ix2, ix3);
#if defined(__CUDA_ARCH__)
    int const x_base = ix * ny;
#else
    auto const slice = plane[ix];
#endif
    Real cy = Real(0);
    Real dy_i = Real(0);
    Real dz_i = Real(0);
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int j = 0; j < 4; ++j) {
      int const iy = select4(j, iy0, iy1, iy2, iy3);
#if defined(__CUDA_ARCH__)
      int const row_off = (x_base + iy) * nz;
      Real const c0 = ldg_grid_coeff<Real>(base_p + (row_off + iz0));
      Real const c1 = ldg_grid_coeff<Real>(base_p + (row_off + iz1));
      Real const c2 = ldg_grid_coeff<Real>(base_p + (row_off + iz2));
      Real const c3 = ldg_grid_coeff<Real>(base_p + (row_off + iz3));
#else
      auto const row = slice[iy];
      Real const c0 = load_grid_coeff<Real>(row[iz0]);
      Real const c1 = load_grid_coeff<Real>(row[iz1]);
      Real const c2 = load_grid_coeff<Real>(row[iz2]);
      Real const c3 = load_grid_coeff<Real>(row[iz3]);
#endif
      Real const cz = wz0 * c0 + wz1 * c1 + wz2 * c2 + wz3 * c3;
      Real const dz_ij = dwz0 * c0 + dwz1 * c1 + dwz2 * c2 + dwz3 * c3;
      Real const wy_j = select4(j, wy0, wy1, wy2, wy3);
      cy += wy_j * cz;
      dy_i += select4(j, dwy0, dwy1, dwy2, dwy3) * cz;
      dz_i += wy_j * dz_ij;
    }
    Real const wx_i = select4(i, wx0, wx1, wx2, wx3);
    val += wx_i * cy;
    gx += select4(i, dwx0, dwx1, dwx2, dwx3) * cy;
    gy += wx_i * dy_i;
    gz += wx_i * dz_i;
  }

  value = val;
  gradient[0] = s.outside[0] ? Real(0) : gx;
  gradient[1] = s.outside[1] ? Real(0) : gy;
  gradient[2] = s.outside[2] ? Real(0) : gz;
}

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
