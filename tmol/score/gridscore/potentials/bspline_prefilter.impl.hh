#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

#include <tmol/score/gridscore/potentials/bspline_prefilter.hh>
#include <tmol/utility/portable/device.hh>

#ifdef __CUDACC__
#include <tmol/kernels/ops.hh>
#endif

namespace tmol {
namespace score {
namespace gridscore {
namespace potentials {

namespace bspline_prefilter_detail {

// Exact FP64 Thomas LU upper-diagonal factor c'[k] for the mirror-boundary
// cubic B-spline tridiagonal system. Reaches an exact 0-ULP FP64 fixed point
// 2 - sqrt(3) at k == 15, eliminating factor buffer allocations and host-device
// transfers while staying CUDA-graph safe for arbitrary axis lengths.
constexpr double kThomasCpInf = 0.2679491924311227;
constexpr double kThomasSInf = 1.6076951545867362;  // 6.0 * kThomasCpInf
constexpr int64_t kThomasFixedPoint = 15;

TMOL_HOST_DEVICE_FUNC double thomas_cp(int64_t k) {
  switch (k) {
    case 0:
      return 0.5;
    case 1:
      return 0.2857142857142857;
    case 2:
      return 0.26923076923076922;
    case 3:
      return 0.26804123711340205;
    case 4:
      return 0.26795580110497236;
    case 5:
      return 0.2679496669133975;
    case 6:
      return 0.26794922649742164;
    case 7:
      return 0.26794919487697294;
    case 8:
      return 0.26794919260672684;
    case 9:
      return 0.2679491924437305;
    case 10:
      return 0.26794919243202792;
    case 11:
      return 0.2679491924311877;
    case 12:
      return 0.26794919243112736;
    case 13:
      return 0.26794919243112303;
    case 14:
      return 0.26794919243112275;
    default:
      return kThomasCpInf;
  }
}

TMOL_HOST_DEVICE_FUNC void thomas_last_row(
    int64_t n, double& s_last, double& w_last) {
  double const prev_cp = thomas_cp(n - 2);
  double const inv_d = 1.0 / (4.0 - 2.0 * prev_cp);
  s_last = 6.0 * inv_d;
  w_last = 2.0 * inv_d;
}

TMOL_HOST_DEVICE_FUNC void solve_line_strided(
    double* ptr, int64_t n, int64_t stride) {
  double s_last, w_last;
  thomas_last_row(n, s_last, w_last);

  // Forward sweep.
  double carry = 1.5 * ptr[0];
  ptr[0] = carry;
  int64_t const prefix_end =
      n - 1 < kThomasFixedPoint ? n - 1 : kThomasFixedPoint;
  for (int64_t k = 1; k < prefix_end; ++k) {
    double const w = thomas_cp(k);
    double const s = 6.0 * w;
    carry = s * ptr[k * stride] - w * carry;
    ptr[k * stride] = carry;
  }
  for (int64_t k = prefix_end; k < n - 1; ++k) {
    carry = kThomasSInf * ptr[k * stride] - kThomasCpInf * carry;
    ptr[k * stride] = carry;
  }
  carry = s_last * ptr[(n - 1) * stride] - w_last * carry;
  ptr[(n - 1) * stride] = carry;

  // Backward sweep.
  for (int64_t k = n - 2; k >= prefix_end; --k) {
    carry = ptr[k * stride] - kThomasCpInf * carry;
    ptr[k * stride] = carry;
  }
  for (int64_t k = prefix_end - 1; k >= 0; --k) {
    double const cp = thomas_cp(k);
    carry = ptr[k * stride] - cp * carry;
    ptr[k * stride] = carry;
  }
}

#ifdef __CUDACC__

__global__ void bspline_strided_axis_kernel(
    double* __restrict__ data, int64_t n, int64_t stride, int64_t lines) {
  int64_t const step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t line =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       line < lines;
       line += step) {
    int64_t const outer = line / stride;
    int64_t const inner = line - outer * stride;
    double* const base = data + outer * (n * stride) + inner;
    solve_line_strided(base, n, stride);
  }
}

// Warp-cooperative 32x32 shared-memory transpose for the contiguous Z-axis.
// Every global read/write is coalesced across 32 consecutive doubles, bank
// conflicts are avoided with a +1 stride, and the last tile stays resident in
// shared memory across the forward-to-backward turn.
template <int WarpsPerBlock>
__global__ void bspline_z_axis_kernel(
    double* __restrict__ data, int64_t nz, int64_t lines) {
  __shared__ double smem[WarpsPerBlock][32][33];

  int const warp_id = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int64_t const n_tiles = (nz + 31) / 32;

  double s_last, w_last;
  thomas_last_row(nz, s_last, w_last);

  int64_t const step = static_cast<int64_t>(gridDim.x) * WarpsPerBlock * 32;
  for (int64_t line_base =
           (static_cast<int64_t>(blockIdx.x) * WarpsPerBlock + warp_id) * 32;
       line_base < lines;
       line_base += step) {
    int const n_lines = static_cast<int>(
        lines - line_base < 32 ? (lines - line_base) : int64_t(32));

    // Forward pass across tiles 0 .. n_tiles - 1.
    double carry = 0.0;
    for (int64_t t = 0; t < n_tiles; ++t) {
      int64_t const start = t * 32;
      int const tlen =
          static_cast<int>(nz - start < 32 ? (nz - start) : int64_t(32));

      for (int l = 0; l < n_lines; ++l) {
        if (lane < tlen) {
          smem[warp_id][lane][l] = data[(line_base + l) * nz + start + lane];
        }
      }
      __syncwarp();

      if (lane < n_lines) {
        for (int j = 0; j < tlen; ++j) {
          int64_t const k = start + j;
          double const x = smem[warp_id][j][lane];
          if (k == 0) {
            carry = 1.5 * x;
          } else if (k == nz - 1) {
            carry = s_last * x - w_last * carry;
          } else if (k < kThomasFixedPoint) {
            double const w = thomas_cp(k);
            carry = (6.0 * w) * x - w * carry;
          } else {
            carry = kThomasSInf * x - kThomasCpInf * carry;
          }
          smem[warp_id][j][lane] = carry;
        }
      }
      __syncwarp();

      // Keep the final tile in shared memory for the backward sweep.
      if (t + 1 < n_tiles) {
        for (int l = 0; l < n_lines; ++l) {
          if (lane < tlen) {
            data[(line_base + l) * nz + start + lane] = smem[warp_id][lane][l];
          }
        }
        __syncwarp();
      }
    }

    // Backward pass across tiles n_tiles - 1 .. 0.
    for (int64_t t = n_tiles - 1; t >= 0; --t) {
      int64_t const start = t * 32;
      int const tlen =
          static_cast<int>(nz - start < 32 ? (nz - start) : int64_t(32));

      if (t + 1 < n_tiles) {
        for (int l = 0; l < n_lines; ++l) {
          if (lane < tlen) {
            smem[warp_id][lane][l] = data[(line_base + l) * nz + start + lane];
          }
        }
        __syncwarp();
      }

      if (lane < n_lines) {
        int j_start = tlen - 1;
        if (t + 1 == n_tiles) {
          carry = smem[warp_id][j_start][lane];
          --j_start;
        }
        for (int j = j_start; j >= 0; --j) {
          int64_t const k = start + j;
          double const cp = k < kThomasFixedPoint ? thomas_cp(k) : kThomasCpInf;
          carry = smem[warp_id][j][lane] - cp * carry;
          smem[warp_id][j][lane] = carry;
        }
      }
      __syncwarp();

      for (int l = 0; l < n_lines; ++l) {
        if (lane < tlen) {
          data[(line_base + l) * nz + start + lane] = smem[warp_id][lane][l];
        }
      }
      __syncwarp();
    }
  }
}

#endif

}  // namespace bspline_prefilter_detail

template <template <tmol::Device> class DeviceOps, tmol::Device D>
void BSplinePrefilterDispatch<DeviceOps, D>::prefilter_3d_inplace(
    ContextManager& mgr, TView<double, 4, D> data) {
  (void)mgr;
  using namespace bspline_prefilter_detail;

  int64_t const batch = data.size(0);
  int64_t const nx = data.size(1);
  int64_t const ny = data.size(2);
  int64_t const nz = data.size(3);
  if (batch <= 0 || nx <= 0 || ny <= 0 || nz <= 0) return;

  double* const ptr = data.data();

#ifdef __CUDACC__
  if constexpr (D == tmol::Device::CUDA) {
    auto stream_scope = DeviceOps<tmol::Device::CUDA>::torch_stream();
    cudaStream_t stream = tmol::kernels::detail::tu_cuda_stream();
    constexpr int64_t kMaxGridX = 1LL << 20;
    auto capped_blocks = [](int64_t lines, int64_t per_block) -> int {
      int64_t const needed = (lines - 1) / per_block + 1;
      return static_cast<int>(needed < kMaxGridX ? needed : kMaxGridX);
    };
    if (nx > 1) {
      int64_t const stride = ny * nz;
      int64_t const lines = batch * stride;
      constexpr int threads = 256;
      int const blocks = capped_blocks(lines, threads);
      bspline_strided_axis_kernel<<<blocks, threads, 0, stream>>>(
          ptr, nx, stride, lines);
      tmol::kernels::detail::check_cuda(cudaGetLastError());
    }
    if (ny > 1) {
      int64_t const stride = nz;
      int64_t const lines = batch * nx * nz;
      constexpr int threads = 256;
      int const blocks = capped_blocks(lines, threads);
      bspline_strided_axis_kernel<<<blocks, threads, 0, stream>>>(
          ptr, ny, stride, lines);
      tmol::kernels::detail::check_cuda(cudaGetLastError());
    }
    if (nz > 1) {
      int64_t const lines = batch * nx * ny;
      constexpr int warps = 2;
      constexpr int lines_per_block = warps * 32;
      int const blocks = capped_blocks(lines, lines_per_block);
      bspline_z_axis_kernel<warps>
          <<<blocks, warps * 32, 0, stream>>>(ptr, nz, lines);
      tmol::kernels::detail::check_cuda(cudaGetLastError());
    }
    return;
  }
#endif

  if constexpr (D == tmol::Device::CPU) {
    constexpr int64_t kMaxRangeChunk = std::numeric_limits<int>::max();
    // Axis X: parallelize over (batch, y) slices, SIMD-vectorized over z.
    if (nx > 1) {
      double s_last, w_last;
      thomas_last_row(nx, s_last, w_last);
      int64_t const plane_stride = ny * nz;
      int64_t const prefix_end =
          nx - 1 < kThomasFixedPoint ? nx - 1 : kThomasFixedPoint;
      int64_t const n_slices = batch * ny;
      for (int64_t chunk_off = 0; chunk_off < n_slices;
           chunk_off += kMaxRangeChunk) {
        int const chunk = static_cast<int>(
            std::min<int64_t>(n_slices - chunk_off, kMaxRangeChunk));
        DeviceOps<tmol::Device::CPU>::foreach_independent_range(
            chunk, [&](int b, int e) {
              for (int64_t local = b; local < e; ++local) {
                int64_t const slice = chunk_off + local;
                int64_t const c = slice / ny;
                int64_t const y = slice - c * ny;
                double* const base = ptr + (c * nx * ny + y) * nz;
                // Forward sweep.
                for (int64_t z = 0; z < nz; ++z) {
                  base[z] *= 1.5;
                }
                for (int64_t x = 1; x < prefix_end; ++x) {
                  double const w = thomas_cp(x);
                  double const s = 6.0 * w;
                  double* const cur = base + x * plane_stride;
                  double const* const prev = cur - plane_stride;
                  for (int64_t z = 0; z < nz; ++z) {
                    cur[z] = s * cur[z] - w * prev[z];
                  }
                }
                for (int64_t x = prefix_end; x < nx - 1; ++x) {
                  double* const cur = base + x * plane_stride;
                  double const* const prev = cur - plane_stride;
                  for (int64_t z = 0; z < nz; ++z) {
                    cur[z] = kThomasSInf * cur[z] - kThomasCpInf * prev[z];
                  }
                }
                {
                  double* const cur = base + (nx - 1) * plane_stride;
                  double const* const prev = cur - plane_stride;
                  for (int64_t z = 0; z < nz; ++z) {
                    cur[z] = s_last * cur[z] - w_last * prev[z];
                  }
                }
                // Backward sweep.
                for (int64_t x = nx - 2; x >= prefix_end; --x) {
                  double* const cur = base + x * plane_stride;
                  double const* const next = cur + plane_stride;
                  for (int64_t z = 0; z < nz; ++z) {
                    cur[z] -= kThomasCpInf * next[z];
                  }
                }
                for (int64_t x = prefix_end - 1; x >= 0; --x) {
                  double const cp = thomas_cp(x);
                  double* const cur = base + x * plane_stride;
                  double const* const next = cur + plane_stride;
                  for (int64_t z = 0; z < nz; ++z) {
                    cur[z] -= cp * next[z];
                  }
                }
              }
            });
      }
    }

    // Axis Y: parallelize over (batch, x) planes, SIMD-vectorized over z.
    if (ny > 1) {
      double s_last, w_last;
      thomas_last_row(ny, s_last, w_last);
      int64_t const prefix_end =
          ny - 1 < kThomasFixedPoint ? ny - 1 : kThomasFixedPoint;
      int64_t const n_planes = batch * nx;
      for (int64_t chunk_off = 0; chunk_off < n_planes;
           chunk_off += kMaxRangeChunk) {
        int const chunk = static_cast<int>(
            std::min<int64_t>(n_planes - chunk_off, kMaxRangeChunk));
        DeviceOps<tmol::Device::CPU>::foreach_independent_range(
            chunk, [&](int b, int e) {
              for (int64_t local = b; local < e; ++local) {
                int64_t const plane = chunk_off + local;
                double* const base = ptr + plane * (ny * nz);
                // Forward sweep.
                for (int64_t z = 0; z < nz; ++z) {
                  base[z] *= 1.5;
                }
                for (int64_t y = 1; y < prefix_end; ++y) {
                  double const w = thomas_cp(y);
                  double const s = 6.0 * w;
                  double* const cur = base + y * nz;
                  double const* const prev = cur - nz;
                  for (int64_t z = 0; z < nz; ++z) {
                    cur[z] = s * cur[z] - w * prev[z];
                  }
                }
                for (int64_t y = prefix_end; y < ny - 1; ++y) {
                  double* const cur = base + y * nz;
                  double const* const prev = cur - nz;
                  for (int64_t z = 0; z < nz; ++z) {
                    cur[z] = kThomasSInf * cur[z] - kThomasCpInf * prev[z];
                  }
                }
                {
                  double* const cur = base + (ny - 1) * nz;
                  double const* const prev = cur - nz;
                  for (int64_t z = 0; z < nz; ++z) {
                    cur[z] = s_last * cur[z] - w_last * prev[z];
                  }
                }
                // Backward sweep.
                for (int64_t y = ny - 2; y >= prefix_end; --y) {
                  double* const cur = base + y * nz;
                  double const* const next = cur + nz;
                  for (int64_t z = 0; z < nz; ++z) {
                    cur[z] -= kThomasCpInf * next[z];
                  }
                }
                for (int64_t y = prefix_end - 1; y >= 0; --y) {
                  double const cp = thomas_cp(y);
                  double* const cur = base + y * nz;
                  double const* const next = cur + nz;
                  for (int64_t z = 0; z < nz; ++z) {
                    cur[z] -= cp * next[z];
                  }
                }
              }
            });
      }
    }

    // Axis Z: parallelize over (batch, x) planes; each line is contiguous in
    // L1.
    if (nz > 1) {
      int64_t const n_planes = batch * nx;
      for (int64_t chunk_off = 0; chunk_off < n_planes;
           chunk_off += kMaxRangeChunk) {
        int const chunk = static_cast<int>(
            std::min<int64_t>(n_planes - chunk_off, kMaxRangeChunk));
        DeviceOps<tmol::Device::CPU>::foreach_independent_range(
            chunk, [&](int b, int e) {
              for (int64_t local = b; local < e; ++local) {
                int64_t const plane = chunk_off + local;
                double* const plane_base = ptr + plane * (ny * nz);
                for (int64_t y = 0; y < ny; ++y) {
                  solve_line_strided(plane_base + y * nz, nz, 1);
                }
              }
            });
      }
    }
  }
}

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
