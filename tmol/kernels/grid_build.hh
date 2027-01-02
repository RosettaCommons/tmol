// Receptor grid setup. The first 11 tensors and all results live on D.
// The final four inputs are small immutable host records, also for CUDA.
#pragma once

#include <tmol/kernels/registry.hh>
#include <tmol/score/gridscore/potentials/grid_build.impl.hh>

namespace tmol::kernels {
template <
    template <Device> class Ops,
    Device D,
    class Real,
    template <class, size_t, Device> class Pack>
void build_receptor_grid(const StageCtx& s, Real spacing) {
  using namespace score::gridscore::potentials;
  using score::elec::potentials::ElecGlobalParams;
  using score::ljlk::potentials::LJGlobalParams;

  bool const lk = s.out.size() == 7;
  check(
      s.a.size() == 15 && (lk || s.out.size() == 4) && s.a.ptr && s.out.ptr,
      "incorrect receptor grid arguments");
  check(std::isfinite(spacing) && spacing > 0, "invalid voxel spacing");
  Views<D> in{s.a}, out{s.out};
  auto xyz = in.template v<Real, 2>(0, {-1, 3});
  auto probes = in.template v<int64_t, 1>(4);
  int64_t n = xyz.size(0), k = probes.size(0);
  check(
      n && k && in[5].shape[0] > 0 && in[6].shape[0] >= 2,
      "empty receptor, probes, parameter or cell table");

  Views<Device::CPU> host{s.a};
  auto lj = host.template v<LJGlobalParams<Real>, 1>(11, {1});
  auto elec = host.template v<ElecGlobalParams<Real>, 1>(12, {1});
  auto weights = host.template v<double, 1>(13, {4});
  auto dims = host.template v<int64_t, 1>(14, {3});
  auto nx = dims[0], ny = dims[1], nz = dims[2];
  check(
      nx > 0 && ny > 0 && nz > 0 && nx <= (INT32_MAX - 1) / k / ny / nz,
      "grid dimensions must fit 32-bit work indices");
  int64_t voxels = nx * ny * nz;
  auto optional = [&](size_t i) -> TView<Real, 2, D> {
    if (!lk) return {};
    return out(i, {k, voxels});
  };
  ContextManager mgr;
  GridBuildDispatch<Ops, D, Real, int64_t, Pack>::build(
      mgr,
      xyz,
      in(1, {n}),
      in(2, {n}),
      in(3, {lk ? n : -1, lk ? 4 : -1, lk ? 3 : -1}),
      probes,
      in(5, {-1}),
      lj[0],
      elec[0],
      GridBuildLKWeights<Real>{
          Real(weights[0]),
          Real(weights[1]),
          Real(weights[2]),
          Real(weights[3])},
      in(6, {-1}),
      in(7, {-1}),
      in(8, {3}),
      in(9, {3}),
      in(10, {3}),
      nx,
      ny,
      nz,
      spacing,
      lk,
      out(0, {k, voxels}),
      out(1, {k, voxels}),
      out(2, {k, voxels}),
      optional(4),
      optional(5),
      optional(6),
      out(3, {voxels}));
}
}  // namespace tmol::kernels
