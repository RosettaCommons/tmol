#pragma once
#include "native_kinematics.hh"
#include "kernel_segscan.cuh"
#include <tmol/utility/portable/scan_workspace.hh>
#include <moderngpu/transform.hxx>
#include <tmol/utility/nvtx.hh>
namespace tmol {
namespace kinematics {
#define f1f2Vectors Eigen::Matrix<Real, 6, 1>
#define Coord Eigen::Matrix<Real, 3, 1>
template <typename Real>
struct f1f2VecsRawBuffer {
  Real data[6];
};

// Reverse scans reduce forces across branch points. Only the largest
// generation needs storage because all generations use the same stream.
template <typename Int>
auto getScanBufferSize(
    TView<KinForestGenData<Int>, 1, tmol::Device::CPU> gens, Int nt, Int vt)
    -> mgpu::tuple<Int, Int, Int> {
  auto ngens = gens.size(0) - 1;
  int64_t scanSize = 0;
  for (int gen = 0; gen < ngens; ++gen) {
    int64_t node_begin = gens[gen].node_start;
    int64_t scan_begin = gens[gen].scan_start;
    int64_t node_end = gens[gen + 1].node_start;
    int64_t scan_end = gens[gen + 1].scan_start;
    if (node_begin < 0 || scan_begin < 0 || node_end < node_begin
        || scan_end < scan_begin)
      throw std::invalid_argument("Nonmonotonic kinematic scan generations");
    int64_t nnodes = node_end - node_begin;
    int64_t nsegs = scan_end - scan_begin;
    if (nnodes > std::numeric_limits<int64_t>::max() - nsegs)
      throw std::overflow_error("Kinematic scan generation exceeds capacity");
    scanSize = std::max(nnodes + nsegs, scanSize);
  }
  auto sizes = portable::scan_workspace_sizes<Int>(scanSize, nt, vt);
  return {sizes[0], sizes[1], sizes[2]};
}

// the composite operation for the backward pass: sum f1s & f2s
template <tmol::Device D, typename Real, typename Int>
struct f1f2compose_t : public std::binary_function<
                           f1f2VecsRawBuffer<Real>,
                           f1f2VecsRawBuffer<Real>,
                           f1f2VecsRawBuffer<Real>> {
  MGPU_HOST_DEVICE f1f2VecsRawBuffer<Real> operator()(
      f1f2VecsRawBuffer<Real> p, f1f2VecsRawBuffer<Real> i) const {
    f1f2Vectors ab =
        Eigen::Map<f1f2Vectors>(i.data) + Eigen::Map<f1f2Vectors>(p.data);

    return *((f1f2VecsRawBuffer<Real>*)ab.data());
  }
};

template <class Real, class Int>
void forward_kinematics_cuda_native(
    mgpu::context_t& context,
    TView<KinDofs<Real>, 1, Device::CUDA> dofs,
    TView<Int, 1, Device::CUDA> nodes,
    TView<Int, 1, Device::CUDA> scans,
    TView<KinForestGenData<Int>, 1, Device::CPU> gens,
    TView<KinForestParams<Int>, 1, Device::CUDA> kintree,
    TView<KinTransform<Real>, 1, Device::CUDA> HTs,
    TView<KinCoord<Real>, 1, Device::CUDA> xs) {
  constexpr Device D = Device::CUDA;
  using Transform = KinTransform<Real>;
  constexpr int warps = 4;
  int const num_atoms = dofs.size(0);

  // dofs -> HTs
  nvtx_range_push("dispatch::dof2ht");
  auto k_dof2ht = ([=] EIGEN_DEVICE_FUNC(int i) {
    DOFtype doftype = (DOFtype)kintree[i].doftype;
    if (doftype == ROOT) {
      HTs[i] = Transform::Identity();
    } else if (doftype == JUMP) {
      HTs[i] = common<D, Real, Int>::jumpTransform(dofs[i]);
    } else if (doftype == BOND) {
      HTs[i] = common<D, Real, Int>::bondTransform(dofs[i]);
    }
  });

  mgpu::transform(k_dof2ht, num_atoms, context);
  nvtx_range_pop();

  auto ngens = gens.size(0) - 1;
  for (int gen = 0; gen < ngens; ++gen) {
    int nodestart = gens[gen].node_start, scanstart = gens[gen].scan_start;

    int nnodes = gens[gen + 1].node_start - nodestart;
    int nscans = gens[gen + 1].scan_start - scanstart;
    if (!nscans || !nnodes) continue;

    // Keep the transform reduction tree local to each path. A global scan
    // changes floating-point association when unrelated poses precede it.
    auto k_scan = [=] MGPU_DEVICE(int tid, int cta) {
      int path = warps * cta + tid / 32;
      if (path >= nscans) return;
      int lane = tid % 32;
      int start = scans[scanstart + path];
      int stop = path + 1 == nscans ? nnodes : scans[scanstart + path + 1];
      if (start < 0 || stop > nnodes || stop <= start) return;
      Transform carry = Transform::Identity();
      for (int base = start;; base += 32) {
        int count = min(stop - base, 32);
        int node = lane < count ? nodes[nodestart + base + lane] : -1;
        bool valid = node >= 0 && node < num_atoms;
        Transform value = Transform::Identity();
        if (valid) value = HTs[node];
        if (lane == 0 && base != start) value = value * carry;
        for (int offset = 1; offset < count; offset *= 2) {
          Transform prefix;
#pragma unroll
          for (int i = 0; i < 16; ++i)
            prefix(i) = __shfl_up_sync(0xffffffff, value(i), offset);
          if (lane >= offset) value = value * prefix;
        }
        // Paths may share their initial atom, which is already in world space.
        if (valid && (base != start || lane != 0)) HTs[node] = value;
        if (stop - base <= 32) break;
#pragma unroll
        for (int i = 0; i < 16; ++i)
          carry(i) = __shfl_sync(0xffffffff, value(i), 31);
      }
    };
    mgpu::cta_launch<warps * 32>(k_scan, 1 + (nscans - 1) / warps, context);
  }

  // copy atom positions
  auto k_getcoords = ([=] EIGEN_DEVICE_FUNC(int i) {
    assert(i < HTs.size(0) && i >= 0);
    xs[i] = HTs[i].block(3, 0, 1, 3).transpose();
  });

  mgpu::transform(k_getcoords, num_atoms, context);
}

template <class Real, class Int, class SumReal = Real>
void kin_derivatives_cuda_native(
    mgpu::context_t& context,
    TView<KinCoord<Real>, 1, Device::CUDA> dVdx,
    TView<KinTransform<Real>, 1, Device::CUDA> hts,
    TView<KinDofs<Real>, 1, Device::CUDA> dofs,
    TView<Int, 1, Device::CUDA> nodes,
    TView<Int, 1, Device::CUDA> scans,
    TView<KinForestGenData<Int>, 1, Device::CPU> gens,
    TView<KinForestParams<Int>, 1, Device::CUDA> kintree,
    TView<Eigen::Matrix<SumReal, 6, 1>, 1, Device::CUDA> f1f2s,
    TView<KinDofs<Real>, 1, Device::CUDA> dsc_ddofs,
    TView<Eigen::Matrix<SumReal, 6, 1>, 1, Device::CUDA> scanCarryout,
    TView<int, 1, Device::CUDA> scanCodes,
    TView<Int, 1, Device::CUDA> LBS,
    TView<Eigen::Matrix<SumReal, 6, 1>, 1, Device::CUDA> f1f2scan) {
  constexpr Device D = Device::CUDA;
  using launch_t = mgpu::launch_params_t<256, 3>;
  int const num_atoms = dVdx.size(0);
  f1f2VecsRawBuffer<SumReal> init = {0, 0, 0, 0, 0, 0};  // identity

  // Preserve coordinate arithmetic in Real, but allow wider scan and atomic
  // sums when branches contribute to the same destination. Cast once before
  // the existing degree-of-freedom derivative calculation.
  // calculate f1s and f2s from dVdx and HT
  nvtx_range_push("dispatch::ddof2ht");
  auto k_f1f2s = ([=] EIGEN_DEVICE_FUNC(int i) {
    Coord trans = hts[i].block(3, 0, 1, 3).transpose();
    Coord f1 =
        dVdx[i].isZero(0) ? dVdx[i] : trans.cross(trans - dVdx[i]).transpose();
    f1f2s[i].topRows(3) = f1.template cast<SumReal>();
    f1f2s[i].bottomRows(3) = dVdx[i].template cast<SumReal>();
  });

  // mgpu::standard_context_t context;
  mgpu::transform(k_f1f2s, num_atoms, context);
  nvtx_range_pop();

  auto ngens = gens.size(0) - 1;
  for (int gen = 0; gen < ngens; ++gen) {
    int nodestart = gens[gen].node_start, scanstart = gens[gen].scan_start;
    int nnodes = gens[gen + 1].node_start - nodestart;
    int nscans = gens[gen + 1].scan_start - scanstart;

    if (nnodes == 0 && nscans == 0) {
      continue;
    }

    // reindexing function
    nvtx_range_push("dispatch::dsegscan");
    auto k_reindex = [=] MGPU_DEVICE(int index, int seg, int rank) {
      assert(nodestart + index < nodes.size(0) && nodestart + index >= 0);
      assert(
          nodes[nodestart + index] < f1f2s.size(0)
          && nodes[nodestart + index] >= 0);
      return *(
          (f1f2VecsRawBuffer<SumReal>*)f1f2s[nodes[nodestart + index]].data());
    };

    auto k_direct_accum = [=] MGPU_DEVICE(
                              int index, f1f2VecsRawBuffer<SumReal> val) {
      int dst = nodes[nodestart + index];
      for (int kk = 0; kk < 6; ++kk) {
        atomicAdd(&(f1f2s[dst][kk]), val.data[kk]);
      }
    };
    bool fused =
        tmol::kinematics::kernel_segscan_fused<launch_t, mgpu::scan_type_exc>(
            k_reindex,
            nnodes,
            &scans.data()[scanstart],
            nscans,
            (f1f2VecsRawBuffer<SumReal>*)(f1f2scan.data()->data()),
            k_direct_accum,
            (f1f2VecsRawBuffer<SumReal>*)(scanCarryout.data()->data()),
            &scanCodes.data()[0],
            &LBS.data()[0],
            f1f2compose_t<D, SumReal, Int>(),
            init,
            context);
    nvtx_range_pop();

    if (!fused) {
      // unindex for gen i.  ENSURE ATOMIC
      nvtx_range_push("dispatch::dunindex");
      auto k_unindex = [=] MGPU_DEVICE(int index) {
        assert(nodestart + index < nodes.size(0) && nodestart + index >= 0);
        assert(
            nodes[nodestart + index] < f1f2s.size(0)
            && nodes[nodestart + index] >= 0);
        for (int kk = 0; kk < 6; ++kk) {
          atomicAdd(
              &(f1f2s[nodes[nodestart + index]][kk]), f1f2scan[index][kk]);
        }
      };

      mgpu::transform(k_unindex, nnodes, context);
      nvtx_range_pop();
    }
  }

  nvtx_range_push("dispatch::f1f2_to_deriv");
  auto k_f1f2s2derivs = ([=] EIGEN_DEVICE_FUNC(int i) {
    Vec<Real, 3> f1 = f1f2s[i].topRows(3).template cast<Real>();
    Vec<Real, 3> f2 = f1f2s[i].bottomRows(3).template cast<Real>();
    if (kintree[i].doftype == ROOT) {
      dsc_ddofs[i] = Vec<Real, 9>::Constant(0);
    } else if (kintree[i].doftype == JUMP) {
      dsc_ddofs[i] = common<D, Real, Int>::jumpDerivatives(
          dofs[i], hts[i], hts[kintree[i].parent], f1, f2);
    } else if (kintree[i].doftype == BOND) {
      dsc_ddofs[i] = common<D, Real, Int>::bondDerivatives(
          dofs[i], hts[i], hts[kintree[i].parent], f1, f2);
    }
  });

  mgpu::transform(k_f1f2s2derivs, num_atoms, context);
  nvtx_range_pop();
}
#undef f1f2Vectors
#undef Coord
}  // namespace kinematics
}  // namespace tmol
