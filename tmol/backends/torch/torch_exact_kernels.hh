// Shared CPU/CUDA exact-math Torch kernel dispatch over portable TMol kernels.
#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <vector>

#include <tmol/backends/torch/torch_common.hh>
#ifdef __CUDACC__
#include <tmol/backends/cuda/score/common/device_operations.cuda.impl.cuh>
#include <tmol/pack/compiled/cuda_annealer.cuh>
#else
#include <tmol/backends/cpu/score/common/device_operations.cpu.impl.hh>
#include <tmol/pack/compiled/annealer_cpu_funnel.hh>
#endif

#include <tmol/kernels/lbfgs_armijo.hh>
#include <tmol/kernels/pack_ig.hh>
#include <tmol/kernels/pack_kin_io_opt.hh>
#include <tmol/kernels/score_bonded.hh>
#include <tmol/kernels/whole_pose_plan.hh>
#include <tmol/kinematics/compiled/native_pose_kinematics.impl.hh>
#include <tmol/pack/rotamer/conformer_dofs.hh>
#include <tmol/pack/rotamer/dunbrack/dispatch.impl.hh>
#include <tmol/score/common/connected_rotamer_dispatch.hh>
#include <tmol/score/common/pose_energy_accumulation.hh>
#include <tmol/score/hbond/potentials/gen_hbond_bases_ctx.hh>
#include <tmol/score/hbond/potentials/native_hbond_bases.hh>
#include <tmol/score/lk_ball/potentials/constants.hh>
#include <tmol/score/lk_ball/potentials/gen_pose_waters_ctx.hh>
#include <tmol/score/lk_ball/potentials/gen_pose_waters_native.hh>
#include <tmol/score/lk_ball/potentials/params.hh>

namespace tmol::torch_bridge {

template <typename T, size_t N, Device D>
using TorchPack = TPack<T, N, D>;

enum ExactScoreOp : int64_t {
  OP_BB_TORSION = 0,
  OP_CARTBONDED = 1,
  OP_GENBONDED = 2,
  OP_DUNBRACK = 3,
  OP_DISULFIDE = 4,
  OP_METAL = 5,
};

template <typename T, size_t N, Device D>
TPack<T, N, D> make_buf(native::IntList dims, bool zero) {
  return zero ? TPack<T, N, D>::zeros(dims) : TPack<T, N, D>::empty(dims);
}

template <typename Real>
inline Tensor cast_to_real(const Tensor& t) {
  auto target = enable_tensor_view<Real>::scalar_type();
  return t.scalar_type() == target ? t : t.to(target);
}

template <typename... Packs>
std::vector<Tensor> unpack_packs(std::tuple<Packs...>&& tup) {
  return std::apply(
      [](auto&&... p) { return std::vector<Tensor>{std::move(p.tensor)...}; },
      std::move(tup));
}

// Shared term-parameter view tuples for pose/rotamer forward & backward.
template <Device D, typename Real>
auto bb_views(const std::vector<Tensor>& a, size_t o) {
  using I = int32_t;
  using namespace score::backbone_torsion::potentials;
  return std::make_tuple(
      tv<Vec<I, 2>, 3, D>(a[o]),
      tv<I, 3, D>(a[o + 1]),
      tv<I, 2, D>(a[o + 2]),
      tv<I, 2, D>(a[o + 3]),
      tv<I, 1, D>(a[o + 4]),
      tv<I, 1, D>(a[o + 5]),
      tv<I, 1, D>(a[o + 6]),
      tv<UnresolvedAtomID<I>, 2, D>(a[o + 7]),
      tv<Real, 3, D>(a[o + 8]),
      tv<RamaTableParams<Real>, 1, D>(a[o + 9]),
      tv<Real, 4, D>(a[o + 10]),
      tv<RamaTableParams<Real>, 1, D>(a[o + 11]));
}

template <Device D, typename Real>
auto bb_rot_views(const std::vector<Tensor>& a, size_t o) {
  using I = int32_t;
  using namespace score::backbone_torsion::potentials;
  return std::make_tuple(
      tv<Vec<I, 2>, 3, D>(a[o]),
      tv<I, 3, D>(a[o + 1]),
      tv<I, 2, D>(a[o + 2]),
      tv<I, 2, D>(a[o + 3]),
      tv<I, 1, D>(a[o + 5]),
      tv<I, 1, D>(a[o + 6]),
      tv<UnresolvedAtomID<I>, 2, D>(a[o + 7]),
      tv<Real, 3, D>(a[o + 8]),
      tv<RamaTableParams<Real>, 1, D>(a[o + 9]),
      tv<Real, 4, D>(a[o + 10]),
      tv<RamaTableParams<Real>, 1, D>(a[o + 11]));
}

template <Device D, typename Real>
auto cart_common_views(const std::vector<Tensor>& a, size_t o) {
  using I = int32_t;
  return std::make_tuple(
      tv<Vec<I, 2>, 3, D>(a[o]),
      tv<Vec<I, 3>, 3, D>(a[o + 1]),
      tv<I, 2, D>(a[o + 2]),
      tv<I, 2, D>(a[o + 3]),
      tv<I, 2, D>(a[o + 4]),
      tv<I, 1, D>(a[o + 5]),
      tv<I, 2, D>(a[o + 6]),
      tv<Vec<I, 5>, 1, D>(a[o + 7]),
      tv<Vec<I, 2>, 1, D>(a[o + 8]),
      tv<Vec<I, 5>, 1, D>(a[o + 9]),
      tv<Vec<I, 5>, 1, D>(a[o + 10]),
      tv<Vec<Real, 7>, 1, D>(a[o + 11]),
      tv<Vec<I, 4>, 1, D>(a[o + 12]),
      tv<I, 1, D>(a[o + 13]));
}

template <Device D, typename Real>
auto genbonded_views(const std::vector<Tensor>& a, size_t o) {
  using I = int32_t;
  constexpr int H = score::genbonded::potentials::GB_MAX_HIER_DEPTH;
  return std::make_tuple(
      tv<Vec<I, 2>, 3, D>(a[o]),
      tv<Vec<I, 3>, 3, D>(a[o + 1]),
      tv<Vec<I, 5>, 1, D>(a[o + 2]),
      tv<I, 1, D>(a[o + 3]),
      tv<Vec<Real, 5>, 1, D>(a[o + 4]),
      tv<Vec<I, H>, 2, D>(a[o + 5]),
      tv<I, 2, D>(a[o + 6]),
      tv<I, 3, D>(a[o + 7]),
      tv<I, 2, D>(a[o + 8]),
      tv<I, 2, D>(a[o + 9]),
      tv<I, 1, D>(a[o + 10]),
      tv<Vec<I, 6>, 1, D>(a[o + 11]),
      tv<Vec<Real, 5>, 1, D>(a[o + 12]),
      tv<Vec<I, 5>, 1, D>(a[o + 13]),
      tv<Vec<Real, 5>, 1, D>(a[o + 14]));
}

template <Device D, typename Real>
auto dunbrack_views(const std::vector<Tensor>& a) {
  using I = int32_t;
  return std::make_tuple(
      tv<Vec<I, 2>, 3, D>(a[11]),
      tv<I, 3, D>(a[12]),
      tv<Real, 3, D>(a[13]),
      tv<Vec<int64_t, 2>, 1, D>(a[14]),
      tv<Vec<int64_t, 2>, 1, D>(a[15]),
      tv<Real, 3, D>(a[16]),
      tv<Real, 3, D>(a[17]),
      tv<Vec<int64_t, 2>, 1, D>(a[18]),
      tv<Vec<int64_t, 2>, 1, D>(a[19]),
      tv<Vec<Real, 2>, 1, D>(a[20]),
      tv<Vec<Real, 2>, 1, D>(a[21]),
      tv<Vec<Real, 2>, 1, D>(a[22]),
      tv<I, 1, D>(a[23]),
      tv<I, 1, D>(a[24]),
      tv<Real, 4, D>(a[25]),
      tv<Vec<int64_t, 3>, 1, D>(a[26]),
      tv<Vec<int64_t, 3>, 1, D>(a[27]),
      tv<Vec<Real, 3>, 1, D>(a[28]),
      tv<Vec<Real, 3>, 1, D>(a[29]),
      tv<Vec<Real, 3>, 1, D>(a[30]),
      tv<I, 1, D>(a[31]),
      tv<UnresolvedAtomID<I>, 3, D>(a[32]),
      tv<I, 1, D>(a[33]),
      tv<I, 1, D>(a[34]),
      tv<I, 1, D>(a[35]),
      tv<I, 1, D>(a[36]),
      tv<I, 1, D>(a[37]),
      tv<I, 1, D>(a[38]),
      tv<I, 1, D>(a[39]),
      tv<I, 1, D>(a[40]),
      tv<I, 1, D>(a[41]),
      tv<I, 1, D>(a[42]));
}

template <Device D, typename Real>
auto metal_views(const std::vector<Tensor>& a) {
  using I = int32_t;
  using namespace score::metal::potentials;
  return std::make_tuple(
      tv<Vec<I, 2>, 3, D>(a[11]),
      tv<I, 2, D>(a[12]),
      tv<I, 2, D>(a[13]),
      tv<I, 2, D>(a[14]),
      tv<I, 2, D>(a[15]),
      tv<MetalSiteParams<Real>, 3, D>(a[16]),
      tv<Vec<I, 2>, 2, D>(a[17]),
      tv<MetalFanParams<Real>, 2, D>(a[18]),
      tv<I, 3, D>(a[19]),
      tv<Real, 3, D>(a[20]),
      tv<MetalBridgeParams<Real>, 1, D>(a[21]));
}

// ---------------------------------------------------------------------------
// Exact-math score forward/backward & rotamer dispatch (6 score terms)
// ---------------------------------------------------------------------------
// The parameter layout and gradient storage are shared by both passes.
// Forward writes energies, backward reads the incoming block-pair weights.
template <bool Backward, Device D, typename Real, typename EnergyReal = Real>
auto exact_pose_typed(
    int64_t op_id,
    const Tensor& coords_in,
    const std::vector<Tensor>& args_in,
    bool output_block_pair,
    bool compute_derivs,
    const Tensor& dTdV_in = {}) {
  using I = int32_t;
  using CoordQuad = tmol::portable::Mat<Real, 4, 3>;
  constexpr bool cuda_f32 = D == Device::CUDA && std::is_same_v<Real, float>;
  using GradReal = std::conditional_t<cuda_f32, double, Real>;

  Tensor coords = ensure_contig(coords_in);
  auto a = contig_vec(args_in);
  auto rot_coords = tv<Vec<Real, 3>, 1, D>(coords);
  auto rot_coord_offset = tv<I, 1, D>(a[0]);
  auto first_rot_for_block = tv<I, 2, D>(a[2]);
  auto first_rot_block_type = tv<I, 2, D>(a[3]);
  int64_t const n_atoms = rot_coords.size(0), n_rots = rot_coord_offset.size(0);
  int64_t const n_poses = first_rot_for_block.size(0);
  int64_t const n_V = output_block_pair ? first_rot_for_block.size(1) : 1;
  bool const accum_derivs = Backward || (compute_derivs && !output_block_pair);
  ContextManager mgr;

  auto run = [&](int channels,
                 auto energy_type,
                 auto grad_type,
                 const auto& views,
                 auto kernel) {
    using G = Vec<decltype(grad_type), 3>;
    auto apply = [&](auto energy, auto grad) {
      std::apply(
          [&](const auto&... params) {
            kernel(
                energy,
                grad,
                mgr,
                rot_coords,
                rot_coord_offset,
                first_rot_for_block,
                first_rot_block_type,
                params...);
          },
          views);
    };
    if constexpr (Backward) {
      Tensor weights = ensure_contig(dTdV_in);
      auto dV = TPack<G, 2, D>::zeros({channels, n_atoms});
      apply(tv<Real, 4, D>(weights), dV.view);
      return cast_to_real<Real>(dV.tensor);
    } else {
      auto V = TPack<decltype(energy_type), 4, D>::zeros(
          {channels, n_poses, n_V, n_V});
      // These two kernels take a full-size derivative view even in score-only
      // mode.
      bool full = op_id == OP_DISULFIDE || op_id == OP_METAL;
      auto dV = make_buf<G, 2, D>(
          {channels, full || accum_derivs ? n_atoms : 0},
          full ? compute_derivs : accum_derivs);
      apply(V.view, dV.view);
      return std::vector<Tensor>{
          cast_to_real<Real>(V.tensor), cast_to_real<Real>(dV.tensor)};
    }
  };

  switch (op_id) {
    case OP_BB_TORSION: {
      using namespace score::backbone_torsion::potentials;
      auto views = std::tuple_cat(
          bb_views<D, Real>(a, 12), std::make_tuple(tv<I, 2, D>(a[24])));
      return run(
          2,
          EnergyReal{},
          GradReal{},
          views,
          [&](auto energy, auto grad, auto&... p) {
            if constexpr (Backward) {
              backbone_torsion_pose_backward<KernelOps, D, Real, I>(
                  p..., energy, grad);
            } else {
              backbone_torsion_pose_forward<KernelOps, D, Real, I>(
                  p..., output_block_pair, compute_derivs, energy, grad);
            }
          });
    }
    case OP_CARTBONDED: {
      using namespace score::cartbonded::potentials;
      auto views = std::tuple_cat(
          cart_common_views<D, Real>(a, 11),
          std::make_tuple(
              tv<Vec<I, 3>, 1, D>(a[25]),
              tv<Vec<I, 3>, 1, D>(a[26]),
              tv<I, 1, D>(a[27]),
              tv<I, 2, D>(a[28])));
      return run(
          5,
          GradReal{},
          GradReal{},
          views,
          [&](auto energy, auto grad, auto&... p) {
            if constexpr (Backward) {
              cartbonded_pose_backward<KernelOps, D, Real, I>(
                  p..., energy, grad);
            } else {
              cartbonded_pose_forward<KernelOps, D, Real, I>(
                  p..., output_block_pair, compute_derivs, energy, grad);
            }
          });
    }
    case OP_GENBONDED: {
      using namespace score::genbonded::potentials;
      auto views = std::tuple_cat(
          genbonded_views<D, Real>(a, 11), std::make_tuple(tv<I, 2, D>(a[26])));
      return run(
          1,
          EnergyReal{},
          EnergyReal{},
          views,
          [&](auto energy, auto grad, auto&... p) {
            if constexpr (Backward) {
              genbonded_pose_backward<KernelOps, D, Real, I>(
                  p..., energy, grad);
            } else {
              genbonded_pose_forward<KernelOps, D, Real, I>(
                  p..., output_block_pair, compute_derivs, energy, grad);
            }
          });
    }
    case OP_DUNBRACK: {
      using namespace score::dunbrack::potentials;
      int64_t const max_n_dih = a[32].size(1), n_dr = accum_derivs ? n_rots : 0;
      constexpr bool zero = D == Device::CPU;
      auto dih_inds = make_buf<Vec<I, 4>, 2, D>({n_rots, max_n_dih}, zero);
      auto dih_vals = make_buf<Real, 2, D>({n_rots, max_n_dih}, zero);
      auto dih_deriv =
          make_buf<CoordQuad, 2, D>({n_dr, max_n_dih}, zero && accum_derivs);
      auto dterm = make_buf<CoordQuad, 2, D>({n_dr, 3}, zero && accum_derivs);
      auto views = std::tuple_cat(
          dunbrack_views<D, Real>(a), std::make_tuple(tv<I, 2, D>(a[43])));
      return run(
          3,
          EnergyReal{},
          GradReal{},
          views,
          [&](auto energy, auto grad, auto&... p) {
            if constexpr (Backward) {
              dunbrack_pose_backward<KernelOps, D, Real, I>(
                  p...,
                  energy,
                  grad,
                  dih_inds.view,
                  dih_vals.view,
                  dih_deriv.view,
                  dterm.view);
            } else {
              auto rot_assign = make_buf<I, 1, D>({n_rots}, zero);
              auto semi_assign = make_buf<I, 1, D>({n_rots}, zero);
              dunbrack_pose_forward<KernelOps, D, Real, I>(
                  p...,
                  output_block_pair,
                  compute_derivs,
                  energy,
                  grad,
                  dih_inds.view,
                  dih_vals.view,
                  dih_deriv.view,
                  dterm.view,
                  rot_assign.view,
                  semi_assign.view);
            }
          });
    }
    case OP_DISULFIDE: {
      using namespace score::disulfide::potentials;
      auto views = std::make_tuple(
          tv<Vec<I, 2>, 3, D>(a[12]),
          tv<bool, 2, D>(a[13]),
          tv<I, 3, D>(a[14]),
          tv<DisulfideGlobalParams<Real>, 1, D>(a[15]));
      return run(
          1, Real{}, Real{}, views, [&](auto energy, auto grad, auto&... p) {
            if constexpr (Backward) {
              disulfide_pose_backward<KernelOps, D, Real, I>(
                  p..., energy, grad);
            } else {
              disulfide_pose_forward<KernelOps, D, Real, I>(
                  p..., output_block_pair, energy, grad);
            }
          });
    }
    case OP_METAL: {
      using namespace score::metal::potentials;
      auto views = std::tuple_cat(
          metal_views<D, Real>(a), std::make_tuple(tv<I, 2, D>(a[22])));
      return run(
          1, Real{}, Real{}, views, [&](auto energy, auto grad, auto&... p) {
            if constexpr (Backward) {
              metal_coordination_pose_backward<KernelOps, D, Real, I>(
                  p..., energy, grad);
            } else {
              metal_coordination_pose_forward<KernelOps, D, Real, I>(
                  p..., output_block_pair, compute_derivs, energy, grad);
            }
          });
    }
    default:
      TORCH_CHECK(false, "unknown exact pose score op_id");
  }
}

// Expand sparse counts to offsets and, when needed, the owner of each row.
template <Device D, size_t N>
int scan_counts(
    ContextManager& mgr,
    const TPack<int64_t, N, D>& counts,
    TPack<int64_t, N, D>& offsets,
    int cells,
    const char* label) {
  if (!cells) return 0;
  auto total = KernelOps<D>::template scan_and_return_total<
      portable::scan_type::exclusive>(
      mgr,
      counts.view.data(),
      offsets.view.data(),
      cells,
      portable::plus_t<int64_t>());
  return score::common::checked_dispatch_size(total, label);
}

template <typename Int, Device D, size_t N>
TPack<Int, 1, D> dispatch_owners(
    ContextManager& mgr,
    const TPack<int64_t, N, D>& offsets,
    int cells,
    int total) {
  auto owners = TPack<Int, 1, D>::empty({total});
  if (total > 0)
    KernelOps<D>::load_balance_into(
        mgr, total, offsets.view.data(), cells, owners.view.data());
  return owners;
}

template <Device D, typename Real>
std::vector<Tensor> exact_rotamer_forward_typed(
    int64_t op_id,
    const Tensor& coords_in,
    const std::vector<Tensor>& args_in,
    bool output_block_pair,
    bool compute_derivs,
    bool topology_only) {
  using I = int32_t;
  using R3 = Vec<Real, 3>;
  using CoordQuad = tmol::portable::Mat<Real, 4, 3>;
  constexpr bool cuda_f32 = (D == Device::CUDA && std::is_same_v<Real, float>);
  using GradReal = std::conditional_t<cuda_f32, double, Real>;

  Tensor coords_c = ensure_contig(coords_in);
  auto a = contig_vec(args_in);
  auto rot_coords = tv<R3, 1, D>(coords_c);
  auto rot_coord_offset = tv<I, 1, D>(a[0]);
  auto first_rot_for_block = tv<I, 2, D>(a[2]);
  auto first_rot_block_type = tv<I, 2, D>(a[3]);
  auto block_ind_for_rot = tv<I, 1, D>(a[4]);
  auto pose_ind_for_rot = tv<I, 1, D>(a[5]);
  auto block_type_ind_for_rot = tv<I, 1, D>(a[6]);
  auto n_rots_for_block = tv<I, 2, D>(a[9]);
  int64_t const n_atoms = rot_coords.size(0), n_rots = rot_coord_offset.size(0);
  int64_t const n_poses = first_rot_for_block.size(0),
                max_n_blocks = first_rot_for_block.size(1);
  ContextManager mgr;

  switch (op_id) {
    case OP_BB_TORSION: {
      using namespace score::backbone_torsion::potentials;
      auto lockstep = tv<I, 2, D>(a[11]), btype = tv<I, 2, D>(a[12]);
      auto conns = tv<Vec<I, 2>, 3, D>(a[13]);
      auto upper = tv<I, 1, D>(a[18]);
      auto counts = TPack<int64_t, 2, D>::zeros({n_poses, max_n_blocks});
      int const cells = score::common::checked_dispatch_product(
          n_poses, max_n_blocks, "backbone-torsion count dispatch");
      backbone_rotamer_count_native<KernelOps, D, Real, I>(
          mgr, n_rots_for_block, btype, conns, upper, counts.view, lockstep);
      auto offsets = TPack<int64_t, 2, D>::zeros({n_poses, max_n_blocks});
      int const total = scan_counts(
          mgr, counts, offsets, cells, "backbone-torsion output dispatch");
      auto blk_for_disp = dispatch_owners<I>(mgr, offsets, cells, total);
      auto disp = TPack<I, 2, D>::zeros({3, total});
      backbone_rotamer_fill_native<KernelOps, D, Real, I>(
          mgr,
          first_rot_for_block,
          n_rots_for_block,
          btype,
          conns,
          upper,
          offsets.view,
          blk_for_disp.view,
          disp.view,
          lockstep);
      int64_t const n_V =
          topology_only ? 0 : (output_block_pair ? total : n_poses);
      auto V = make_buf<Real, 2, D>({2, n_V}, !topology_only);
      bool const acc = !topology_only && compute_derivs && !output_block_pair;
      auto dV = make_buf<Vec<GradReal, 3>, 2, D>({2, acc ? n_atoms : 0}, acc);
      if (!topology_only) {
        std::apply(
            [&](auto&&... p) {
              backbone_rotamer_score_native<false, KernelOps, D, Real, I>(
                  mgr,
                  rot_coords,
                  rot_coord_offset,
                  first_rot_for_block,
                  first_rot_block_type,
                  block_ind_for_rot,
                  block_type_ind_for_rot,
                  p...,
                  disp.view,
                  V.view,
                  dV.view,
                  {},
                  output_block_pair,
                  acc,
                  lockstep);
            },
            bb_rot_views<D, Real>(a, 13));
      }
      return {V.tensor, cast_to_real<Real>(dV.tensor), disp.tensor};
    }
    case OP_CARTBONDED:
    case OP_GENBONDED: {
      auto lockstep = tv<I, 2, D>(a[11]);
      auto conns = tv<Vec<I, 2>, 3, D>(a[12]);
      size_t const base_n = (op_id == OP_CARTBONDED) ? 29 : 27;
      TPack<I, 1, D> rotconn;
      TPack<I, 2, D> disp;
      int total;
      if (a.size() == base_n + 2) {
        rotconn = a[base_n];
        disp = a[base_n + 1];
        total = score::common::checked_dispatch_size(
            disp.view.size(1), "bonded rotamer output dispatch");
      } else {
        int const max_intxns = score::common::checked_dispatch_product(
            n_rots, int(conns.size(2)) + 1, "bonded rotamer count dispatch");
        auto counts = TPack<int64_t, 1, D>::zeros({max_intxns});
        auto offsets = TPack<int64_t, 1, D>::zeros({max_intxns});
        score::common::connected_rotamer_count_native<KernelOps, D, Real, I>(
            mgr,
            block_ind_for_rot,
            pose_ind_for_rot,
            block_type_ind_for_rot,
            n_rots_for_block,
            lockstep,
            conns,
            counts.view);
        total = scan_counts(
            mgr, counts, offsets, max_intxns, "bonded rotamer output dispatch");
        rotconn = dispatch_owners<I>(mgr, offsets, max_intxns, total);
        disp = TPack<I, 2, D>::zeros({3, total});
        score::common::connected_rotamer_fill_native<KernelOps, D, Real, I>(
            mgr,
            first_rot_for_block,
            block_ind_for_rot,
            pose_ind_for_rot,
            lockstep,
            conns,
            offsets.view,
            rotconn.view,
            disp.view);
      }
      int64_t const ch = (op_id == OP_CARTBONDED) ? 5 : 1;
      int64_t const n_V =
          topology_only ? 0 : (output_block_pair ? total : n_poses);
      auto V = make_buf<Real, 2, D>({ch, n_V}, !topology_only);
      bool const acc = !topology_only && compute_derivs && !output_block_pair;
      auto dV = make_buf<R3, 2, D>({ch, acc ? n_atoms : 0}, acc);
      if (!topology_only) {
        if (op_id == OP_CARTBONDED) {
          std::apply(
              [&](auto&&... p) {
                score::cartbonded::potentials::cartbonded_rotamer_score_native<
                    false,
                    KernelOps,
                    D,
                    Real,
                    I>(
                    mgr,
                    rot_coords,
                    rot_coord_offset,
                    block_ind_for_rot,
                    pose_ind_for_rot,
                    block_type_ind_for_rot,
                    p...,
                    tv<I, 1, D>(a[28]),
                    rotconn.view,
                    disp.view,
                    V.view,
                    dV.view,
                    {},
                    output_block_pair,
                    acc);
              },
              cart_common_views<D, Real>(a, 12));
        } else {
          std::apply(
              [&](auto&&... p) {
                score::genbonded::potentials::genbonded_rotamer_score_native<
                    false,
                    KernelOps,
                    D,
                    Real,
                    I>(
                    mgr,
                    rot_coords,
                    rot_coord_offset,
                    block_ind_for_rot,
                    pose_ind_for_rot,
                    block_type_ind_for_rot,
                    p...,
                    rotconn.view,
                    disp.view,
                    V.view,
                    dV.view,
                    {},
                    output_block_pair,
                    acc);
              },
              genbonded_views<D, Real>(a, 12));
        }
      }
      return {V.tensor, dV.tensor, disp.tensor, rotconn.tensor};
    }
    case OP_DUNBRACK: {
      int64_t const max_n_dih = a[32].size(1),
                    n_V = output_block_pair ? n_rots : n_poses;
      auto V = TPack<Real, 2, D>::zeros({3, n_V});
      auto disp = TPack<I, 2, D>::zeros({3, n_V});
      bool const acc = compute_derivs && !output_block_pair;
      auto dV = make_buf<Vec<GradReal, 3>, 2, D>({3, acc ? n_atoms : 0}, acc);
      int64_t const n_dr = acc ? n_rots : 0;
      auto dih_inds = TPack<Vec<I, 4>, 2, D>::empty({n_rots, max_n_dih});
      auto dih_vals = TPack<Real, 2, D>::empty({n_rots, max_n_dih});
      auto dih_deriv = TPack<CoordQuad, 2, D>::empty({n_dr, max_n_dih});
      auto dterm = TPack<CoordQuad, 2, D>::empty({n_dr, 3});
      std::apply(
          [&](auto&&... p) {
            score::dunbrack::potentials::
                dunbrack_pose_forward<KernelOps, D, Real, I, int64_t, 2>(
                    mgr,
                    rot_coords,
                    rot_coord_offset,
                    first_rot_for_block,
                    first_rot_block_type,
                    p...,
                    {},
                    output_block_pair,
                    compute_derivs,
                    V.view,
                    dV.view,
                    dih_inds.view,
                    dih_vals.view,
                    dih_deriv.view,
                    dterm.view,
                    {},
                    {},
                    pose_ind_for_rot,
                    block_ind_for_rot,
                    block_type_ind_for_rot,
                    disp.view);
          },
          dunbrack_views<D, Real>(a));
      return {V.tensor, cast_to_real<Real>(dV.tensor), disp.tensor};
    }
    case OP_DISULFIDE: {
      using namespace score::disulfide::potentials;
      auto conns = tv<Vec<I, 2>, 3, D>(a[12]);
      auto dconns = tv<bool, 2, D>(a[13]);
      auto counts = TPack<int64_t, 1, D>::zeros({n_rots});
      disulfide_rotamer_count_native<KernelOps, D, Real, I>(
          mgr,
          block_ind_for_rot,
          pose_ind_for_rot,
          block_type_ind_for_rot,
          n_rots_for_block,
          conns,
          dconns,
          counts.view);
      int const max_e = score::common::checked_dispatch_size(
          KernelOps<D>::reduce(
              mgr,
              counts.view.data(),
              int(n_rots),
              portable::maximum_t<int64_t>()),
          "disulfide per-rot");
      int const cand = score::common::checked_dispatch_product(
          n_rots, max_e, "disulfide cand");
      auto offsets = TPack<int64_t, 1, D>::zeros({n_rots});
      int const total =
          scan_counts(mgr, counts, offsets, int(n_rots), "disulfide out");
      auto disp = TPack<I, 2, D>::zeros({3, total});
      auto cdisp = TPack<I, 2, D>::zeros({2, total});
      auto V =
          TPack<Real, 2, D>::zeros({1, output_block_pair ? total : n_poses});
      auto dV = TPack<R3, 2, D>::zeros({1, n_atoms});
      disulfide_rotamer_fill_native<KernelOps, D, Real, I>(
          mgr,
          first_rot_for_block,
          block_ind_for_rot,
          pose_ind_for_rot,
          block_type_ind_for_rot,
          n_rots_for_block,
          conns,
          dconns,
          counts.view,
          offsets.view,
          disp.view,
          cdisp.view,
          max_e,
          cand);
      disulfide_rotamer_score_native<false, KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          block_ind_for_rot,
          block_type_ind_for_rot,
          dconns,
          tv<I, 3, D>(a[14]),
          tv<DisulfideGlobalParams<Real>, 1, D>(a[15]),
          disp.view,
          cdisp.view,
          V.view,
          dV.view,
          {});
      return {V.tensor, dV.tensor, disp.tensor, cdisp.tensor};
    }
    case OP_METAL: {
      using namespace score::metal::potentials;
      auto mv = metal_views<D, Real>(a);
      auto counts = TPack<int64_t, 1, D>::zeros({n_rots});
      metal_rotamer_count_native<KernelOps, D, Real, I>(
          mgr,
          first_rot_block_type,
          block_ind_for_rot,
          pose_ind_for_rot,
          block_type_ind_for_rot,
          n_rots_for_block,
          std::get<0>(mv),
          std::get<1>(mv),
          std::get<2>(mv),
          std::get<3>(mv),
          std::get<4>(mv),
          std::get<5>(mv),
          std::get<6>(mv),
          std::get<8>(mv),
          std::get<9>(mv),
          counts.view);
      int const max_e = score::common::checked_dispatch_size(
          KernelOps<D>::reduce(
              mgr,
              counts.view.data(),
              int(n_rots),
              portable::maximum_t<int64_t>()),
          "metal per-rot");
      int const cand =
          score::common::checked_dispatch_product(n_rots, max_e, "metal cand");
      auto offsets = TPack<int64_t, 1, D>::zeros({n_rots});
      int const total =
          scan_counts(mgr, counts, offsets, int(n_rots), "metal out");
      auto disp = TPack<I, 2, D>::zeros({3, total});
      auto tdisp = TPack<I, 2, D>::zeros({3, total});
      auto V =
          TPack<Real, 2, D>::zeros({1, output_block_pair ? total : n_poses});
      auto dV = make_buf<R3, 2, D>({1, n_atoms}, compute_derivs);
      metal_rotamer_fill_native<KernelOps, D, Real, I>(
          mgr,
          first_rot_for_block,
          first_rot_block_type,
          block_ind_for_rot,
          pose_ind_for_rot,
          block_type_ind_for_rot,
          n_rots_for_block,
          std::get<0>(mv),
          std::get<1>(mv),
          std::get<2>(mv),
          std::get<3>(mv),
          std::get<4>(mv),
          std::get<5>(mv),
          std::get<6>(mv),
          std::get<8>(mv),
          std::get<9>(mv),
          counts.view,
          offsets.view,
          disp.view,
          tdisp.view,
          max_e,
          cand);
      std::apply(
          [&](auto&&... p) {
            metal_rotamer_score_native<false, KernelOps, D, Real, I>(
                mgr,
                rot_coords,
                rot_coord_offset,
                first_rot_block_type,
                block_ind_for_rot,
                pose_ind_for_rot,
                block_type_ind_for_rot,
                p...,
                disp.view,
                tdisp.view,
                compute_derivs,
                output_block_pair,
                V.view,
                dV.view,
                {});
          },
          mv);
      return {V.tensor, dV.tensor, disp.tensor, tdisp.tensor};
    }
    default:
      TORCH_CHECK(false, "unknown exact rotamer forward op_id");
  }
}

template <Device D, typename Real>
Tensor exact_rotamer_backward_typed(
    int64_t op_id,
    const Tensor& coords_in,
    const std::vector<Tensor>& args_in,
    const std::vector<Tensor>& aux_in,
    const Tensor& dTdV_in) {
  using I = int32_t;
  using R3 = Vec<Real, 3>;
  using CoordQuad = tmol::portable::Mat<Real, 4, 3>;
  constexpr bool cuda_f32 = (D == Device::CUDA && std::is_same_v<Real, float>);
  using GradReal = std::conditional_t<cuda_f32, double, Real>;

  Tensor coords_c = ensure_contig(coords_in), dTdV_c = ensure_contig(dTdV_in);
  auto a = contig_vec(args_in), x = contig_vec(aux_in);
  auto rot_coords = tv<R3, 1, D>(coords_c);
  auto rot_coord_offset = tv<I, 1, D>(a[0]);
  auto first_rot_for_block = tv<I, 2, D>(a[2]);
  auto first_rot_block_type = tv<I, 2, D>(a[3]);
  auto block_ind_for_rot = tv<I, 1, D>(a[4]);
  auto pose_ind_for_rot = tv<I, 1, D>(a[5]);
  auto block_type_ind_for_rot = tv<I, 1, D>(a[6]);
  auto dTdV = tv<Real, 2, D>(dTdV_c);
  int64_t const n_atoms = rot_coords.size(0), n_rots = rot_coord_offset.size(0);
  ContextManager mgr;

  switch (op_id) {
    case OP_BB_TORSION: {
      auto dV = TPack<Vec<GradReal, 3>, 2, D>::zeros({2, n_atoms});
      std::apply(
          [&](auto&&... p) {
            score::backbone_torsion::potentials::
                backbone_rotamer_score_native<true, KernelOps, D, Real, I>(
                    mgr,
                    rot_coords,
                    rot_coord_offset,
                    first_rot_for_block,
                    first_rot_block_type,
                    block_ind_for_rot,
                    block_type_ind_for_rot,
                    p...,
                    tv<I, 2, D>(x[0]),
                    {},
                    dV.view,
                    dTdV,
                    true,
                    true,
                    tv<I, 2, D>(a[11]));
          },
          bb_rot_views<D, Real>(a, 13));
      return cast_to_real<Real>(dV.tensor);
    }
    case OP_CARTBONDED: {
      auto dV = TPack<R3, 2, D>::zeros({5, n_atoms});
      std::apply(
          [&](auto&&... p) {
            score::cartbonded::potentials::
                cartbonded_rotamer_score_native<true, KernelOps, D, Real, I>(
                    mgr,
                    rot_coords,
                    rot_coord_offset,
                    block_ind_for_rot,
                    pose_ind_for_rot,
                    block_type_ind_for_rot,
                    p...,
                    tv<I, 1, D>(a[28]),
                    tv<I, 1, D>(x[1]),
                    tv<I, 2, D>(x[0]),
                    {},
                    dV.view,
                    dTdV,
                    true,
                    true);
          },
          cart_common_views<D, Real>(a, 12));
      return dV.tensor;
    }
    case OP_GENBONDED: {
      auto dV = TPack<R3, 2, D>::zeros({1, n_atoms});
      std::apply(
          [&](auto&&... p) {
            score::genbonded::potentials::
                genbonded_rotamer_score_native<true, KernelOps, D, Real, I>(
                    mgr,
                    rot_coords,
                    rot_coord_offset,
                    block_ind_for_rot,
                    pose_ind_for_rot,
                    block_type_ind_for_rot,
                    p...,
                    tv<I, 1, D>(x[1]),
                    tv<I, 2, D>(x[0]),
                    {},
                    dV.view,
                    dTdV,
                    true,
                    true);
          },
          genbonded_views<D, Real>(a, 12));
      return dV.tensor;
    }
    case OP_DUNBRACK: {
      int64_t const max_n_dih = a[32].size(1);
      auto dV = TPack<Vec<GradReal, 3>, 2, D>::zeros({3, n_atoms});
      auto dih_inds = TPack<Vec<I, 4>, 2, D>::zeros({n_rots, max_n_dih});
      auto dih_vals = TPack<Real, 2, D>::zeros({n_rots, max_n_dih});
      auto dih_deriv = TPack<CoordQuad, 2, D>::zeros({n_rots, max_n_dih});
      auto dterm = TPack<CoordQuad, 2, D>::zeros({n_rots, 3});
      std::apply(
          [&](auto&&... p) {
            score::dunbrack::potentials::
                dunbrack_pose_backward<KernelOps, D, Real, I, int64_t, 2>(
                    mgr,
                    rot_coords,
                    rot_coord_offset,
                    first_rot_for_block,
                    first_rot_block_type,
                    p...,
                    {},
                    dTdV,
                    dV.view,
                    dih_inds.view,
                    dih_vals.view,
                    dih_deriv.view,
                    dterm.view,
                    pose_ind_for_rot,
                    block_ind_for_rot,
                    block_type_ind_for_rot);
          },
          dunbrack_views<D, Real>(a));
      return cast_to_real<Real>(dV.tensor);
    }
    case OP_DISULFIDE: {
      using namespace score::disulfide::potentials;
      auto dV = TPack<R3, 2, D>::zeros({1, n_atoms});
      disulfide_rotamer_score_native<true, KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          block_ind_for_rot,
          block_type_ind_for_rot,
          tv<bool, 2, D>(a[13]),
          tv<I, 3, D>(a[14]),
          tv<DisulfideGlobalParams<Real>, 1, D>(a[15]),
          tv<I, 2, D>(x[0]),
          tv<I, 2, D>(x[1]),
          {},
          dV.view,
          dTdV);
      return dV.tensor;
    }
    case OP_METAL: {
      auto dV = TPack<R3, 2, D>::zeros({1, n_atoms});
      std::apply(
          [&](auto&&... p) {
            score::metal::potentials::
                metal_rotamer_score_native<true, KernelOps, D, Real, I>(
                    mgr,
                    rot_coords,
                    rot_coord_offset,
                    first_rot_block_type,
                    block_ind_for_rot,
                    pose_ind_for_rot,
                    block_type_ind_for_rot,
                    p...,
                    {},
                    tv<I, 2, D>(x[1]),
                    true,
                    true,
                    {},
                    dV.view,
                    dTdV);
          },
          metal_views<D, Real>(a));
      return dV.tensor;
    }
    default:
      TORCH_CHECK(false, "unknown exact rotamer backward op_id");
  }
}

// ---------------------------------------------------------------------------
// NA torsion, Constraint, Armijo, IO, Conformer, Dunbrack sampling, Kinematics
// ---------------------------------------------------------------------------
template <Device D, typename Real>
std::vector<Tensor> na_torsion_score_typed(
    const Tensor& coords_in,
    const std::vector<Tensor>& args_in,
    double pucker_temperature,
    double bin_blend_sdev,
    bool compute_derivs,
    const Tensor& entry_weights_in) {
  using namespace score::na_torsion::potentials;
  Tensor coords = ensure_contig(coords_in);
  auto a = contig_vec(args_in);
  int n_bases = int(a[10].size(0));
  TORCH_CHECK(
      n_bases > 0 && n_bases % 2 == 0, "chi tables need equal DNA/RNA counts");
  TORCH_CHECK(a[0].dim() == 2, "NA base indices must be rank two");
  int n_poses = int(a[0].size(0)), max_n_blocks = int(a[0].size(1));
  auto opts = coords.options();
  auto output = tmol::native::zeros({2, n_poses}, opts);
  bool const weighted =
      entry_weights_in.defined() && entry_weights_in.numel() > 0;
  TORCH_CHECK(!weighted || compute_derivs, "NA cotangents require derivatives");
  if (weighted) {
    TORCH_CHECK(
        entry_weights_in.dim() == 2 && entry_weights_in.size(0) == 2
            && entry_weights_in.size(1) == a[0].numel(),
        "NA cotangents must have shape [2, n_entries]");
  }
  auto derivatives =
      weighted
          ? tmol::native::zeros({coords.size(0), 3}, opts)
          : (compute_derivs ? tmol::native::zeros({2, coords.size(0), 3}, opts)
                            : tmol::native::empty({0}, opts));
  NATorsionContext<Real> ctx{
      coords.const_data_ptr<Real>(),
      a[0].const_data_ptr<int64_t>(),
      a[1].const_data_ptr<bool>(),
      a[2].const_data_ptr<int64_t>(),
      a[3].const_data_ptr<bool>(),
      a[4].const_data_ptr<int64_t>(),
      a[5].const_data_ptr<bool>(),
      a[6].const_data_ptr<int64_t>(),
      a[7].const_data_ptr<Real>(),
      a[8].const_data_ptr<Real>(),
      a[9].const_data_ptr<Real>(),
      a[10].const_data_ptr<Real>(),
      a[11].const_data_ptr<Real>(),
      a[12].const_data_ptr<Real>(),
      a[13].const_data_ptr<Real>(),
      a[14].const_data_ptr<Real>(),
      a[15].const_data_ptr<Real>(),
      a[16].const_data_ptr<Real>(),
      a[17].const_data_ptr<Real>(),
      a[18].const_data_ptr<bool>(),
      a[19].const_data_ptr<Real>(),
      a[20].const_data_ptr<Real>(),
      a[21].const_data_ptr<Real>(),
      Real(pucker_temperature),
      Real(bin_blend_sdev),
      n_poses,
      max_n_blocks,
      int(coords.size(0)),
      n_bases,
      compute_derivs ? derivatives.data_ptr<Real>() : nullptr,
      output.data_ptr<Real>(),
      weighted ? entry_weights_in.const_data_ptr<Real>() : nullptr,
      weighted ? entry_weights_in.stride(0) : 0,
      weighted ? entry_weights_in.stride(1) : 0};
  ContextManager mgr;
  if (weighted)
    launch_na_torsion_native<true, true, KernelOps, D>(mgr, ctx);
  else if (compute_derivs)
    launch_na_torsion_native<true, false, KernelOps, D>(mgr, ctx);
  else
    launch_na_torsion_native<false, false, KernelOps, D>(mgr, ctx);
  return {output, derivatives};
}

template <Device D, typename Real>
Tensor na_torsion_backward_typed(
    const Tensor& derivs_in, const Tensor& grad_out) {
  Tensor derivs = ensure_contig(derivs_in);
  TORCH_CHECK(
      derivs.dim() == 3 && derivs.size(0) == 2 && grad_out.dim() == 2
      && grad_out.size(0) == 2);
  int n_poses = int(grad_out.size(1)), n_atoms = int(derivs.size(1));
  TORCH_CHECK(n_poses > 0, "na_torsion_backward requires n_poses > 0");
  TORCH_CHECK(n_atoms % n_poses == 0, "atoms must divide evenly among poses");
  auto grad_coords = tmol::native::empty({n_atoms, 3}, derivs.options());
  ContextManager mgr;
  score::na_torsion::potentials::
      launch_na_torsion_backward_native<KernelOps, D, Real>(
          mgr,
          derivs.const_data_ptr<Real>(),
          grad_out.const_data_ptr<Real>(),
          grad_out.stride(0),
          grad_out.stride(1),
          n_poses,
          n_atoms,
          grad_coords.data_ptr<Real>());
  return grad_coords;
}

template <Device D>
std::vector<Tensor> na_rotamer_topology_dev(
    const std::vector<Tensor>& args_in) {
  using namespace score::na_torsion::potentials;
  auto a = contig_vec(args_in);
  NARotamerTopology<int64_t, D> ctx;
  ctx.types = tv<int64_t, 1, D>(a[0]);
  ctx.poses = tv<int64_t, 1, D>(a[1]);
  ctx.blocks = tv<int64_t, 1, D>(a[2]);
  ctx.offsets = tv<int64_t, 1, D>(a[3]);
  ctx.first = tv<int64_t, 2, D>(a[4]);
  ctx.first_type = tv<int64_t, 2, D>(a[5]);
  ctx.connections = tv<Vec<int64_t, 2>, 3, D>(a[6]);
  ctx.downstream = tv<int64_t, 3, D>(a[7]);
  ctx.bt_base = tv<int64_t, 1, D>(a[8]);
  ctx.bt_uaids = tv<Vec<int64_t, 3>, 3, D>(a[9]);
  ctx.bt_ring = tv<int64_t, 2, D>(a[10]);
  ctx.bt_down = tv<int64_t, 1, D>(a[11]);
  int64_t const count = a[0].size(0), ntor = ctx.bt_uaids.size(1),
                nring = ctx.bt_ring.size(1);
  auto base = TPack<int64_t, 1, D>::empty({count});
  auto prev = TPack<int64_t, 1, D>::empty({count});
  auto is_na = TPack<bool, 1, D>::empty({count});
  auto tors = TPack<int64_t, 3, D>::empty({count, ntor, 4});
  auto aok = TPack<bool, 3, D>::empty({count, ntor, 4});
  auto tok = TPack<bool, 2, D>::empty({count, ntor});
  auto rings = TPack<int64_t, 2, D>::empty({count, nring});
  auto rok = TPack<bool, 2, D>::empty({count, nring});
  ctx.base = base.view;
  ctx.previous = prev.view;
  ctx.is_na = is_na.view;
  ctx.torsions = tors.view;
  ctx.atoms_ok = aok.view;
  ctx.torsions_ok = tok.view;
  ctx.rings = rings.view;
  ctx.ring_ok = rok.view;
  ContextManager mgr;
  na_torsion_rotamer_topology_native<KernelOps, D, int64_t>(mgr, ctx);
  return {
      base.tensor,
      is_na.tensor,
      tors.tensor,
      aok.tensor,
      tok.tensor,
      rings.tensor,
      rok.tensor,
      prev.tensor};
}

template <Device D, typename Real>
std::vector<Tensor> torsion_angle_typed(const Tensor& coords_in) {
  Tensor coords = ensure_contig(coords_in);
  int64_t const n = coords.size(0);
  auto ang = TPack<Real, 1, D>::empty({n});
  auto dang = TPack<Vec<Real, 3>, 2, D>::empty({n, 4});
  ContextManager mgr;
  score::constraint::potentials::
      launch_torsion_angle_native<false, KernelOps, D, Real>(
          mgr, tv<Vec<Real, 3>, 2, D>(coords), ang.view, dang.view, true);
  return {ang.tensor, dang.tensor};
}

template <Device D, typename Int>
std::vector<Tensor> expand_constraint_typed(
    const std::vector<Tensor>& args_in, bool expanded) {
  using namespace score::constraint::potentials;
  auto a = contig_vec(args_in);
  ConstraintCandidateTopology<Int, D> ctx{
      tv<Vec<Int, 3>, 2, D>(a[0]),
      tv<Int, 1, D>(a[1]),
      tv<Int, 1, D>(a[3]),
      tv<Vec<Int, 3>, 1, D>(a[2]),
      tv<Int, 2, D>(a[4]),
      tv<Int, 2, D>(a[5])};
  int const n =
      score::common::checked_dispatch_size(a[0].size(0), "constraint rows");
  ContextManager mgr;
  if (!expanded) {
    auto atoms = TPack<Vec<Int, 4>, 1, D>::empty({n});
    auto srcs = TPack<Int, 1, D>::empty({n});
    auto inds = TPack<Vec<Int, 3>, 1, D>::empty({n});
    constraint_candidate_fill_native<KernelOps, D, Int, Int>(
        mgr, ctx, false, {}, {}, srcs.view, atoms.view, inds.view);
    return {atoms.tensor, srcs.tensor, inds.tensor};
  }
  int const gens =
      score::common::checked_dispatch_product(n, 2, "constraint gens");
  auto counts = TPack<int64_t, 1, D>::empty({gens});
  auto offsets = TPack<int64_t, 1, D>::zeros({gens});
  if (gens)
    constraint_candidate_count_native<KernelOps, D>(mgr, ctx, counts.view);
  int const total =
      scan_counts(mgr, counts, offsets, gens, "expanded constraint rows");
  auto owners = dispatch_owners<Int>(mgr, offsets, gens, total);
  auto atoms = TPack<Vec<Int, 4>, 1, D>::empty({total});
  auto srcs = TPack<Int, 1, D>::empty({total});
  auto inds = TPack<Vec<int64_t, 3>, 1, D>::empty({total});
  constraint_candidate_fill_native<KernelOps, D, Int, int64_t>(
      mgr,
      ctx,
      true,
      offsets.view,
      owners.view,
      srcs.view,
      atoms.view,
      inds.view);
  return {atoms.tensor, srcs.tensor, inds.tensor};
}

template <Device D>
std::vector<Tensor> armijo_typed(
    int64_t op, const std::vector<Tensor>& args_in, double f0, double f1) {
  auto a = contig_vec(args_in);
  int64_t const n = a[1].size(0);
  auto opts = a[1].options();
  auto bopts = opts.dtype(tmol::native::ScalarType::Bool);
  auto iopts =
      opts.dtype(op >= 2 ? a[0].scalar_type() : tmol::native::ScalarType::Long);
  std::vector<Tensor> outs;
  if (op == 0)
    outs = {tmol::native::empty({n}, opts)};
  else if (op == 1)
    outs = {
        tmol::native::empty({n}, opts),
        tmol::native::empty({n}, opts),
        tmol::native::empty({n}, iopts),
        tmol::native::empty({n}, bopts)};
  else if (op == 2)
    outs = {tmol::native::empty({n}, opts)};
  else if (op == 3)
    outs = {
        tmol::native::empty({n}, opts),
        tmol::native::empty({n}, opts),
        tmol::native::empty({n}, iopts),
        tmol::native::empty({n}, bopts),
        tmol::native::empty({n}, bopts)};
  else if (op == 4)
    outs = {tmol::native::empty({n}, opts), tmol::native::empty({n}, bopts)};
  else
    TORCH_CHECK(false, "invalid armijo op");

  std::array<TensorRef, 12> in_r{}, out_r{};
  for (size_t i = 0; i < a.size(); ++i) in_r[i] = to_ref(a[i]);
  for (size_t i = 0; i < outs.size(); ++i) out_r[i] = to_ref(outs[i]);
  kernels::StageCtx sc{
      TensorSpan{in_r.data(), a.size()},
      TensorSpan{out_r.data(), outs.size()},
      op,
      0,
      0,
      nullptr,
      nullptr};
  kernels::ArmijoStage::run<KernelOps, D>(sc, f0, f1);
  return outs;
}

template <Device D>
Tensor leaf_atoms_typed(bool backward, const std::vector<Tensor>& args_in) {
  auto a = contig_vec(args_in);
  // Forward: [orig_coords, a1..a12]; Backward: [orig_coords, a1..a12, dE_dnew]
  Tensor ref_t = a[0];
  // Zero output on forward too so padded pose atoms stay finite zeros.
  Tensor out = tmol::native::zeros(ref_t.sizes(), ref_t.options());
  std::array<TensorRef, 16> in_r{};
  for (size_t i = 0; i < a.size(); ++i) in_r[i] = to_ref(a[i]);
  TensorRef out_r = to_ref(out);
  kernels::StageCtx sc{
      TensorSpan{in_r.data(), a.size()},
      TensorSpan{&out_r, 1},
      backward ? 1 : 0,
      0,
      0,
      nullptr,
      nullptr};
  kernels::LeafAtomStage::run<KernelOps, D>(sc);
  return out;
}

template <Device D, typename Real>
Tensor resolve_his_taut_typed(const std::vector<Tensor>& args_in) {
  using namespace io::details::compiled;
  using I = int32_t;
  TORCH_CHECK(args_in.size() == 8, "resolve_his_taut requires 8 tensors");
  Tensor a0 = ensure_contig(args_in[0]), a1 = ensure_contig(args_in[1]),
         a3 = ensure_contig(args_in[3]), a4 = ensure_contig(args_in[4]),
         a5 = ensure_contig(args_in[5]), a6 = ensure_contig(args_in[6]);
  // a[2] (res_type_variants) and a[7] (his_remapping_dst_index) are mutated
  // in-place.
  TORCH_CHECK(
      args_in[2].is_contiguous() && args_in[7].is_contiguous(),
      "resolve_his_taut mutable outputs must be contiguous");
  int64_t const n_poses = a0.size(0), max_n_blocks = a0.size(1);
  auto his_taut = TPack<int64_t, 2, D>::zeros({n_poses, max_n_blocks});
  HisTautContext<Real, I, D> c{
      tv<Vec<Real, 3>, 3, D>(a0),
      tv<I, 2, D>(a1),
      tv<I, 2, D>(args_in[2]),
      tv<int64_t, 1, D>(a3),
      tv<int64_t, 1, D>(a4),
      tv<bool, 3, D>(a5),
      tv<HisAtomIndsInCanonicalOrdering<I>, 1, D>(a6),
      tv<int64_t, 3, D>(args_in[7]),
      his_taut.view};
  ContextManager mgr;
  launch_resolve_his_taut<KernelOps, D, Real, I>(mgr, c);
  return his_taut.tensor;
}

template <Device D, typename Real, typename Int>
std::vector<Tensor> hydrogen_completion_typed(
    const std::vector<Tensor>& a, int64_t mode) {
  using namespace io::details::compiled;
  int64_t const n0 = a[0].size(0), n1 = a[0].size(1);
  int64_t const d0 = a[10].size(0), d1 = a[10].size(1);
  auto out = TPack<Vec<Real, 3>, 2, D>::empty({n0, n1});
  auto gd = TPack<Real, 2, D>::empty({mode ? d0 : 0, mode ? d1 : 0});
  auto gw = TPack<Vec<Real, 3>, 2, D>::empty(
      {mode == 2 ? n0 : 0, mode == 2 ? n1 : 0});
  HydrogenCompletionContext<Real, Int, D> c{
      tv<Vec<Real, 3>, 2, D>(a[0]),
      tv<Int, 2, D>(a[1]),
      tv<Int, 2, D>(a[2]),
      tv<Vec<Int, 2>, 3, D>(a[3]),
      tv<Int, 2, D>(a[4]),
      tv<bool, 3, D>(a[5]),
      tv<bool, 2, D>(a[6]),
      tv<int64_t, 2, D>(a[7]),
      tv<int64_t, 3, D>(a[8]),
      tv<int64_t, 2, D>(a[9]),
      tv<Real, 2, D>(a[10]),
      tv<int64_t, 3, D>(a[11]),
      tv<int64_t, 2, D>(a[12])};
  ContextManager mgr;
  auto w = tv<Vec<Real, 3>, 2, D>(a[13]);
  auto v = tv<Vec<Real, 3>, 2, D>(a[14]);
  auto d = tv<Real, 2, D>(a[15]);
  if (mode == 0)
    launch_hydrogen_completion<0, KernelOps, D>(
        mgr, c, w, v, d, out.view, gd.view, gw.view);
  else if (mode == 1)
    launch_hydrogen_completion<1, KernelOps, D>(
        mgr, c, w, v, d, out.view, gd.view, gw.view);
  else
    launch_hydrogen_completion<2, KernelOps, D>(
        mgr, c, w, v, d, out.view, gd.view, gw.view);
  return {out.tensor, gd.tensor, gw.tensor};
}

template <Device D, typename Real, typename Int>
Tensor hydrogen_input_typed(const std::vector<Tensor>& a, double tol) {
  using namespace io::details::compiled;
  auto out =
      TPack<bool, 3, D>::empty({a[2].size(0), a[2].size(1), a[2].size(2)});
  HydrogenInputContext<Real, Int, D> c{
      tv<Int, 2, D>(a[0]),
      tv<Vec<Real, 3>, 3, D>(a[1]),
      tv<bool, 3, D>(a[2]),
      tv<int64_t, 2, D>(a[3]),
      tv<Real, 2, D>(a[4]),
      Real(tol),
      out.view};
  ContextManager mgr;
  launch_hydrogen_input<KernelOps, D>(mgr, c);
  return out.tensor;
}

template <Device D, typename Real>
void conformer_inplace_typed(
    int64_t op,
    const Tensor& target_in,
    const std::vector<Tensor>& args_in,
    int64_t i0,
    int64_t i1) {
  using namespace pack::rotamer;
  using Binder = score::common::TViewBinder<D>;
  auto a = contig_vec(args_in);
  TORCH_CHECK(target_in.is_contiguous(), "conformer target must be contiguous");
  ContextManager mgr;
  if (op == 0) {
    TORCH_CHECK(target_in.dim() == 2 && target_in.size(1) == 9);
    MainchainDofCopy<Binder::template View, Real, int64_t> c{
        tv<int64_t, 1, D>(a[0]),
        tv<int64_t, 1, D>(a[1]),
        tv<int64_t, 1, D>(a[2]),
        tv<int64_t, 1, D>(a[3]),
        tv<int64_t, 1, D>(a[4]),
        tv<int64_t, 2, D>(a[5]),
        tv<int64_t, 4, D>(a[6]),
        tv<int64_t, 2, D>(a[7]),
        tv<Real, 2, D>(a[8]),
        tv<Real, 2, D>(target_in),
        int(i0)};
    launch_copy_mainchain_dofs<KernelOps, D, Real>(mgr, c);
  } else if (op == 1) {
    TORCH_CHECK(target_in.dim() == 2 && target_in.size(1) == 9);
    ChiDofAssignment<Binder::template View, Real, int64_t> c{
        tv<int64_t, 1, D>(a[0]),
        tv<int64_t, 1, D>(a[1]),
        tv<int64_t, 1, D>(a[2]),
        tv<int32_t, 2, D>(a[3]),
        tv<Real, 2, D>(a[4]),
        tv<int64_t, 2, D>(a[5]),
        tv<Real, 2, D>(a[6]),
        tv<Real, 2, D>(target_in)};
    launch_assign_chi_dofs<KernelOps, D, Real>(mgr, c);
  } else if (op == 2) {
    TORCH_CHECK(
        a[3].dim() == 2 && target_in.dim() == 2
        && a[3].size(1) == target_in.size(1));
    TORCH_CHECK(i1 == 0 || i1 == 1);
    ConformerRowCopy<Binder::template View, Real, int64_t> c{
        tv<int64_t, 1, D>(a[0]),
        tv<int64_t, 1, D>(a[1]),
        tv<int64_t, 1, D>(a[2]),
        tv<Real, 2, D>(a[3]),
        tv<Real, 2, D>(target_in)};
    launch_copy_conformer_rows<KernelOps, D>(mgr, c, i0, int(i1));
  } else if (op == 3) {
    TORCH_CHECK(target_in.dim() == 2 && target_in.size(1) == 9);
    ChiDofCorrection<Binder::template View, Real, int64_t> c{
        tv<int64_t, 1, D>(a[0]),
        tv<int64_t, 1, D>(a[1]),
        tv<int64_t, 1, D>(a[2]),
        tv<int32_t, 2, D>(a[3]),
        tv<Real, 2, D>(a[4]),
        tv<Real, 2, D>(a[5]),
        tv<int64_t, 3, D>(a[6]),
        tv<int64_t, 2, D>(a[7]),
        tv<Real, 2, D>(target_in)};
    launch_correct_chi_dofs<KernelOps, D, Real>(mgr, c);
  } else {
    TORCH_CHECK(false, "invalid conformer_inplace op");
  }
}

template <Device D, typename Real>
std::vector<Tensor> conformer_op_typed(
    int64_t op,
    const std::vector<Tensor>& args_in,
    int64_t i0,
    int64_t i1,
    bool flag) {
  using namespace pack::rotamer;
  using Binder = score::common::TViewBinder<D>;
  auto a = contig_vec(args_in);
  ContextManager mgr;
  if (op == 0) {
    int n = score::common::checked_dispatch_size(i0, "conformer row indices");
    auto out = TPack<int64_t, 2, D>::empty({2, n});
    ConformerRowIndexPlan<Binder::template View, int64_t> c{
        tv<int64_t, 1, D>(a[0]),
        tv<int64_t, 1, D>(a[1]),
        tv<int64_t, 1, D>(a[2]),
        out.view};
    launch_conformer_row_indices<KernelOps, D>(mgr, c, int(i1));
    return {out.tensor};
  } else if (op == 1) {
    int n = score::common::checked_dispatch_product(
        a[3].size(0), a[3].size(1), "conformer chi indices");
    auto out = TPack<int64_t, 2, D>::empty({2, n});
    ChiDofIndexPlan<Binder::template View, int64_t> c{
        tv<int64_t, 1, D>(a[0]),
        tv<int64_t, 1, D>(a[1]),
        tv<int64_t, 1, D>(a[2]),
        tv<int32_t, 2, D>(a[3]),
        tv<int64_t, 2, D>(a[4]),
        out.view,
        i0};
    launch_chi_dof_indices<KernelOps, D>(mgr, c);
    return {out.tensor};
  } else if (op == 2) {
    int n = score::common::checked_dispatch_product(
        a[0].numel(), a[5].size(1), "mainchain rows");
    auto out = TPack<int64_t, 2, D>::empty({2, n});
    MainchainDofIndexPlan<Binder::template View, int64_t> c{
        tv<int64_t, 1, D>(a[0]),
        tv<int64_t, 1, D>(a[1]),
        tv<int64_t, 1, D>(a[2]),
        tv<int64_t, 1, D>(a[3]),
        tv<int64_t, 1, D>(a[4]),
        tv<int64_t, 2, D>(a[5]),
        tv<int64_t, 4, D>(a[6]),
        tv<int64_t, 2, D>(a[7]),
        int(i0)};
    launch_mainchain_row_indices<KernelOps, D>(mgr, c, out.view);
    return {out.tensor};
  } else if (op == 3) {
    int atoms = score::common::checked_dispatch_product(
        a[0].numel(), a[5].size(1), "mainchain atoms");
    int n = score::common::checked_dispatch_product(
        atoms, 9, "mainchain dof indices");
    auto out = TPack<int64_t, 2, D>::empty({2, n});
    MainchainDofCopy<Binder::template View, Real, int64_t> c{
        tv<int64_t, 1, D>(a[0]),
        tv<int64_t, 1, D>(a[1]),
        tv<int64_t, 1, D>(a[2]),
        tv<int64_t, 1, D>(a[3]),
        tv<int64_t, 1, D>(a[4]),
        tv<int64_t, 2, D>(a[5]),
        tv<int64_t, 4, D>(a[6]),
        tv<int64_t, 2, D>(a[7]),
        tv<Real, 2, D>(a[8]),
        tv<Real, 2, D>(a[9]),
        int(i0)};
    launch_mainchain_dof_indices<KernelOps, D, Real>(mgr, c, out.view);
    return {out.tensor};
  } else if (op == 4) {
    int n = score::common::checked_dispatch_product(
        a[3].size(0), a[3].size(1), "chi corr indices");
    auto out = TPack<int64_t, 2, D>::empty({5, n});
    ChiCorrectionIndexPlan<Binder::template View, int64_t> c{
        tv<int64_t, 1, D>(a[0]),
        tv<int64_t, 1, D>(a[1]),
        tv<int64_t, 1, D>(a[2]),
        tv<int32_t, 2, D>(a[3]),
        tv<int64_t, 3, D>(a[4]),
        tv<int64_t, 2, D>(a[5])};
    launch_chi_correction_indices<KernelOps, D>(mgr, c, out.view);
    return {out.tensor};
  } else if (op == 5) {
    auto gc = TPack<Real, 2, D>::zeros({a[1].size(0), 3});
    auto gw = TPack<Real, 2, D>::zeros({flag ? a[2].size(0) : 0, 9});
    ChiCorrectionDerivatives<Binder::template View, Real> c{
        tv<int64_t, 2, D>(a[0]),
        tv<Real, 2, D>(a[1]),
        tv<Real, 2, D>(a[2]),
        tv<Real, 2, D>(a[3]),
        gc.view,
        gw.view};
    if (flag)
      launch_chi_correction_derivatives<KernelOps, D, Real, true>(mgr, c);
    else
      launch_chi_correction_derivatives<KernelOps, D, Real, false>(mgr, c);
    return {gc.tensor, gw.tensor};
  }
  TORCH_CHECK(false, "invalid conformer_op");
}

template <Device D, typename Real>
std::vector<Tensor> dun_sample_chi_typed(
    const std::vector<Tensor>& args_in, int64_t max_samples) {
  using I = int32_t;
  auto a = contig_vec(args_in);
  auto& mgr = shared_ctx_mgr();
  auto res = pack::rotamer::dunbrack::NativeDunbrackChiSampler<
      score::common::DeviceOperations,
      D,
      Real,
      I,
      TPack,
      ContextManager>::
      f(mgr,
        tv<Vec<Real, 3>, 1, D>(a[0]),
        tv<Real, 3, D>(a[1]),
        tv<Vec<int64_t, 2>, 1, D>(a[2]),
        tv<Vec<int64_t, 2>, 1, D>(a[3]),
        tv<Real, 3, D>(a[4]),
        tv<Real, 3, D>(a[5]),
        tv<Vec<int64_t, 2>, 1, D>(a[6]),
        tv<Vec<int64_t, 2>, 1, D>(a[7]),
        tv<I, 1, D>(a[8]),
        tv<Vec<Real, 2>, 1, D>(a[9]),
        tv<Vec<Real, 2>, 1, D>(a[10]),
        tv<Vec<Real, 2>, 1, D>(a[11]),
        tv<Vec<Real, 2>, 1, D>(a[12]),
        tv<bool, 1, D>(a[13]),
        tv<Real, 4, D>(a[14]),
        tv<Vec<int64_t, 3>, 1, D>(a[15]),
        tv<Vec<int64_t, 3>, 1, D>(a[16]),
        tv<Vec<Real, 3>, 1, D>(a[17]),
        tv<Vec<Real, 3>, 1, D>(a[18]),
        tv<Vec<Real, 3>, 1, D>(a[19]),
        tv<I, 1, D>(a[20]),
        tv<I, 1, D>(a[21]),
        tv<I, 1, D>(a[22]),
        tv<I, 1, D>(a[23]),
        tv<int64_t, 1, D>(a[24]),
        tv<I, 1, D>(a[25]),
        tv<int64_t, 3, D>(a[26]),
        tv<I, 1, D>(a[27]),
        tv<I, 2, D>(a[28]),
        tv<I, 1, D>(a[29]),
        tv<I, 1, D>(a[30]),
        tv<Vec<I, 4>, 1, D>(a[31]),
        tv<I, 2, D>(a[32]),
        tv<I, 2, D>(a[33]),
        tv<Real, 3, D>(a[34]),
        tv<I, 2, D>(a[35]),
        tv<Real, 1, D>(a[36]),
        tv<I, 1, D>(a[37]),
        max_samples);
  return unpack_packs(std::move(res));
}

template <Device D, typename Real, bool Deriv>
std::pair<Tensor, TensorRef> alloc_kin_ws(
    const tmol::native::TensorOptions& opts,
    int64_t count,
    const Tensor& gens) {
  TORCH_CHECK(
      gens.device().is_cpu()
          && gens.scalar_type() == tmol::native::ScalarType::Int,
      "kinematic gens must be a CPU int32 tensor");
  uint64_t ws_bytes = kernels::kinematic_workspace_bytes<D>(
      count,
      gens.const_data_ptr<int32_t>(),
      int64_t(gens.numel() / 2),
      sizeof(Real) == 4 ? 32 : 64,
      Deriv ? 1 : 0);
  TORCH_CHECK(ws_bytes != UINT64_MAX, "invalid kinematic workspace");
  auto ws_raw = tmol::native::empty(
      {int64_t(ws_bytes + 64)}, opts.dtype(tmol::native::ScalarType::Byte));
  void* aligned = reinterpret_cast<void*>(
      (reinterpret_cast<uintptr_t>(ws_raw.data_ptr()) + 63) & ~uintptr_t(63));
  return {ws_raw, TensorRef{aligned, {int64_t(ws_bytes)}, 1, DType::U8}};
}

template <Device D, typename Real>
std::vector<Tensor> kin_forward_typed(
    const Tensor& dofs_in,
    const Tensor& nodes_in,
    const Tensor& scans_in,
    const Tensor& gens_in,
    const Tensor& kintree_in) {
  Tensor dofs = ensure_contig(dofs_in), nodes = ensure_contig(nodes_in),
         scans = ensure_contig(scans_in), gens = ensure_contig(gens_in),
         kintree = ensure_contig(kintree_in);
  int64_t const count = dofs.size(0);
  auto opts = dofs.options();
  auto xyz = tmol::native::empty({count, 3}, opts);
  auto hts = tmol::native::empty({count, 4, 4}, opts);
  auto [ws_raw, ws_r] = alloc_kin_ws<D, Real, false>(opts, count, gens);
  std::array<TensorRef, 4> in_r = {
      to_ref(dofs), to_ref(kintree), to_ref(nodes), to_ref(scans)};
  std::array<TensorRef, 2> out_r = {to_ref(hts.reshape({count, 16})), ws_r};
  kernels::execute_kinematic_scan<D, Real, false>(
      TensorSpan{in_r.data(), 4},
      to_ref(xyz),
      TensorSpan{out_r.data(), 2},
      gens.const_data_ptr<int32_t>(),
      size_t(gens.numel()));
  return {xyz, hts};
}

template <Device D, typename Real>
Tensor kin_deriv_typed(
    const Tensor& dVdx_in,
    const Tensor& hts_in,
    const Tensor& dofs_in,
    const Tensor& nodes_in,
    const Tensor& scans_in,
    const Tensor& gens_in,
    const Tensor& kintree_in) {
  Tensor dVdx = ensure_contig(dVdx_in), hts = ensure_contig(hts_in),
         dofs = ensure_contig(dofs_in), nodes = ensure_contig(nodes_in),
         scans = ensure_contig(scans_in), gens = ensure_contig(gens_in),
         kintree = ensure_contig(kintree_in);
  int64_t const count = dVdx.size(0);
  auto opts = dofs.options();
  auto ddofs = tmol::native::empty({count, 9}, opts);
  auto [ws_raw, ws_r] = alloc_kin_ws<D, Real, true>(opts, count, gens);
  std::array<TensorRef, 6> in_r = {
      to_ref(dVdx),
      to_ref(hts.reshape({count, 16})),
      to_ref(dofs),
      to_ref(kintree),
      to_ref(nodes),
      to_ref(scans)};
  kernels::execute_kinematic_scan<D, Real, true>(
      TensorSpan{in_r.data(), 6},
      to_ref(ddofs),
      TensorSpan{&ws_r, 1},
      gens.const_data_ptr<int32_t>(),
      size_t(gens.numel()));
  return ddofs;
}

template <Device D, typename Real>
Tensor kin_inverse_typed(
    const Tensor& coords_in,
    const Tensor& parent_in,
    const Tensor& fx_in,
    const Tensor& fy_in,
    const Tensor& fz_in,
    const Tensor& doftype_in) {
  Tensor coords = ensure_contig(coords_in), parent = ensure_contig(parent_in),
         fx = ensure_contig(fx_in), fy = ensure_contig(fy_in),
         fz = ensure_contig(fz_in), dt = ensure_contig(doftype_in);
  int64_t const n = coords.size(0);
  auto opts = coords.options();
  auto hts = tmol::native::empty({n, 4, 4}, opts);
  auto dofs = tmol::native::empty({n, 9}, opts);
  ContextManager mgr;
  kinematics::inverse_kinematics_native<KernelOps, D, Real, int32_t>(
      mgr,
      tv<kinematics::KinCoord<Real>, 1, D>(coords),
      tv<int32_t, 1, D>(parent),
      tv<int32_t, 1, D>(fx),
      tv<int32_t, 1, D>(fy),
      tv<int32_t, 1, D>(fz),
      tv<int32_t, 1, D>(dt),
      tv<kinematics::KinTransform<Real>, 1, D>(hts.reshape({n, 16})),
      tv<kinematics::KinDofs<Real>, 1, D>(dofs));
  return dofs;
}

template <Device D>
std::vector<Tensor> kin_stencil_dev(
    int64_t op, const std::vector<Tensor>& args_in, int64_t i0, int64_t i1) {
  using I = int32_t;
  using S = kinematics::NativeKinForestFromStencil<
      score::common::DeviceOperations,
      D,
      I,
      TPack,
      ContextManager>;
  auto a = contig_vec(args_in);
  auto& mgr = shared_ctx_mgr();
  switch (op) {
    case 0:
      return unpack_packs(
          S::assemble_pose(
              mgr,
              i0,
              tv<I, 2, D>(a[0]),
              tv<I, 2, D>(a[1]),
              tv<I, 4, D>(a[2]),
              tv<I, 3, D>(a[3]),
              tv<I, 1, D>(a[4]),
              tv<bool, 2, D>(a[5]),
              tv<I, 1, D>(a[6]),
              tv<I, 2, D>(a[7]),
              tv<I, 2, D>(a[8]),
              tv<I, 1, D>(a[9]),
              tv<I, 3, D>(a[10]),
              tv<I, 3, D>(a[11]),
              tv<I, 3, D>(a[12]),
              tv<I, 5, D>(a[13]),
              tv<I, 5, D>(a[14]),
              tv<I, 4, D>(a[15]),
              tv<I, 5, D>(a[16]),
              tv<bool, 5, D>(a[17]),
              tv<bool, 5, D>(a[18]),
              tv<I, 5, D>(a[19]),
              tv<I, 3, Device::CPU>(a[20]),
              tv<I, 2, Device::CPU>(a[21]),
              tv<I, 4, Device::CPU>(a[22]),
              tv<I, 5, Device::CPU>(a[23]),
              tv<I, 2, Device::CPU>(a[24]),
              tv<I, 1, Device::CPU>(a[25])));
    case 1:
      return unpack_packs(
          S::get_kfo_indices_for_atoms(
              mgr,
              tv<I, 2, D>(a[0]),
              tv<I, 2, D>(a[1]),
              tv<I, 1, D>(a[2]),
              tv<bool, 2, D>(a[3])));
    case 2:
      return unpack_packs(
          S::get_kfo_atom_parents(
              mgr,
              tv<I, 2, D>(a[0]),
              tv<I, 4, D>(a[1]),
              tv<I, 2, D>(a[2]),
              tv<I, 3, D>(a[3]),
              tv<I, 3, D>(a[4]),
              tv<I, 2, D>(a[5]),
              tv<I, 3, D>(a[6]),
              tv<I, 1, D>(a[7]),
              tv<I, 1, D>(a[8]),
              tv<I, 2, D>(a[9])));
    case 3:
      return unpack_packs(
          S::get_children(
              mgr,
              tv<I, 2, D>(a[0]),
              tv<I, 3, D>(a[1]),
              tv<I, 2, D>(a[2]),
              tv<I, 1, D>(a[3]),
              tv<I, 1, D>(a[4])));
    case 4:
      return unpack_packs(
          S::get_id_and_frame_xyz(
              mgr,
              i0,
              tv<I, 2, D>(a[0]),
              tv<I, 2, D>(a[1]),
              tv<I, 1, D>(a[2]),
              tv<I, 1, D>(a[3]),
              tv<I, 1, D>(a[4]),
              tv<bool, 1, D>(a[5])));
    case 5:
      return unpack_packs(
          S::calculate_ff_edge_delays(
              mgr,
              tv<I, 2, D>(a[0]),
              tv<I, 2, D>(a[1]),
              tv<I, 3, Device::CPU>(a[2]),
              tv<I, 5, D>(a[3]),
              tv<I, 5, D>(a[4]),
              tv<I, 5, D>(a[5]),
              tv<I, 2, Device::CPU>(a[6]),
              tv<I, 4, Device::CPU>(a[7]),
              tv<I, 5, Device::CPU>(a[8]),
              tv<I, 2, Device::CPU>(a[9]),
              tv<I, 1, Device::CPU>(a[10])));
    case 6:
      return unpack_packs(
          S::get_jump_atom_indices(
              mgr, tv<I, 3, D>(a[0]), tv<I, 2, D>(a[1]), tv<I, 1, D>(a[2])));
    case 7:
      return {S::get_block_parent_connectivity_from_toposort(
                  mgr,
                  tv<I, 2, D>(a[0]),
                  tv<I, 4, D>(a[1]),
                  tv<I, 2, D>(a[2]),
                  tv<I, 2, D>(a[3]),
                  tv<I, 1, D>(a[4]),
                  tv<I, 3, D>(a[5]),
                  tv<I, 2, D>(a[6]),
                  tv<I, 2, D>(a[7]),
                  tv<I, 2, D>(a[8]),
                  tv<I, 1, D>(a[9]),
                  tv<I, 1, D>(a[10]),
                  tv<I, 2, D>(a[11]))
                  .tensor};
    case 8:
      return unpack_packs(
          S::get_scans2(
              mgr,
              i0,
              tv<I, 2, D>(a[0]),
              tv<I, 2, D>(a[1]),
              tv<I, 4, D>(a[2]),
              tv<I, 3, D>(a[3]),
              i1,
              tv<I, 2, D>(a[4]),
              tv<I, 1, D>(a[5]),
              tv<I, 2, D>(a[6]),
              tv<I, 2, D>(a[7]),
              tv<I, 3, D>(a[8]),
              tv<I, 3, D>(a[9]),
              tv<I, 2, D>(a[10]),
              tv<I, 3, D>(a[11]),
              tv<I, 1, D>(a[12]),
              tv<I, 1, D>(a[13]),
              tv<I, 2, D>(a[14]),
              tv<I, 3, D>(a[15]),
              tv<I, 5, D>(a[16]),
              tv<I, 5, D>(a[17]),
              tv<I, 4, D>(a[18]),
              tv<I, 5, D>(a[19]),
              tv<bool, 5, D>(a[20]),
              tv<bool, 5, D>(a[21]),
              tv<I, 5, D>(a[22])));
    case 9:
      return {S::create_minimizer_map(
                  mgr,
                  tv<I, 1, D>(a[0]),
                  i0,
                  tv<I, 2, D>(a[1]),
                  tv<I, 2, D>(a[2]),
                  tv<Eigen::Matrix<I, 2, 1>, 3, D>(a[3]),
                  tv<I, 3, D>(a[4]),
                  tv<I, 3, D>(a[5]),
                  tv<I, 2, D>(a[6]),
                  tv<bool, 2, D>(a[7]),
                  tv<I, 1, D>(a[8]),
                  tv<UnresolvedAtomID<I>, 3, D>(a[9]),
                  tv<bool, 2, D>(a[10]),
                  tv<I, 2, D>(a[11]),
                  tv<I, 3, D>(a[12]),
                  (i1 & 1) != 0,
                  (i1 & 2) != 0,
                  (i1 & 4) != 0,
                  (i1 & 8) != 0,
                  (i1 & 16) != 0,
                  (i1 & 32) != 0,
                  tv<bool, 2, D>(a[13]),
                  tv<bool, 2, D>(a[14]),
                  tv<bool, 2, D>(a[15]),
                  tv<bool, 2, D>(a[16]),
                  tv<bool, 2, D>(a[17]),
                  tv<bool, 2, D>(a[18]),
                  tv<bool, 2, D>(a[19]),
                  tv<bool, 2, D>(a[20]),
                  tv<bool, 2, D>(a[21]),
                  tv<bool, 2, D>(a[22]),
                  tv<bool, 3, D>(a[23]),
                  tv<bool, 3, D>(a[24]),
                  tv<bool, 3, D>(a[25]),
                  tv<bool, 3, D>(a[26]),
                  tv<bool, 3, D>(a[27]),
                  tv<bool, 3, D>(a[28]),
                  tv<bool, 3, D>(a[29]),
                  tv<bool, 3, D>(a[30]),
                  tv<bool, 3, D>(a[31]),
                  tv<bool, 3, D>(a[32]),
                  tv<bool, 4, D>(a[33]),
                  tv<bool, 4, D>(a[34]))
                  .tensor};
    default:
      TORCH_CHECK(false, "unknown kin_stencil op");
  }
}

// Unified device dispatcher for all exact-math operations.
template <Device D, typename Real>
inline score::lk_ball::potentials::
    WaterGenCtxT<score::common::TViewBinder<D>::template View, Real, int32_t>
    bind_water_ctx(const Tensor& rot_coords, const std::vector<Tensor>& a) {
  score::lk_ball::potentials::
      WaterGenCtxT<score::common::TViewBinder<D>::template View, Real, int32_t>
          c{};
  c.rot_coords = TCAST(rot_coords);
  c.rot_coord_offset = TCAST(a[0]);
  c.first_rot_for_block = TCAST(a[2]);
  c.first_rot_block_type = TCAST(a[3]);
  c.block_ind_for_rot = TCAST(a[4]);
  c.pose_ind_for_rot = TCAST(a[5]);
  c.block_type_ind_for_rot = TCAST(a[6]);
  c.rot_offset_for_block = TCAST(a[10]);
  c.lockstep_group_for_block = TCAST(a[11]);
  c.pose_stack_inter_residue_connections = TCAST(a[12]);
  c.block_type_n_atoms = TCAST(a[13]);
  c.block_type_n_interblock_bonds = TCAST(a[14]);
  c.block_type_atoms_forming_chemical_bonds = TCAST(a[15]);
  c.block_type_n_all_bonds = TCAST(a[16]);
  c.block_type_all_bonds = TCAST(a[17]);
  c.block_type_atom_all_bond_ranges = TCAST(a[18]);
  c.block_type_tile_n_donH = TCAST(a[19]);
  c.block_type_tile_n_acc = TCAST(a[20]);
  c.block_type_tile_donH_inds = TCAST(a[21]);
  c.block_type_tile_don_hvy_inds = TCAST(a[22]);
  c.block_type_tile_which_donH_for_hvy = TCAST(a[23]);
  c.block_type_tile_acc_inds = TCAST(a[24]);
  c.block_type_tile_hybridization = TCAST(a[25]);
  c.block_type_tile_acc_n_attached_H = TCAST(a[26]);
  c.block_type_atom_is_hydrogen = TCAST(a[27]);
  c.global_params = TCAST(a[28]);
  c.sp2_water_tors = TCAST(a[29]);
  c.sp3_water_tors = TCAST(a[30]);
  c.ring_water_tors = TCAST(a[31]);
  c.n_rots_total = int32_t(a[0].size(0));
  return c;
}

template <Device D, typename Real>
inline std::vector<Tensor> pack_build_ig_typed(
    int64_t bump_check,
    int64_t chunk_size_in,
    int64_t n_unique_entries,
    const std::vector<Tensor>& a) {
  auto& mgr = shared_ctx_mgr();
  using Int = int64_t;
  using namespace pack::compiled;
  TView<Int, 1, D> n_rots_for_pose = TCAST(a[0]);
  TView<Int, 1, D> rot_offset_for_pose = TCAST(a[1]);
  TView<Int, 2, D> n_rots_for_block = TCAST(a[2]);
  TView<Int, 2, D> rot_offset_for_block = TCAST(a[3]);
  TView<Int, 1, D> pose_for_rot = TCAST(a[4]);
  TView<int32_t, 1, D> block_ind_for_rot = TCAST(a[6]);
  TView<int32_t, 2, D> sparse_inds = TCAST(a[7]);
  TView<Real, 1, D> sparse_energies = TCAST(a[8]);
  int const chunk_size = int(chunk_size_in);
  int const n_poses = int(n_rots_for_pose.size(0));
  int const n_rotamers = int(pose_for_rot.size(0));
  int64_t const n_unique =
      n_unique_entries < 0 ? sparse_inds.size(1) : n_unique_entries;

  kernels::RetainedTopology<D, Int, TorchPack> ret;
  TPack<int64_t, 1, D> keep_rot_tp;
  TPack<int64_t, 1, Device::CPU> max_bc_tp;
  if (!bump_check && a.size() == 21) {
    max_bc_tp = a[9];
    ret.block_pose_counts = a[10];
    ret.rotamer_pose_counts = a[11];
    ret.rotamer_pose_offsets = a[12];
    ret.block_rotamer_counts = a[13];
    ret.block_rotamer_offsets = a[14];
    ret.block_for_rotamer = a[15];
    ret.fixed = a[16];
    ret.inverse_rotamers = a[17];
    ret.old_to_new_rot = a[18];
    keep_rot_tp = a[19];
    ret.keep_block = a[20];
    ret.max_molten_blocks = ret.block_rotamer_counts.view.size(1);
    ret.n_kept_rotamers = ret.block_for_rotamer.view.size(0);
  } else {
    keep_rot_tp = TPack<int64_t, 1, D>::full({n_rotamers}, bump_check ? 0 : 1);
    if (bump_check) {
      auto bounds = prepare_ig_bump_bounds<KernelOps, D, Real, Int, TPack>(
          mgr,
          chunk_size,
          n_rots_for_block,
          rot_offset_for_block,
          pose_for_rot,
          block_ind_for_rot,
          sparse_inds,
          sparse_energies,
          n_unique);
      launch_ig_keep_rotamers<KernelOps, D>(
          mgr,
          pose_for_rot,
          block_ind_for_rot,
          std::get<0>(bounds).view,
          std::get<1>(bounds).view,
          keep_rot_tp.view);
    }
    ret = kernels::compute_retained_topology<D, Int, TorchPack>(
        mgr,
        n_rots_for_block,
        rot_offset_for_block,
        rot_offset_for_pose,
        pose_for_rot,
        block_ind_for_rot,
        keep_rot_tp.view);
    int64_t const max_bc_pose = int64_t(
        KernelOps<D>::reduce(
            mgr,
            ret.rotamer_pose_counts.view.data(),
            n_poses,
            tmol::portable::maximum_t<Int>()));
    max_bc_tp = TPack<int64_t, 1, Device::CPU>::full({1}, max_bc_pose);
  }

  auto graph = kernels::build_ig_chunk_graph<D, Int, TorchPack>(
      mgr,
      chunk_size,
      n_poses,
      ret.max_molten_blocks,
      sparse_inds,
      keep_rot_tp.view,
      ret.old_to_new_rot.view,
      ret.block_for_rotamer.view,
      ret.block_rotamer_counts.view,
      ret.block_rotamer_offsets.view);

  auto bg_tp = TPack<Real, 1, D>::zeros({n_poses});
  auto e1_tp = TPack<Real, 1, D>::zeros({ret.n_kept_rotamers});
  auto e2_tp = TPack<Real, 1, D>::zeros({graph.n_2b});
  kernels::accumulate_build_ig_entries<D, Real, Real, Int>(
      mgr,
      chunk_size,
      ret.max_molten_blocks,
      sparse_inds,
      sparse_energies,
      block_ind_for_rot,
      keep_rot_tp.view,
      ret.old_to_new_rot.view,
      ret.keep_block.view,
      ret.block_for_rotamer.view,
      ret.fixed.view,
      ret.block_rotamer_counts.view,
      ret.block_rotamer_offsets.view,
      graph.nb_row_off.view,
      graph.nb_blks.view,
      graph.nb_ch_off.view,
      graph.ch_off.view,
      bg_tp.view,
      e1_tp.view,
      e2_tp.view);

  return {
      max_bc_tp.tensor,
      ret.block_pose_counts.tensor,
      ret.rotamer_pose_counts.tensor,
      ret.rotamer_pose_offsets.tensor,
      ret.block_rotamer_counts.tensor,
      ret.block_rotamer_offsets.tensor,
      ret.block_for_rotamer.tensor,
      ret.fixed.tensor,
      ret.inverse_rotamers.tensor,
      bg_tp.tensor,
      e1_tp.tensor,
      graph.nb_row_off.tensor,
      graph.nb_blks.tensor,
      graph.nb_ch_off.tensor,
      graph.ch_off.tensor,
      e2_tp.tensor};
}

template <Device D, typename Real>
inline std::vector<Tensor> pack_stream_ig_typed(
    int64_t op, int64_t chunk_size_in, const std::vector<Tensor>& a) {
  auto& mgr = shared_ctx_mgr();
  using Int = int64_t;
  using namespace pack::compiled;
  using Ctx = InteractionGraphEntryCtxT<
      score::common::TViewBinder<D>::template View,
      Real,
      Int>;
  int const cs = int(chunk_size_in);
  LAUNCH_BOX_32;
  if (op == 0) {
    TView<Int, 2, D> nr = TCAST(a[0]);
    TView<Int, 2, D> nrm = TCAST(a[1]);
    int p = int(nr.size(0)), b = int(nr.size(1)), m = int(nrm.size(1));
    auto adj = TPack<int32_t, 3, D>::zeros({p, m, (m + 31) / 32});
    auto o2m = TPack<int64_t, 2, D>::full({p, b}, -1);
    launch_ig_initialize_pose<KernelOps, D>(mgr, nr, o2m.view);
    return {adj.tensor, o2m.tensor};
  }
  if (op == 1) {
    Ctx c{};
    c.block_ind_for_rot = TCAST(a[0]);
    c.orig_block_to_molten = TCAST(a[1]);
    c.block_adjacency = TCAST(a[2]);
    c.sparse_inds = TCAST(a[3]);
    c.max_n_molten_blocks = int(c.block_adjacency.size(1));
    int n = score::common::checked_dispatch_size(
        c.sparse_inds.size(1), "streaming interaction-graph topology");
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, n, [=] TMOL_DEVICE_FUNC(int idx) {
          ig_note_block_pair<KernelOps, D>(c, idx);
        });
    return {a[2]};
  }
  if (op == 2) {
    auto r = kernels::stream_ig_finalize_neighbors<D, Int, TorchPack>(
        mgr, cs, TCAST(a[0]), TCAST(a[1]));
    return {
        r.nb_row.tensor,
        r.nb_blk.tensor,
        r.nb_ch_off.tensor,
        r.nb_bs_off.tensor,
        r.ch_adj.tensor};
  }
  if (op == 3) {
    Ctx c{};
    c.rot_offset_for_block = TCAST(a[1]);
    c.block_ind_for_rot = TCAST(a[2]);
    c.orig_block_to_molten = TCAST(a[3]);
    c.n_bc_rots_for_molten_block = TCAST(a[4]);
    c.neighbor_row_offsets = TCAST(a[5]);
    c.neighbor_blocks = TCAST(a[6]);
    c.neighbor_chunk_bitset_offsets = TCAST(a[7]);
    c.chunk_adjacency = TCAST(a[8]);
    c.sparse_inds = TCAST(a[9]);
    c.chunk_size = cs;
    c.max_n_molten_blocks = int(c.n_bc_rots_for_molten_block.size(1));
    int n = score::common::checked_dispatch_size(
        c.sparse_inds.size(1), "streaming interaction-graph chunk topology");
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, n, [=] TMOL_DEVICE_FUNC(int idx) {
          ig_note_chunk_pair<KernelOps, D>(c, idx);
        });
    return {a[8]};
  }
  if (op == 4) {
    auto r = kernels::stream_ig_finalize_chunks<D, Int, TorchPack>(
        mgr,
        cs,
        TCAST(a[0]),
        TCAST(a[1]),
        TCAST(a[2]),
        TCAST(a[3]),
        TCAST(a[4]),
        TCAST(a[5]),
        true);
    auto e2 = TPack<Real, 1, D>::zeros({r.n_2b});
    return {r.ch_off.tensor, e2.tensor};
  }
  if (op == 5) {
    kernels::run_ig_accumulate<D, Real, Real, Int>(
        mgr,
        cs,
        TCAST(a[14]),
        TCAST(a[15]),
        TCAST(a[2]),
        TCAST(a[3]),
        TCAST(a[1]),
        TCAST(a[4]),
        TCAST(a[5]),
        TCAST(a[6]),
        TCAST(a[7]),
        TCAST(a[8]),
        TCAST(a[9]),
        TCAST(a[10]),
        TCAST(a[11]),
        TCAST(a[12]),
        TCAST(a[13]));
    return {a[11], a[12], a[13]};
  }
  TORCH_CHECK(false, "invalid pack_stream_ig op");
}

template <Device D>
struct ExactDispatch {
  static std::vector<Tensor> pose_fwd(
      int64_t op,
      const Tensor& coords,
      const std::vector<Tensor>& args,
      bool bp,
      bool derivs);
  static Tensor pose_bwd(
      int64_t op,
      const Tensor& coords,
      const std::vector<Tensor>& args,
      const Tensor& dTdV);
  static std::vector<Tensor> rot_fwd(
      int64_t op,
      const Tensor& coords,
      const std::vector<Tensor>& args,
      bool bp,
      bool derivs,
      bool topo);
  static Tensor rot_bwd(
      int64_t op,
      const Tensor& coords,
      const std::vector<Tensor>& args,
      const std::vector<Tensor>& aux,
      const Tensor& dTdV);
  static std::vector<Tensor> na_score(
      const Tensor& coords,
      const std::vector<Tensor>& args,
      double pt,
      double bbs,
      bool derivs,
      const Tensor& ew);
  static Tensor na_bwd(const Tensor& derivs, const Tensor& grad_out);
  static std::vector<Tensor> na_topo(const std::vector<Tensor>& args);
  static std::vector<Tensor> torsion_angle(const Tensor& coords);
  static std::vector<Tensor> expand_constraint(
      const std::vector<Tensor>& args, bool expanded);
  static std::vector<Tensor> armijo(
      int64_t op, const std::vector<Tensor>& args, double f0, double f1);
  static void lbfgs_op(
      int64_t op, const std::vector<Tensor>& args, int64_t i0, int64_t i1);
  static Tensor leaf_atoms(bool backward, const std::vector<Tensor>& args);
  static std::vector<Tensor> io_op(
      int64_t op, const std::vector<Tensor>& args_in, double f0, int64_t i0);
  static void conformer_inplace(
      int64_t op,
      const Tensor& target,
      const std::vector<Tensor>& args,
      int64_t i0,
      int64_t i1);
  static std::vector<Tensor> conformer_op(
      int64_t op,
      const std::vector<Tensor>& args,
      int64_t i0,
      int64_t i1,
      bool flag);
  static std::vector<Tensor> dun_sample_chi(
      const std::vector<Tensor>& args, int64_t max_samples);
  static std::vector<Tensor> kin_fwd(
      const Tensor& dofs,
      const Tensor& nodes,
      const Tensor& scans,
      const Tensor& gens,
      const Tensor& kintree);
  static Tensor kin_deriv(
      const Tensor& dVdx,
      const Tensor& hts,
      const Tensor& dofs,
      const Tensor& nodes,
      const Tensor& scans,
      const Tensor& gens,
      const Tensor& kintree);
  static Tensor kin_inv(
      const Tensor& coords,
      const Tensor& parent,
      const Tensor& fx,
      const Tensor& fy,
      const Tensor& fz,
      const Tensor& doftype);
  static std::vector<Tensor> kin_stencil(
      int64_t op, const std::vector<Tensor>& args, int64_t i0, int64_t i1);
  static std::vector<Tensor> hbond_bases(
      bool compute_coords, const std::vector<Tensor>& a);
  static Tensor gather_hbond_bases(const Tensor& coords, const Tensor& indices);
  static Tensor water_gen_fwd(
      const Tensor& rot_coords, const std::vector<Tensor>& a);
  static Tensor water_gen_bwd(
      const Tensor& dE_dWxyz,
      const Tensor& rot_coords,
      const std::vector<Tensor>& a);
  static std::vector<Tensor> pack_build_ig(
      int64_t bump_check,
      int64_t chunk_size_in,
      int64_t n_unique_entries,
      const std::vector<Tensor>& a);
  static std::vector<Tensor> pack_stream_ig(
      int64_t op, int64_t chunk_size_in, const std::vector<Tensor>& a);
  static std::vector<Tensor> pack_anneal(
      int64_t max_n_rots_per_pose,
      int64_t chunk_size_in,
      int64_t n_hitemp_traj,
      const std::vector<Tensor>& a);
};

template <Device D>
std::vector<Tensor> ExactDispatch<D>::pose_fwd(
    int64_t op,
    const Tensor& coords,
    const std::vector<Tensor>& args,
    bool bp,
    bool derivs) {
  return dispatch_float_ret<D>(coords, [&](auto r) {
    return score::common::with_pose_energy_accumulation<D, decltype(r)>(
        bp, [&](auto energy_type) {
          return exact_pose_typed<false, D, decltype(r), decltype(energy_type)>(
              op, coords, args, bp, derivs);
        });
  });
}

template <Device D>
Tensor ExactDispatch<D>::pose_bwd(
    int64_t op,
    const Tensor& coords,
    const std::vector<Tensor>& args,
    const Tensor& dTdV) {
  return dispatch_float_ret<D>(coords, [&](auto r) {
    return exact_pose_typed<true, D, decltype(r)>(
        op, coords, args, true, true, dTdV);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::rot_fwd(
    int64_t op,
    const Tensor& coords,
    const std::vector<Tensor>& args,
    bool bp,
    bool derivs,
    bool topo) {
  return dispatch_float_ret<D>(coords, [&](auto r) {
    return exact_rotamer_forward_typed<D, decltype(r)>(
        op, coords, args, bp, derivs, topo);
  });
}

template <Device D>
Tensor ExactDispatch<D>::rot_bwd(
    int64_t op,
    const Tensor& coords,
    const std::vector<Tensor>& args,
    const std::vector<Tensor>& aux,
    const Tensor& dTdV) {
  return dispatch_float_ret<D>(coords, [&](auto r) {
    return exact_rotamer_backward_typed<D, decltype(r)>(
        op, coords, args, aux, dTdV);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::na_score(
    const Tensor& coords,
    const std::vector<Tensor>& args,
    double pt,
    double bbs,
    bool derivs,
    const Tensor& ew) {
  return dispatch_float_ret<D>(coords, [&](auto r) {
    return na_torsion_score_typed<D, decltype(r)>(
        coords, args, pt, bbs, derivs, ew);
  });
}

template <Device D>
Tensor ExactDispatch<D>::na_bwd(const Tensor& derivs, const Tensor& grad_out) {
  return dispatch_float_ret<D>(derivs, [&](auto r) {
    return na_torsion_backward_typed<D, decltype(r)>(derivs, grad_out);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::na_topo(const std::vector<Tensor>& args) {
  return with_device_ret<D>(
      args[0], [&] { return na_rotamer_topology_dev<D>(args); });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::torsion_angle(const Tensor& coords) {
  return dispatch_float_ret<D>(coords, [&](auto r) {
    return torsion_angle_typed<D, decltype(r)>(coords);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::expand_constraint(
    const std::vector<Tensor>& args, bool expanded) {
  return with_device_ret<D>(args[0], [&] {
    auto st = args[0].scalar_type();
    if (st == tmol::native::ScalarType::Int)
      return expand_constraint_typed<D, int32_t>(args, expanded);
    if (st == tmol::native::ScalarType::Long)
      return expand_constraint_typed<D, int64_t>(args, expanded);
    TORCH_CHECK(false, "expand_constraint requires int32 or int64 indices");
    return std::vector<Tensor>{};
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::armijo(
    int64_t op, const std::vector<Tensor>& args, double f0, double f1) {
  return with_device_ret<D>(
      args[1], [&] { return armijo_typed<D>(op, args, f0, f1); });
}

template <Device D>
void ExactDispatch<D>::lbfgs_op(
    int64_t op, const std::vector<Tensor>& args, int64_t i0, int64_t i1) {
  TORCH_CHECK(!args.empty(), "lbfgs_op requires tensor operands");
  auto dev = args[0].device();
  for (size_t i = 1; i < args.size(); ++i)
    TORCH_CHECK(
        args[i].device() == dev, "lbfgs_op operands must share a device");
  dispatch_float_dev<D>(args[0], [&](auto real_tag) {
    using Real = decltype(real_tag);
    if (op == 0) {
      TORCH_CHECK(args.size() == 7, "lbfgs_op(0) requires 7 tensors");
      Tensor grad = ensure_contig(args[0]);
      for (size_t i = 1; i < 7; ++i)
        TORCH_CHECK(
            args[i].is_contiguous(), "lbfgs_op(0) buffers must be contiguous");
      TORCH_CHECK(grad.dim() == 2, "lbfgs_op(0) grad must be 2D [P, N]");
      int64_t const P = grad.size(0), N = grad.size(1);
      TORCH_CHECK(
          args[1].dim() == 3 && args[1].size(0) == P && args[1].size(2) == N
              && args[2].sizes() == args[1].sizes(),
          "lbfgs_op(0) Y/S must have shape [P, M_cap, N]");
      int64_t const M_cap = args[1].size(1);
      TORCH_CHECK(
          args[3].dim() == 3 && args[3].size(0) == P && args[3].size(1) == M_cap
              && args[3].size(2) == M_cap,
          "lbfgs_op(0) SY must have shape [P, M_cap, M_cap]");
      TORCH_CHECK(
          args[4].sizes() == grad.sizes() && args[6].sizes() == grad.sizes(),
          "lbfgs_op(0) q_buf/d_out must have shape [P, N]");
      TORCH_CHECK(
          i0 >= 0 && args[5].numel() >= 4 * P * i0,
          "lbfgs_op(0) small_buf requires at least 4 * P * m elements");
      kernels::lbfgs_direction_native<D, Real>(
          grad.data_ptr<Real>(),
          args[1].data_ptr<double>(),
          args[2].data_ptr<double>(),
          args[3].data_ptr<double>(),
          args[4].data_ptr<double>(),
          args[5].data_ptr<double>(),
          args[6].data_ptr<Real>(),
          int(P),
          int(M_cap),
          int(N),
          int(i0),
          int(i1));
    } else if (op == 1) {
      TORCH_CHECK(args.size() == 10, "lbfgs_op(1) requires 10 tensors");
      Tensor y = ensure_contig(args[6]), s = ensure_contig(args[7]),
             x = ensure_contig(args[8]), keep = ensure_contig(args[9]);
      for (size_t i = 0; i < 6; ++i)
        TORCH_CHECK(
            args[i].is_contiguous(), "lbfgs_op(1) buffers must be contiguous");
      TORCH_CHECK(
          args[2].dim() == 3 && args[3].sizes() == args[2].sizes(),
          "lbfgs_op(1) Y/S must have shape [P, M_cap, N]");
      int64_t const P = args[2].size(0), M_cap = args[2].size(1),
                    N = args[2].size(2), PN = P * N;
      TORCH_CHECK(
          args[4].dim() == 3 && args[4].size(0) == P && args[4].size(1) == M_cap
              && args[4].size(2) == M_cap,
          "lbfgs_op(1) SY must have shape [P, M_cap, M_cap]");
      TORCH_CHECK(
          args[0].numel() == PN && args[1].numel() == PN
              && args[5].numel() == PN && y.numel() == PN && s.numel() == PN
              && x.numel() == PN,
          "lbfgs_op(1) vector operands must have P * N elements");
      bool const has_keep = keep.numel() > 0;
      TORCH_CHECK(
          !has_keep || keep.numel() == P,
          "lbfgs_op(1) keep mask must be empty or length P");
      kernels::lbfgs_update_history_native<D, Real>(
          args[0].data_ptr<Real>(),
          args[1].data_ptr<Real>(),
          args[2].data_ptr<double>(),
          args[3].data_ptr<double>(),
          args[4].data_ptr<double>(),
          args[5].data_ptr<Real>(),
          y.data_ptr<Real>(),
          s.data_ptr<Real>(),
          x.data_ptr<Real>(),
          has_keep ? keep.data_ptr<bool>() : nullptr,
          int(P),
          int(M_cap),
          int(N),
          int(i0),
          int(i1),
          has_keep);
    } else {
      TORCH_CHECK(false, "invalid lbfgs_op");
    }
  });
}

template <Device D>
Tensor ExactDispatch<D>::leaf_atoms(
    bool backward, const std::vector<Tensor>& args) {
  return with_device_ret<D>(
      args[0], [&] { return leaf_atoms_typed<D>(backward, args); });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::io_op(
    int64_t op, const std::vector<Tensor>& args_in, double f0, int64_t i0) {
  auto a = contig_vec(args_in);
  return dispatch_float_ret<D>(
      (op == 2) ? a[1] : a[0], [&](auto r) -> std::vector<Tensor> {
        using Real = decltype(r);
        if (op == 0) return {resolve_his_taut_typed<D, Real>(a)};
        auto st = (op == 1 ? a[1] : a[0]).scalar_type();
        if (op == 1) {
          if (st == tmol::native::ScalarType::Int)
            return hydrogen_completion_typed<D, Real, int32_t>(a, i0);
          if (st == tmol::native::ScalarType::Long)
            return hydrogen_completion_typed<D, Real, int64_t>(a, i0);
          TORCH_CHECK(
              false, "hydrogen_completion requires int32 or int64 indices");
        } else if (op == 2) {
          if (st == tmol::native::ScalarType::Int)
            return {hydrogen_input_typed<D, Real, int32_t>(a, f0)};
          if (st == tmol::native::ScalarType::Long)
            return {hydrogen_input_typed<D, Real, int64_t>(a, f0)};
          TORCH_CHECK(false, "hydrogen_input requires int32 or int64 indices");
        }
        TORCH_CHECK(false, "invalid io_op");
        return {};
      });
}

template <Device D>
void ExactDispatch<D>::conformer_inplace(
    int64_t op,
    const Tensor& target,
    const std::vector<Tensor>& args,
    int64_t i0,
    int64_t i1) {
  dispatch_float_dev<D>(target, [&](auto r) {
    conformer_inplace_typed<D, decltype(r)>(op, target, args, i0, i1);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::conformer_op(
    int64_t op,
    const std::vector<Tensor>& args,
    int64_t i0,
    int64_t i1,
    bool flag) {
  const Tensor& anchor = (op == 3) ? args[8] : (op == 5 ? args[1] : args[0]);
  if (op == 3 || op == 5)
    return dispatch_float_ret<D>(anchor, [&](auto r) {
      return conformer_op_typed<D, decltype(r)>(op, args, i0, i1, flag);
    });
  return with_device_ret<D>(anchor, [&] {
    return conformer_op_typed<D, float>(op, args, i0, i1, flag);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::dun_sample_chi(
    const std::vector<Tensor>& args, int64_t max_samples) {
  return dispatch_float_ret<D>(args[0], [&](auto r) {
    return dun_sample_chi_typed<D, decltype(r)>(args, max_samples);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::kin_fwd(
    const Tensor& dofs,
    const Tensor& nodes,
    const Tensor& scans,
    const Tensor& gens,
    const Tensor& kintree) {
  return dispatch_float_ret<D>(dofs, [&](auto r) {
    return kin_forward_typed<D, decltype(r)>(dofs, nodes, scans, gens, kintree);
  });
}

template <Device D>
Tensor ExactDispatch<D>::kin_deriv(
    const Tensor& dVdx,
    const Tensor& hts,
    const Tensor& dofs,
    const Tensor& nodes,
    const Tensor& scans,
    const Tensor& gens,
    const Tensor& kintree) {
  return dispatch_float_ret<D>(hts, [&](auto r) {
    return kin_deriv_typed<D, decltype(r)>(
        dVdx, hts, dofs, nodes, scans, gens, kintree);
  });
}

template <Device D>
Tensor ExactDispatch<D>::kin_inv(
    const Tensor& coords,
    const Tensor& parent,
    const Tensor& fx,
    const Tensor& fy,
    const Tensor& fz,
    const Tensor& doftype) {
  return dispatch_float_ret<D>(coords, [&](auto r) {
    return kin_inverse_typed<D, decltype(r)>(
        coords, parent, fx, fy, fz, doftype);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::kin_stencil(
    int64_t op, const std::vector<Tensor>& args, int64_t i0, int64_t i1) {
  return with_device_ret<D>(
      args[0], [&] { return kin_stencil_dev<D>(op, args, i0, i1); });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::hbond_bases(
    bool compute_coords, const std::vector<Tensor>& a) {
  auto& mgr = shared_ctx_mgr();
  return dispatch_float_ret<D>(a[0], [&](auto real_tag) -> std::vector<Tensor> {
    using Real = decltype(real_tag);
    using Int = int32_t;
    using namespace score::hbond::potentials;
    int64_t n_atoms = a[0].size(0);
    auto dc = TPack<Vec<Real, 3>, 2, D>::full(
        {compute_coords ? n_atoms : 0, 3}, Real(NAN));
    auto di = TPack<Int, 2, D>::full({n_atoms, 3}, -1);
    HBondBasesCtxT<score::common::TViewBinder<D>::template View, Real, Int> c{};
    c.rot_coords = TCAST(a[0]);
    c.rot_coord_offset = TCAST(a[1]);
    c.first_rot_for_block = TCAST(a[2]);
    c.first_rot_block_type = TCAST(a[3]);
    c.block_ind_for_rot = TCAST(a[4]);
    c.pose_ind_for_rot = TCAST(a[5]);
    c.block_type_ind_for_rot = TCAST(a[6]);
    c.pose_stack_inter_residue_connections = TCAST(a[7]);
    c.block_type_n_atoms = TCAST(a[8]);
    c.block_type_n_interblock_bonds = TCAST(a[9]);
    c.block_type_atoms_forming_chemical_bonds = TCAST(a[10]);
    c.block_type_n_all_bonds = TCAST(a[11]);
    c.block_type_all_bonds = TCAST(a[12]);
    c.block_type_atom_all_bond_ranges = TCAST(a[13]);
    c.block_type_tile_n_donH = TCAST(a[14]);
    c.block_type_tile_n_acc = TCAST(a[15]);
    c.block_type_tile_donH_inds = TCAST(a[16]);
    c.block_type_tile_acc_inds = TCAST(a[17]);
    c.block_type_tile_hybridization = TCAST(a[18]);
    c.block_type_atom_is_hydrogen = TCAST(a[19]);
    c.derived_coords = dc.view;
    c.derived_atom_inds = di.view;
    if (compute_coords)
      launch_hbond_bases<score::common::DeviceOperations, D, Real, Int, true>(
          mgr, c);
    else
      launch_hbond_bases<score::common::DeviceOperations, D, Real, Int, false>(
          mgr, c);
    return {dc.tensor, di.tensor};
  });
}

template <Device D>
Tensor ExactDispatch<D>::gather_hbond_bases(
    const Tensor& coords, const Tensor& indices) {
  auto& mgr = shared_ctx_mgr();
  return dispatch_float_ret<D>(coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    auto res = TPack<Vec<Real, 3>, 2, D>::empty({indices.size(0), 3});
    score::hbond::potentials::HBondBasesCtxT<
        score::common::TViewBinder<D>::template View,
        Real,
        int32_t>
        c{};
    c.rot_coords = TCAST(coords);
    c.derived_atom_inds = TCAST(indices);
    c.derived_coords = res.view;
    score::hbond::potentials::
        gather_hbond_bases<score::common::DeviceOperations, D, Real>(mgr, c);
    return res.tensor;
  });
}

template <Device D>
Tensor ExactDispatch<D>::water_gen_fwd(
    const Tensor& rot_coords, const std::vector<Tensor>& a) {
  auto& mgr = shared_ctx_mgr();
  return dispatch_float_ret<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    using namespace score::lk_ball::potentials;
    auto waters = TPack<Vec<Real, 3>, 2, D>::full(
        {rot_coords.size(0), lk_max_n_water}, Real(NAN));
    auto c = bind_water_ctx<D, Real>(rot_coords, a);
    c.water_coords = waters.view;
    water_gen_forward<score::common::DeviceOperations, D, Real, int32_t>(
        mgr, c);
    return waters.tensor;
  });
}

template <Device D>
Tensor ExactDispatch<D>::water_gen_bwd(
    const Tensor& dE_dWxyz,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a) {
  auto& mgr = shared_ctx_mgr();
  return dispatch_float_ret<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    using GradReal = std::conditional_t<
        D == Device::CUDA && std::is_same_v<Real, float>,
        double,
        Real>;
    auto dE = TPack<Vec<GradReal, 3>, 1, D>::zeros({rot_coords.size(0)});
    auto c = bind_water_ctx<D, Real>(rot_coords, a);
    TView<Vec<Real, 3>, 2, D> dW = TCAST(dE_dWxyz);
    score::lk_ball::potentials::
        water_gen_backward<score::common::DeviceOperations, D, Real, int32_t>(
            mgr, c, dW, dE.view);
    return dE.template cast<Vec<Real, 3>>().tensor;
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::pack_build_ig(
    int64_t bump_check,
    int64_t chunk_size_in,
    int64_t n_unique_entries,
    const std::vector<Tensor>& a) {
  return dispatch_float_ret<D>(a[8], [&](auto r) {
    return pack_build_ig_typed<D, decltype(r)>(
        bump_check, chunk_size_in, n_unique_entries, a);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::pack_stream_ig(
    int64_t op, int64_t chunk_size_in, const std::vector<Tensor>& a) {
  return dispatch_float_ret<D>(a.back(), [&](auto r) {
    return pack_stream_ig_typed<D, decltype(r)>(op, chunk_size_in, a);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::pack_anneal(
    int64_t max_n_rots_per_pose,
    int64_t chunk_size_in,
    int64_t n_hitemp_traj,
    const std::vector<Tensor>& a) {
  return with_device_ret<D>(a[10], [&]() -> std::vector<Tensor> {
    Tensor seed_t;
    const uint64_t* cuda_seeds = nullptr;
    uint64_t cpu_seed = 0;
    bool independent_pose_seeds = false;
    bool funnel = false;
#ifdef __CUDACC__
    if constexpr (D == Device::CUDA) {
      seed_t = a.size() >= 13 ? a[12]
                              : native::random_seed_tensor(
                                    {3}, native::Device(native::kCUDA));
      independent_pose_seeds =
          a[0].size(0) > 1
          && to_ref(seed_t).size_bytes()
                 == size_t(a[0].size(0)) * 3 * sizeof(uint64_t);
      cuda_seeds = reinterpret_cast<const uint64_t*>(seed_t.data_ptr());
    }
#else
    if constexpr (D == Device::CPU) {
      funnel = native::get_num_threads() >= pack::compiled::AnnealerTrajectoryCounts::min_cpu_threads;
      seed_t = a.size() >= 13 ? a[12] : native::random_seed_tensor({}, native::Device(native::kCPU));
      cpu_seed = static_cast<uint64_t>(seed_t.item<int64_t>());
    }
#endif
    auto [scores, best] = kernels::run_anneal_core<D, TorchPack>(
        max_n_rots_per_pose,
        chunk_size_in,
        n_hitemp_traj,
        TCAST(a[0]),
        TCAST(a[1]),
        TCAST(a[2]),
        TCAST(a[3]),
        TCAST(a[4]),
        TCAST(a[5]),
        TCAST(a[6]),
        TCAST(a[7]),
        TCAST(a[8]),
        TCAST(a[9]),
        TCAST(a[10]),
        TCAST(a[11]),
        cuda_seeds,
        independent_pose_seeds,
        cpu_seed,
        funnel,
        [](int64_t begin, int64_t end, int64_t grain, auto fn) {
          native::parallel_for(begin, end, grain, fn);
        });
    return {scores.tensor, best.tensor};
  });
}

}  // namespace tmol::torch_bridge
