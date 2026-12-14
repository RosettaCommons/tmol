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
#include <tmol/utility/tensor/torch_context.hh>
#else
#include <tmol/backends/cpu/score/common/device_operations.cpu.impl.hh>
#include <tmol/pack/compiled/annealer_cpu_funnel.hh>
#endif

#include <tmol/kernels/pack_kin_io_opt.hh>
#include <tmol/kernels/score_bonded.hh>
#include <tmol/kernels/whole_pose_plan.hh>
#include <tmol/kinematics/compiled/native_pose_kinematics.impl.hh>
#include <tmol/pack/compiled/annealer_policy.hh>
#include <tmol/pack/compiled/interaction_graph_bounds.hh>
#include <tmol/pack/compiled/interaction_graph_retention.hh>
#include <tmol/pack/compiled/interaction_graph_topology.hh>
#include <tmol/pack/compiled/streaming_interaction_graph_kernels.hh>
#include <tmol/pack/rotamer/conformer_dofs.hh>
#include <tmol/pack/rotamer/dunbrack/dispatch.impl.hh>
#include <tmol/score/common/pose_energy_accumulation.hh>
#include <tmol/score/hbond/potentials/gen_hbond_bases_ctx.hh>
#include <tmol/score/hbond/potentials/native_hbond_bases.hh>
#include <tmol/score/lk_ball/potentials/constants.hh>
#include <tmol/score/lk_ball/potentials/gen_pose_waters_ctx.hh>
#include <tmol/score/lk_ball/potentials/gen_pose_waters_native.hh>
#include <tmol/score/lk_ball/potentials/params.hh>

namespace tmol::torch_bridge {

enum ExactScoreOp : int64_t {
  OP_BB_TORSION = 0,
  OP_CARTBONDED = 1,
  OP_GENBONDED = 2,
  OP_DUNBRACK = 3,
  OP_DISULFIDE = 4,
  OP_METAL = 5,
};

template <typename Real>
inline Tensor cast_to_real(const Tensor& t) {
  auto target = scalar_type_of<Real>();
  return t.scalar_type() == target ? t : t.to(target);
}

template <typename... Packs>
std::vector<Tensor> unpack_packs(std::tuple<Packs...>&& tup) {
  return std::apply(
      [](auto&&... p) { return std::vector<Tensor>{std::move(p.tensor)...}; },
      std::move(tup));
}

// ---------------------------------------------------------------------------
// Exact-math score forward/backward & rotamer dispatch (6 score terms)
// ---------------------------------------------------------------------------
template <Device D, typename Real>
std::vector<Tensor> exact_pose_forward_typed(
    int64_t op_id,
    const Tensor& coords_in,
    const std::vector<Tensor>& args_in,
    bool output_block_pair,
    bool compute_derivs) {
  using I = int32_t;
  using R3 = Vec<Real, 3>;
  using CoordQuad = tmol::portable::Mat<Real, 4, 3>;
  constexpr bool cuda_f32 = (D == Device::CUDA && std::is_same_v<Real, float>);
  using GradReal = std::conditional_t<cuda_f32, double, Real>;

  Tensor coords_c = ensure_contig(coords_in);
  std::vector<Tensor> a(args_in.size());
  for (size_t i = 0; i < args_in.size(); ++i) a[i] = ensure_contig(args_in[i]);

  auto opts = coords_c.options();
  auto rot_coords = tv<R3, 1, D>(coords_c);
  auto rot_coord_offset = tv<I, 1, D>(a[0]);
  auto first_rot_for_block = tv<I, 2, D>(a[2]);
  auto first_rot_block_type = tv<I, 2, D>(a[3]);
  int64_t const n_atoms = rot_coords.size(0);
  int64_t const n_rots = rot_coord_offset.size(0);
  int64_t const n_poses = first_rot_for_block.size(0);
  int64_t const max_n_blocks = first_rot_for_block.size(1);
  int64_t const n_V = output_block_pair ? max_n_blocks : 1;
  bool const accum_derivs = compute_derivs && !output_block_pair;
  ContextManager mgr;

  switch (op_id) {
    case OP_BB_TORSION: {
      using namespace score::backbone_torsion::potentials;
      Tensor V_out, dV_out;
      score::common::with_pose_energy_accumulation<D, Real>(
          output_block_pair, [&](auto prec) {
            using ER = decltype(prec);
            auto V = make_buf<ER, 4, D>(opts, {2, n_poses, n_V, n_V}, true);
            auto dV = make_buf<Vec<GradReal, 3>, 2, D>(
                opts, {2, accum_derivs ? n_atoms : 0}, accum_derivs);
            backbone_torsion_pose_forward<KernelOps, D, Real, I>(
                mgr,
                rot_coords,
                rot_coord_offset,
                first_rot_for_block,
                first_rot_block_type,
                tv<Vec<I, 2>, 3, D>(a[12]),
                tv<I, 3, D>(a[13]),
                tv<I, 2, D>(a[14]),
                tv<I, 2, D>(a[15]),
                tv<I, 1, D>(a[16]),
                tv<I, 1, D>(a[17]),
                tv<I, 1, D>(a[18]),
                tv<UnresolvedAtomID<I>, 2, D>(a[19]),
                tv<Real, 3, D>(a[20]),
                tv<RamaTableParams<Real>, 1, D>(a[21]),
                tv<Real, 4, D>(a[22]),
                tv<RamaTableParams<Real>, 1, D>(a[23]),
                tv<I, 2, D>(a[24]),
                output_block_pair,
                compute_derivs,
                V.view,
                dV.view);
            V_out = cast_to_real<Real>(V.tensor);
            dV_out = cast_to_real<Real>(dV.tensor);
            return 0;
          });
      return {V_out, dV_out};
    }
    case OP_CARTBONDED: {
      using namespace score::cartbonded::potentials;
      auto V = make_buf<GradReal, 4, D>(opts, {5, n_poses, n_V, n_V}, true);
      auto dV = make_buf<Vec<GradReal, 3>, 2, D>(
          opts, {5, accum_derivs ? n_atoms : 0}, accum_derivs);
      cartbonded_pose_forward<KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          first_rot_for_block,
          first_rot_block_type,
          tv<Vec<I, 2>, 3, D>(a[11]),
          tv<Vec<I, 3>, 3, D>(a[12]),
          tv<I, 2, D>(a[13]),
          tv<I, 2, D>(a[14]),
          tv<I, 2, D>(a[15]),
          tv<I, 1, D>(a[16]),
          tv<I, 2, D>(a[17]),
          tv<Vec<I, 5>, 1, D>(a[18]),
          tv<Vec<I, 2>, 1, D>(a[19]),
          tv<Vec<I, 5>, 1, D>(a[20]),
          tv<Vec<I, 5>, 1, D>(a[21]),
          tv<Vec<Real, 7>, 1, D>(a[22]),
          tv<Vec<I, 4>, 1, D>(a[23]),
          tv<I, 1, D>(a[24]),
          tv<Vec<I, 3>, 1, D>(a[25]),
          tv<Vec<I, 3>, 1, D>(a[26]),
          tv<I, 1, D>(a[27]),
          tv<I, 2, D>(a[28]),
          output_block_pair,
          compute_derivs,
          V.view,
          dV.view);
      return {cast_to_real<Real>(V.tensor), cast_to_real<Real>(dV.tensor)};
    }
    case OP_GENBONDED: {
      using namespace score::genbonded::potentials;
      Tensor V_out, dV_out;
      score::common::with_pose_energy_accumulation<D, Real>(
          output_block_pair, [&](auto prec) {
            using AR = decltype(prec);
            auto V = make_buf<AR, 4, D>(opts, {1, n_poses, n_V, n_V}, true);
            auto dV = make_buf<Vec<AR, 3>, 2, D>(
                opts, {1, accum_derivs ? n_atoms : 0}, accum_derivs);
            genbonded_pose_forward<KernelOps, D, Real, I>(
                mgr,
                rot_coords,
                rot_coord_offset,
                first_rot_for_block,
                first_rot_block_type,
                tv<Vec<I, 2>, 3, D>(a[11]),
                tv<Vec<I, 3>, 3, D>(a[12]),
                tv<Vec<I, 5>, 1, D>(a[13]),
                tv<I, 1, D>(a[14]),
                tv<Vec<Real, 5>, 1, D>(a[15]),
                tv<Vec<I, GB_MAX_HIER_DEPTH>, 2, D>(a[16]),
                tv<I, 2, D>(a[17]),
                tv<I, 3, D>(a[18]),
                tv<I, 2, D>(a[19]),
                tv<I, 2, D>(a[20]),
                tv<I, 1, D>(a[21]),
                tv<Vec<I, 6>, 1, D>(a[22]),
                tv<Vec<Real, 5>, 1, D>(a[23]),
                tv<Vec<I, 5>, 1, D>(a[24]),
                tv<Vec<Real, 5>, 1, D>(a[25]),
                tv<I, 2, D>(a[26]),
                output_block_pair,
                compute_derivs,
                V.view,
                dV.view);
            V_out = cast_to_real<Real>(V.tensor);
            dV_out = cast_to_real<Real>(dV.tensor);
            return 0;
          });
      return {V_out, dV_out};
    }
    case OP_DUNBRACK: {
      using namespace score::dunbrack::potentials;
      auto block_dih_uaids = tv<UnresolvedAtomID<I>, 3, D>(a[32]);
      int64_t const max_n_dih = block_dih_uaids.size(1);
      int64_t const n_deriv_rots = accum_derivs ? n_rots : 0;
      bool const z = (D == Device::CPU);
      auto dih_inds = make_buf<Vec<I, 4>, 2, D>(opts, {n_rots, max_n_dih}, z);
      auto dih_vals = make_buf<Real, 2, D>(opts, {n_rots, max_n_dih}, z);
      auto dih_deriv =
          (z && accum_derivs)
              ? TPack<CoordQuad, 2, D>::zeros({n_deriv_rots, max_n_dih})
              : TPack<CoordQuad, 2, D>::empty({n_deriv_rots, max_n_dih});
      auto dterm = (z && accum_derivs)
                       ? TPack<CoordQuad, 2, D>::zeros({n_deriv_rots, 3})
                       : TPack<CoordQuad, 2, D>::empty({n_deriv_rots, 3});
      auto rot_assign = make_buf<I, 1, D>(opts, {n_rots}, z);
      auto semi_assign = make_buf<I, 1, D>(opts, {n_rots}, z);
      Tensor V_out, dV_out;
      score::common::with_pose_energy_accumulation<D, Real>(
          output_block_pair, [&](auto prec) {
            using ER = decltype(prec);
            auto V = make_buf<ER, 4, D>(opts, {3, n_poses, n_V, n_V}, true);
            auto dV = make_buf<Vec<GradReal, 3>, 2, D>(
                opts, {3, accum_derivs ? n_atoms : 0}, accum_derivs);
            dunbrack_pose_forward<KernelOps, D, Real, I>(
                mgr,
                rot_coords,
                rot_coord_offset,
                first_rot_for_block,
                first_rot_block_type,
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
                block_dih_uaids,
                tv<I, 1, D>(a[33]),
                tv<I, 1, D>(a[34]),
                tv<I, 1, D>(a[35]),
                tv<I, 1, D>(a[36]),
                tv<I, 1, D>(a[37]),
                tv<I, 1, D>(a[38]),
                tv<I, 1, D>(a[39]),
                tv<I, 1, D>(a[40]),
                tv<I, 1, D>(a[41]),
                tv<I, 1, D>(a[42]),
                tv<I, 2, D>(a[43]),
                output_block_pair,
                compute_derivs,
                V.view,
                dV.view,
                dih_inds.view,
                dih_vals.view,
                dih_deriv.view,
                dterm.view,
                rot_assign.view,
                semi_assign.view);
            V_out = cast_to_real<Real>(V.tensor);
            dV_out = cast_to_real<Real>(dV.tensor);
            return 0;
          });
      return {V_out, dV_out};
    }
    case OP_DISULFIDE: {
      using namespace score::disulfide::potentials;
      auto V = make_buf<Real, 4, D>(opts, {1, n_poses, n_V, n_V}, true);
      auto dV = make_buf<R3, 2, D>(opts, {1, n_atoms}, compute_derivs);
      disulfide_pose_forward<KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          first_rot_for_block,
          first_rot_block_type,
          tv<Vec<I, 2>, 3, D>(a[12]),
          tv<bool, 2, D>(a[13]),
          tv<I, 3, D>(a[14]),
          tv<DisulfideGlobalParams<Real>, 1, D>(a[15]),
          output_block_pair,
          V.view,
          dV.view);
      return {V.tensor, dV.tensor};
    }
    case OP_METAL: {
      using namespace score::metal::potentials;
      auto V = make_buf<Real, 4, D>(opts, {1, n_poses, n_V, n_V}, true);
      auto dV = make_buf<R3, 2, D>(opts, {1, n_atoms}, compute_derivs);
      metal_coordination_pose_forward<KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          first_rot_for_block,
          first_rot_block_type,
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
          tv<MetalBridgeParams<Real>, 1, D>(a[21]),
          tv<I, 2, D>(a[22]),
          output_block_pair,
          compute_derivs,
          V.view,
          dV.view);
      return {V.tensor, dV.tensor};
    }
    default:
      TORCH_CHECK(false, "unknown exact pose score op_id");
  }
}

template <Device D, typename Real>
Tensor exact_pose_backward_typed(
    int64_t op_id,
    const Tensor& coords_in,
    const std::vector<Tensor>& args_in,
    const Tensor& dTdV_in) {
  using I = int32_t;
  using R3 = Vec<Real, 3>;
  using CoordQuad = tmol::portable::Mat<Real, 4, 3>;
  constexpr bool cuda_f32 = (D == Device::CUDA && std::is_same_v<Real, float>);
  using GradReal = std::conditional_t<cuda_f32, double, Real>;

  Tensor coords_c = ensure_contig(coords_in);
  Tensor dTdV_c = ensure_contig(dTdV_in);
  std::vector<Tensor> a(args_in.size());
  for (size_t i = 0; i < args_in.size(); ++i) a[i] = ensure_contig(args_in[i]);

  auto opts = coords_c.options();
  auto rot_coords = tv<R3, 1, D>(coords_c);
  auto rot_coord_offset = tv<I, 1, D>(a[0]);
  auto first_rot_for_block = tv<I, 2, D>(a[2]);
  auto first_rot_block_type = tv<I, 2, D>(a[3]);
  auto dTdV = tv<Real, 4, D>(dTdV_c);
  int64_t const n_atoms = rot_coords.size(0);
  int64_t const n_rots = rot_coord_offset.size(0);
  ContextManager mgr;

  switch (op_id) {
    case OP_BB_TORSION: {
      using namespace score::backbone_torsion::potentials;
      auto dV = make_buf<Vec<GradReal, 3>, 2, D>(opts, {2, n_atoms}, true);
      backbone_torsion_pose_backward<KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          first_rot_for_block,
          first_rot_block_type,
          tv<Vec<I, 2>, 3, D>(a[12]),
          tv<I, 3, D>(a[13]),
          tv<I, 2, D>(a[14]),
          tv<I, 2, D>(a[15]),
          tv<I, 1, D>(a[16]),
          tv<I, 1, D>(a[17]),
          tv<I, 1, D>(a[18]),
          tv<UnresolvedAtomID<I>, 2, D>(a[19]),
          tv<Real, 3, D>(a[20]),
          tv<RamaTableParams<Real>, 1, D>(a[21]),
          tv<Real, 4, D>(a[22]),
          tv<RamaTableParams<Real>, 1, D>(a[23]),
          tv<I, 2, D>(a[24]),
          dTdV,
          dV.view);
      return cast_to_real<Real>(dV.tensor);
    }
    case OP_CARTBONDED: {
      using namespace score::cartbonded::potentials;
      auto dV = make_buf<Vec<GradReal, 3>, 2, D>(opts, {5, n_atoms}, true);
      cartbonded_pose_backward<KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          first_rot_for_block,
          first_rot_block_type,
          tv<Vec<I, 2>, 3, D>(a[11]),
          tv<Vec<I, 3>, 3, D>(a[12]),
          tv<I, 2, D>(a[13]),
          tv<I, 2, D>(a[14]),
          tv<I, 2, D>(a[15]),
          tv<I, 1, D>(a[16]),
          tv<I, 2, D>(a[17]),
          tv<Vec<I, 5>, 1, D>(a[18]),
          tv<Vec<I, 2>, 1, D>(a[19]),
          tv<Vec<I, 5>, 1, D>(a[20]),
          tv<Vec<I, 5>, 1, D>(a[21]),
          tv<Vec<Real, 7>, 1, D>(a[22]),
          tv<Vec<I, 4>, 1, D>(a[23]),
          tv<I, 1, D>(a[24]),
          tv<Vec<I, 3>, 1, D>(a[25]),
          tv<Vec<I, 3>, 1, D>(a[26]),
          tv<I, 1, D>(a[27]),
          tv<I, 2, D>(a[28]),
          dTdV,
          dV.view);
      return cast_to_real<Real>(dV.tensor);
    }
    case OP_GENBONDED: {
      using namespace score::genbonded::potentials;
      auto dV = make_buf<R3, 2, D>(opts, {1, n_atoms}, true);
      genbonded_pose_backward<KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          first_rot_for_block,
          first_rot_block_type,
          tv<Vec<I, 2>, 3, D>(a[11]),
          tv<Vec<I, 3>, 3, D>(a[12]),
          tv<Vec<I, 5>, 1, D>(a[13]),
          tv<I, 1, D>(a[14]),
          tv<Vec<Real, 5>, 1, D>(a[15]),
          tv<Vec<I, GB_MAX_HIER_DEPTH>, 2, D>(a[16]),
          tv<I, 2, D>(a[17]),
          tv<I, 3, D>(a[18]),
          tv<I, 2, D>(a[19]),
          tv<I, 2, D>(a[20]),
          tv<I, 1, D>(a[21]),
          tv<Vec<I, 6>, 1, D>(a[22]),
          tv<Vec<Real, 5>, 1, D>(a[23]),
          tv<Vec<I, 5>, 1, D>(a[24]),
          tv<Vec<Real, 5>, 1, D>(a[25]),
          tv<I, 2, D>(a[26]),
          dTdV,
          dV.view);
      return dV.tensor;
    }
    case OP_DUNBRACK: {
      using namespace score::dunbrack::potentials;
      auto block_dih_uaids = tv<UnresolvedAtomID<I>, 3, D>(a[32]);
      int64_t const max_n_dih = block_dih_uaids.size(1);
      bool const z = (D == Device::CPU);
      auto dV = make_buf<Vec<GradReal, 3>, 2, D>(opts, {3, n_atoms}, true);
      auto dih_inds = make_buf<Vec<I, 4>, 2, D>(opts, {n_rots, max_n_dih}, z);
      auto dih_vals = make_buf<Real, 2, D>(opts, {n_rots, max_n_dih}, z);
      auto dih_deriv = z ? TPack<CoordQuad, 2, D>::zeros({n_rots, max_n_dih})
                         : TPack<CoordQuad, 2, D>::empty({n_rots, max_n_dih});
      auto dterm = z ? TPack<CoordQuad, 2, D>::zeros({n_rots, 3})
                     : TPack<CoordQuad, 2, D>::empty({n_rots, 3});
      dunbrack_pose_backward<KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          first_rot_for_block,
          first_rot_block_type,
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
          block_dih_uaids,
          tv<I, 1, D>(a[33]),
          tv<I, 1, D>(a[34]),
          tv<I, 1, D>(a[35]),
          tv<I, 1, D>(a[36]),
          tv<I, 1, D>(a[37]),
          tv<I, 1, D>(a[38]),
          tv<I, 1, D>(a[39]),
          tv<I, 1, D>(a[40]),
          tv<I, 1, D>(a[41]),
          tv<I, 1, D>(a[42]),
          tv<I, 2, D>(a[43]),
          dTdV,
          dV.view,
          dih_inds.view,
          dih_vals.view,
          dih_deriv.view,
          dterm.view);
      return cast_to_real<Real>(dV.tensor);
    }
    case OP_DISULFIDE: {
      using namespace score::disulfide::potentials;
      auto dV = make_buf<R3, 2, D>(opts, {1, n_atoms}, true);
      disulfide_pose_backward<KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          first_rot_for_block,
          first_rot_block_type,
          tv<Vec<I, 2>, 3, D>(a[12]),
          tv<bool, 2, D>(a[13]),
          tv<I, 3, D>(a[14]),
          tv<DisulfideGlobalParams<Real>, 1, D>(a[15]),
          dTdV,
          dV.view);
      return dV.tensor;
    }
    case OP_METAL: {
      using namespace score::metal::potentials;
      auto dV = make_buf<R3, 2, D>(opts, {1, n_atoms}, true);
      metal_coordination_pose_backward<KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          first_rot_for_block,
          first_rot_block_type,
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
          tv<MetalBridgeParams<Real>, 1, D>(a[21]),
          tv<I, 2, D>(a[22]),
          dTdV,
          dV.view);
      return dV.tensor;
    }
    default:
      TORCH_CHECK(false, "unknown exact pose backward op_id");
  }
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
  std::vector<Tensor> a(args_in.size());
  for (size_t i = 0; i < args_in.size(); ++i) a[i] = ensure_contig(args_in[i]);

  auto opts = coords_c.options();
  auto rot_coords = tv<R3, 1, D>(coords_c);
  auto rot_coord_offset = tv<I, 1, D>(a[0]);
  auto first_rot_for_block = tv<I, 2, D>(a[2]);
  auto first_rot_block_type = tv<I, 2, D>(a[3]);
  auto block_ind_for_rot = tv<I, 1, D>(a[4]);
  auto pose_ind_for_rot = tv<I, 1, D>(a[5]);
  auto block_type_ind_for_rot = tv<I, 1, D>(a[6]);
  auto n_rots_for_block = tv<I, 2, D>(a[9]);
  int64_t const n_atoms = rot_coords.size(0);
  int64_t const n_rots = rot_coord_offset.size(0);
  int64_t const n_poses = first_rot_for_block.size(0);
  int64_t const max_n_blocks = first_rot_for_block.size(1);
  ContextManager mgr;

  switch (op_id) {
    case OP_BB_TORSION: {
      // a[11] = lockstep_group_for_block, a[12..24] = bb term tensors
      using namespace score::backbone_torsion::potentials;
      auto lockstep = tv<I, 2, D>(a[11]);
      auto btype = tv<I, 2, D>(a[12]);
      auto conns = tv<Vec<I, 2>, 3, D>(a[13]);
      auto upper = tv<I, 1, D>(a[18]);
      auto counts =
          make_buf<int64_t, 2, D>(opts, {n_poses, max_n_blocks}, true);
      int const cells = score::common::checked_dispatch_product(
          n_poses, max_n_blocks, "backbone-torsion count dispatch");
      backbone_rotamer_count_native<KernelOps, D, Real, I>(
          mgr, n_rots_for_block, btype, conns, upper, counts.view, lockstep);
      auto offsets =
          make_buf<int64_t, 2, D>(opts, {n_poses, max_n_blocks}, true);
      int64_t const total64 = KernelOps<D>::template scan_and_return_total<
          portable::scan_type::exclusive>(
          mgr,
          counts.view.data(),
          offsets.view.data(),
          cells,
          portable::plus_t<int64_t>());
      int const total = score::common::checked_dispatch_size(
          total64, "backbone-torsion output dispatch");
      auto blk_for_disp = make_buf<I, 1, D>(opts, {total}, false);
      if (total > 0)
        KernelOps<D>::load_balance_into(
            mgr, total, offsets.view.data(), cells, blk_for_disp.view.data());
      auto disp = make_buf<I, 2, D>(opts, {3, total}, true);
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
      auto V = make_buf<Real, 2, D>(opts, {2, n_V}, !topology_only);
      bool const acc = !topology_only && !output_block_pair;
      auto dV =
          make_buf<Vec<GradReal, 3>, 2, D>(opts, {2, acc ? n_atoms : 0}, acc);
      if (!topology_only) {
        backbone_rotamer_score_native<false, KernelOps, D, Real, I>(
            mgr,
            rot_coords,
            rot_coord_offset,
            first_rot_for_block,
            first_rot_block_type,
            block_ind_for_rot,
            block_type_ind_for_rot,
            conns,
            tv<I, 3, D>(a[14]),
            tv<I, 2, D>(a[15]),
            tv<I, 2, D>(a[16]),
            upper,
            tv<I, 1, D>(a[19]),
            tv<UnresolvedAtomID<I>, 2, D>(a[20]),
            tv<Real, 3, D>(a[21]),
            tv<RamaTableParams<Real>, 1, D>(a[22]),
            tv<Real, 4, D>(a[23]),
            tv<RamaTableParams<Real>, 1, D>(a[24]),
            disp.view,
            V.view,
            dV.view,
            {},
            output_block_pair,
            acc,
            lockstep);
      }
      return {V.tensor, cast_to_real<Real>(dV.tensor), disp.tensor};
    }
    case OP_CARTBONDED:
    case OP_GENBONDED: {
      // a[11] = lockstep_group_for_block, a[12] = conns, ...
      auto lockstep = tv<I, 2, D>(a[11]);
      auto conns = tv<Vec<I, 2>, 3, D>(a[12]);
      size_t const base_n = (op_id == OP_CARTBONDED) ? 29 : 27;
      bool const precomp = (a.size() == base_n + 2);
      DevBuf<int64_t, 1, D> offsets{};
      DevBuf<I, 1, D> rotconn{};
      DevBuf<I, 2, D> disp{};
      int total = 0;
      if (precomp) {
        rotconn = {a[base_n], tv<I, 1, D>(a[base_n])};
        disp = {a[base_n + 1], tv<I, 2, D>(a[base_n + 1])};
        total = score::common::checked_dispatch_size(
            disp.view.size(1), "bonded rotamer output dispatch");
      } else {
        int const max_n_conns = int(conns.size(2));
        int const max_intxns = score::common::checked_dispatch_product(
            n_rots, max_n_conns + 1, "bonded rotamer count dispatch");
        auto counts = make_buf<int64_t, 1, D>(opts, {max_intxns}, true);
        offsets = make_buf<int64_t, 1, D>(opts, {max_intxns}, true);
        if (op_id == OP_CARTBONDED) {
          score::common::connected_rotamer_count_native<KernelOps, D, Real, I>(
              mgr,
              block_ind_for_rot,
              pose_ind_for_rot,
              block_type_ind_for_rot,
              n_rots_for_block,
              lockstep,
              conns,
              counts.view);
        } else {
          score::genbonded::potentials::
              genbonded_rotamer_count_native<KernelOps, D, Real, I>(
                  mgr,
                  block_ind_for_rot,
                  pose_ind_for_rot,
                  block_type_ind_for_rot,
                  n_rots_for_block,
                  lockstep,
                  conns,
                  counts.view);
        }
        int64_t const total64 = KernelOps<D>::template scan_and_return_total<
            portable::scan_type::exclusive>(
            mgr,
            counts.view.data(),
            offsets.view.data(),
            max_intxns,
            portable::plus_t<int64_t>());
        total = score::common::checked_dispatch_size(
            total64, "bonded rotamer output dispatch");
        rotconn = make_buf<I, 1, D>(opts, {total}, false);
        if (total > 0)
          KernelOps<D>::load_balance_into(
              mgr, total, offsets.view.data(), max_intxns, rotconn.view.data());
        disp = make_buf<I, 2, D>(opts, {3, total}, true);
        if (op_id == OP_CARTBONDED) {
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
        } else {
          score::genbonded::potentials::
              genbonded_rotamer_fill_native<KernelOps, D, Real, I>(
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
      }
      int64_t const ch = (op_id == OP_CARTBONDED) ? 5 : 1;
      int64_t const n_V =
          topology_only ? 0 : (output_block_pair ? total : n_poses);
      auto V = make_buf<Real, 2, D>(opts, {ch, n_V}, !topology_only);
      bool const acc = !topology_only && compute_derivs && !output_block_pair;
      auto dV = make_buf<R3, 2, D>(opts, {ch, acc ? n_atoms : 0}, acc);
      if (!topology_only) {
        if (op_id == OP_CARTBONDED) {
          score::cartbonded::potentials::
              cartbonded_rotamer_score_native<false, KernelOps, D, Real, I>(
                  mgr,
                  rot_coords,
                  rot_coord_offset,
                  block_ind_for_rot,
                  pose_ind_for_rot,
                  block_type_ind_for_rot,
                  conns,
                  tv<Vec<I, 3>, 3, D>(a[13]),
                  tv<I, 2, D>(a[14]),
                  tv<I, 2, D>(a[15]),
                  tv<I, 2, D>(a[16]),
                  tv<I, 1, D>(a[17]),
                  tv<I, 2, D>(a[18]),
                  tv<Vec<I, 5>, 1, D>(a[19]),
                  tv<Vec<I, 2>, 1, D>(a[20]),
                  tv<Vec<I, 5>, 1, D>(a[21]),
                  tv<Vec<I, 5>, 1, D>(a[22]),
                  tv<Vec<Real, 7>, 1, D>(a[23]),
                  tv<Vec<I, 4>, 1, D>(a[24]),
                  tv<I, 1, D>(a[25]),
                  tv<I, 1, D>(a[28]),
                  rotconn.view,
                  disp.view,
                  V.view,
                  dV.view,
                  {},
                  output_block_pair,
                  acc);
        } else {
          score::genbonded::potentials::
              genbonded_rotamer_score_native<false, KernelOps, D, Real, I>(
                  mgr,
                  rot_coords,
                  rot_coord_offset,
                  block_ind_for_rot,
                  pose_ind_for_rot,
                  block_type_ind_for_rot,
                  conns,
                  tv<Vec<I, 3>, 3, D>(a[13]),
                  tv<Vec<I, 5>, 1, D>(a[14]),
                  tv<I, 1, D>(a[15]),
                  tv<Vec<Real, 5>, 1, D>(a[16]),
                  tv<Vec<I, score::genbonded::potentials::GB_MAX_HIER_DEPTH>,
                     2,
                     D>(a[17]),
                  tv<I, 2, D>(a[18]),
                  tv<I, 3, D>(a[19]),
                  tv<I, 2, D>(a[20]),
                  tv<I, 2, D>(a[21]),
                  tv<I, 1, D>(a[22]),
                  tv<Vec<I, 6>, 1, D>(a[23]),
                  tv<Vec<Real, 5>, 1, D>(a[24]),
                  tv<Vec<I, 5>, 1, D>(a[25]),
                  tv<Vec<Real, 5>, 1, D>(a[26]),
                  rotconn.view,
                  disp.view,
                  V.view,
                  dV.view,
                  {},
                  output_block_pair,
                  acc);
        }
      }
      return {V.tensor, dV.tensor, disp.tensor, offsets.tensor, rotconn.tensor};
    }
    case OP_DUNBRACK: {
      using namespace score::dunbrack::potentials;
      auto block_dih_uaids = tv<UnresolvedAtomID<I>, 3, D>(a[32]);
      int64_t const max_n_dih = block_dih_uaids.size(1);
      int64_t const n_V = output_block_pair ? n_rots : n_poses;
      auto V = make_buf<Real, 2, D>(opts, {3, n_V}, true);
      auto disp = make_buf<I, 2, D>(opts, {3, n_V}, true);
      bool const acc = compute_derivs && !output_block_pair;
      auto dV =
          make_buf<Vec<GradReal, 3>, 2, D>(opts, {3, acc ? n_atoms : 0}, acc);
      int64_t const n_dr = acc ? n_rots : 0;
      auto dih_inds =
          make_buf<Vec<I, 4>, 2, D>(opts, {n_rots, max_n_dih}, false);
      auto dih_vals = make_buf<Real, 2, D>(opts, {n_rots, max_n_dih}, false);
      auto dih_deriv = TPack<CoordQuad, 2, D>::empty({n_dr, max_n_dih});
      auto dterm = TPack<CoordQuad, 2, D>::empty({n_dr, 3});
      dunbrack_pose_forward<KernelOps, D, Real, I, int64_t, 2>(
          mgr,
          rot_coords,
          rot_coord_offset,
          first_rot_for_block,
          first_rot_block_type,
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
          block_dih_uaids,
          tv<I, 1, D>(a[33]),
          tv<I, 1, D>(a[34]),
          tv<I, 1, D>(a[35]),
          tv<I, 1, D>(a[36]),
          tv<I, 1, D>(a[37]),
          tv<I, 1, D>(a[38]),
          tv<I, 1, D>(a[39]),
          tv<I, 1, D>(a[40]),
          tv<I, 1, D>(a[41]),
          tv<I, 1, D>(a[42]),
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
      return {V.tensor, cast_to_real<Real>(dV.tensor), disp.tensor};
    }
    case OP_DISULFIDE: {
      using namespace score::disulfide::potentials;
      auto conns = tv<Vec<I, 2>, 3, D>(a[12]);
      auto dconns = tv<bool, 2, D>(a[13]);
      auto counts = make_buf<int64_t, 1, D>(opts, {n_rots}, true);
      disulfide_rotamer_count_native<KernelOps, D, Real, I>(
          mgr,
          block_ind_for_rot,
          pose_ind_for_rot,
          block_type_ind_for_rot,
          n_rots_for_block,
          conns,
          dconns,
          counts.view);
      int64_t const max64 = KernelOps<D>::reduce(
          mgr, counts.view.data(), int(n_rots), portable::maximum_t<int64_t>());
      int const max_e =
          score::common::checked_dispatch_size(max64, "disulfide per-rot");
      int const cand = score::common::checked_dispatch_product(
          n_rots, max_e, "disulfide cand");
      auto offsets = make_buf<int64_t, 1, D>(opts, {n_rots}, true);
      int64_t const total64 = KernelOps<D>::template scan_and_return_total<
          portable::scan_type::exclusive>(
          mgr,
          counts.view.data(),
          offsets.view.data(),
          int(n_rots),
          portable::plus_t<int64_t>());
      int const total =
          score::common::checked_dispatch_size(total64, "disulfide out");
      auto disp = make_buf<I, 2, D>(opts, {3, total}, true);
      auto cdisp = make_buf<I, 2, D>(opts, {2, total}, true);
      auto V = make_buf<Real, 2, D>(
          opts, {1, output_block_pair ? total : n_poses}, true);
      auto dV = make_buf<R3, 2, D>(opts, {1, n_atoms}, true);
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
      auto conns = tv<Vec<I, 2>, 3, D>(a[11]);
      auto ca = tv<I, 2, D>(a[12]), cm = tv<I, 2, D>(a[13]),
           cv = tv<I, 2, D>(a[14]), ck = tv<I, 2, D>(a[15]);
      auto sp = tv<MetalSiteParams<Real>, 3, D>(a[16]);
      auto fa = tv<Vec<I, 2>, 2, D>(a[17]);
      auto fp = tv<MetalFanParams<Real>, 2, D>(a[18]);
      auto bim = tv<I, 3, D>(a[19]);
      auto bid = tv<Real, 3, D>(a[20]);
      auto bp = tv<MetalBridgeParams<Real>, 1, D>(a[21]);
      auto counts = make_buf<int64_t, 1, D>(opts, {n_rots}, true);
      metal_rotamer_count_native<KernelOps, D, Real, I>(
          mgr,
          first_rot_block_type,
          block_ind_for_rot,
          pose_ind_for_rot,
          block_type_ind_for_rot,
          n_rots_for_block,
          conns,
          ca,
          cm,
          cv,
          ck,
          sp,
          fa,
          bim,
          bid,
          counts.view);
      int64_t const max64 = KernelOps<D>::reduce(
          mgr, counts.view.data(), int(n_rots), portable::maximum_t<int64_t>());
      int const max_e =
          score::common::checked_dispatch_size(max64, "metal per-rot");
      int const cand =
          score::common::checked_dispatch_product(n_rots, max_e, "metal cand");
      auto offsets = make_buf<int64_t, 1, D>(opts, {n_rots}, true);
      int64_t const total64 = KernelOps<D>::template scan_and_return_total<
          portable::scan_type::exclusive>(
          mgr,
          counts.view.data(),
          offsets.view.data(),
          int(n_rots),
          portable::plus_t<int64_t>());
      int const total =
          score::common::checked_dispatch_size(total64, "metal out");
      auto disp = make_buf<I, 2, D>(opts, {3, total}, true);
      auto tdisp = make_buf<I, 2, D>(opts, {3, total}, true);
      auto V = make_buf<Real, 2, D>(
          opts, {1, output_block_pair ? total : n_poses}, true);
      auto dV = make_buf<R3, 2, D>(opts, {1, n_atoms}, compute_derivs);
      metal_rotamer_fill_native<KernelOps, D, Real, I>(
          mgr,
          first_rot_for_block,
          first_rot_block_type,
          block_ind_for_rot,
          pose_ind_for_rot,
          block_type_ind_for_rot,
          n_rots_for_block,
          conns,
          ca,
          cm,
          cv,
          ck,
          sp,
          fa,
          bim,
          bid,
          counts.view,
          offsets.view,
          disp.view,
          tdisp.view,
          max_e,
          cand);
      metal_rotamer_score_native<false, KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          first_rot_block_type,
          block_ind_for_rot,
          pose_ind_for_rot,
          block_type_ind_for_rot,
          conns,
          ca,
          cm,
          cv,
          ck,
          sp,
          fa,
          fp,
          bim,
          bid,
          bp,
          disp.view,
          tdisp.view,
          compute_derivs,
          output_block_pair,
          V.view,
          dV.view,
          {});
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

  Tensor coords_c = ensure_contig(coords_in);
  Tensor dTdV_c = ensure_contig(dTdV_in);
  std::vector<Tensor> a(args_in.size()), x(aux_in.size());
  for (size_t i = 0; i < args_in.size(); ++i) a[i] = ensure_contig(args_in[i]);
  for (size_t i = 0; i < aux_in.size(); ++i) x[i] = ensure_contig(aux_in[i]);

  auto opts = coords_c.options();
  auto rot_coords = tv<R3, 1, D>(coords_c);
  auto rot_coord_offset = tv<I, 1, D>(a[0]);
  auto first_rot_for_block = tv<I, 2, D>(a[2]);
  auto first_rot_block_type = tv<I, 2, D>(a[3]);
  auto block_ind_for_rot = tv<I, 1, D>(a[4]);
  auto pose_ind_for_rot = tv<I, 1, D>(a[5]);
  auto block_type_ind_for_rot = tv<I, 1, D>(a[6]);
  auto dTdV = tv<Real, 2, D>(dTdV_c);
  int64_t const n_atoms = rot_coords.size(0);
  int64_t const n_rots = rot_coord_offset.size(0);
  ContextManager mgr;

  switch (op_id) {
    case OP_BB_TORSION: {
      using namespace score::backbone_torsion::potentials;
      auto dV = make_buf<Vec<GradReal, 3>, 2, D>(opts, {2, n_atoms}, true);
      backbone_rotamer_score_native<true, KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          first_rot_for_block,
          first_rot_block_type,
          block_ind_for_rot,
          block_type_ind_for_rot,
          tv<Vec<I, 2>, 3, D>(a[13]),
          tv<I, 3, D>(a[14]),
          tv<I, 2, D>(a[15]),
          tv<I, 2, D>(a[16]),
          tv<I, 1, D>(a[18]),
          tv<I, 1, D>(a[19]),
          tv<UnresolvedAtomID<I>, 2, D>(a[20]),
          tv<Real, 3, D>(a[21]),
          tv<RamaTableParams<Real>, 1, D>(a[22]),
          tv<Real, 4, D>(a[23]),
          tv<RamaTableParams<Real>, 1, D>(a[24]),
          tv<I, 2, D>(x[0]),
          {},
          dV.view,
          dTdV,
          true,
          true,
          tv<I, 2, D>(a[11]));
      return cast_to_real<Real>(dV.tensor);
    }
    case OP_CARTBONDED: {
      using namespace score::cartbonded::potentials;
      auto dV = make_buf<R3, 2, D>(opts, {5, n_atoms}, true);
      cartbonded_rotamer_score_native<true, KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          block_ind_for_rot,
          pose_ind_for_rot,
          block_type_ind_for_rot,
          tv<Vec<I, 2>, 3, D>(a[12]),
          tv<Vec<I, 3>, 3, D>(a[13]),
          tv<I, 2, D>(a[14]),
          tv<I, 2, D>(a[15]),
          tv<I, 2, D>(a[16]),
          tv<I, 1, D>(a[17]),
          tv<I, 2, D>(a[18]),
          tv<Vec<I, 5>, 1, D>(a[19]),
          tv<Vec<I, 2>, 1, D>(a[20]),
          tv<Vec<I, 5>, 1, D>(a[21]),
          tv<Vec<I, 5>, 1, D>(a[22]),
          tv<Vec<Real, 7>, 1, D>(a[23]),
          tv<Vec<I, 4>, 1, D>(a[24]),
          tv<I, 1, D>(a[25]),
          tv<I, 1, D>(a[28]),
          tv<I, 1, D>(x[2]),
          tv<I, 2, D>(x[0]),
          {},
          dV.view,
          dTdV,
          true,
          true);
      return dV.tensor;
    }
    case OP_GENBONDED: {
      using namespace score::genbonded::potentials;
      auto dV = make_buf<R3, 2, D>(opts, {1, n_atoms}, true);
      genbonded_rotamer_score_native<true, KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          block_ind_for_rot,
          pose_ind_for_rot,
          block_type_ind_for_rot,
          tv<Vec<I, 2>, 3, D>(a[12]),
          tv<Vec<I, 3>, 3, D>(a[13]),
          tv<Vec<I, 5>, 1, D>(a[14]),
          tv<I, 1, D>(a[15]),
          tv<Vec<Real, 5>, 1, D>(a[16]),
          tv<Vec<I, GB_MAX_HIER_DEPTH>, 2, D>(a[17]),
          tv<I, 2, D>(a[18]),
          tv<I, 3, D>(a[19]),
          tv<I, 2, D>(a[20]),
          tv<I, 2, D>(a[21]),
          tv<I, 1, D>(a[22]),
          tv<Vec<I, 6>, 1, D>(a[23]),
          tv<Vec<Real, 5>, 1, D>(a[24]),
          tv<Vec<I, 5>, 1, D>(a[25]),
          tv<Vec<Real, 5>, 1, D>(a[26]),
          tv<I, 1, D>(x[2]),
          tv<I, 2, D>(x[0]),
          {},
          dV.view,
          dTdV,
          true,
          true);
      return dV.tensor;
    }
    case OP_DUNBRACK: {
      using namespace score::dunbrack::potentials;
      auto block_dih_uaids = tv<UnresolvedAtomID<I>, 3, D>(a[32]);
      int64_t const max_n_dih = block_dih_uaids.size(1);
      auto dV = make_buf<Vec<GradReal, 3>, 2, D>(opts, {3, n_atoms}, true);
      auto dih_inds =
          make_buf<Vec<I, 4>, 2, D>(opts, {n_rots, max_n_dih}, true);
      auto dih_vals = make_buf<Real, 2, D>(opts, {n_rots, max_n_dih}, true);
      auto dih_deriv = TPack<CoordQuad, 2, D>::zeros({n_rots, max_n_dih});
      auto dterm = TPack<CoordQuad, 2, D>::zeros({n_rots, 3});
      dunbrack_pose_backward<KernelOps, D, Real, I, int64_t, 2>(
          mgr,
          rot_coords,
          rot_coord_offset,
          first_rot_for_block,
          first_rot_block_type,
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
          block_dih_uaids,
          tv<I, 1, D>(a[33]),
          tv<I, 1, D>(a[34]),
          tv<I, 1, D>(a[35]),
          tv<I, 1, D>(a[36]),
          tv<I, 1, D>(a[37]),
          tv<I, 1, D>(a[38]),
          tv<I, 1, D>(a[39]),
          tv<I, 1, D>(a[40]),
          tv<I, 1, D>(a[41]),
          tv<I, 1, D>(a[42]),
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
      return cast_to_real<Real>(dV.tensor);
    }
    case OP_DISULFIDE: {
      using namespace score::disulfide::potentials;
      auto dV = make_buf<R3, 2, D>(opts, {1, n_atoms}, true);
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
      using namespace score::metal::potentials;
      auto dV = make_buf<R3, 2, D>(opts, {1, n_atoms}, true);
      metal_rotamer_score_native<true, KernelOps, D, Real, I>(
          mgr,
          rot_coords,
          rot_coord_offset,
          first_rot_block_type,
          block_ind_for_rot,
          pose_ind_for_rot,
          block_type_ind_for_rot,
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
          tv<MetalBridgeParams<Real>, 1, D>(a[21]),
          {},
          tv<I, 2, D>(x[1]),
          true,
          true,
          {},
          dV.view,
          dTdV);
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
  std::vector<Tensor> a(args_in.size());
  for (size_t i = 0; i < args_in.size(); ++i) a[i] = ensure_contig(args_in[i]);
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
  std::vector<Tensor> a(args_in.size());
  for (size_t i = 0; i < args_in.size(); ++i) a[i] = ensure_contig(args_in[i]);
  auto opts = a[0].options();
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
  auto base = make_buf<int64_t, 1, D>(opts, {count}, false);
  auto prev = make_buf<int64_t, 1, D>(opts, {count}, false);
  auto is_na = make_buf<bool, 1, D>(opts, {count}, false);
  auto tors = make_buf<int64_t, 3, D>(opts, {count, ntor, 4}, false);
  auto aok = make_buf<bool, 3, D>(opts, {count, ntor, 4}, false);
  auto tok = make_buf<bool, 2, D>(opts, {count, ntor}, false);
  auto rings = make_buf<int64_t, 2, D>(opts, {count, nring}, false);
  auto rok = make_buf<bool, 2, D>(opts, {count, nring}, false);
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
  auto opts = coords.options();
  auto ang = make_buf<Real, 1, D>(opts, {n}, false);
  auto dang = make_buf<Vec<Real, 3>, 2, D>(opts, {n, 4}, false);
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
  std::vector<Tensor> a(args_in.size());
  for (size_t i = 0; i < args_in.size(); ++i) a[i] = ensure_contig(args_in[i]);
  auto opts = a[0].options();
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
    auto atoms = make_buf<Vec<Int, 4>, 1, D>(opts, {n}, false);
    auto srcs = make_buf<Int, 1, D>(opts, {n}, false);
    auto inds = make_buf<Vec<Int, 3>, 1, D>(opts, {n}, false);
    constraint_candidate_fill_native<KernelOps, D, Int, Int>(
        mgr, ctx, false, {}, {}, srcs.view, atoms.view, inds.view);
    return {atoms.tensor, srcs.tensor, inds.tensor};
  }
  int const gens =
      score::common::checked_dispatch_product(n, 2, "constraint gens");
  auto counts = make_buf<int64_t, 1, D>(opts, {gens}, false);
  auto offsets = make_buf<int64_t, 1, D>(opts, {gens}, true);
  int total = 0;
  if (gens) {
    constraint_candidate_count_native<KernelOps, D>(mgr, ctx, counts.view);
    int64_t const sz = KernelOps<D>::template scan_and_return_total<
        portable::scan_type::exclusive>(
        mgr,
        counts.view.data(),
        offsets.view.data(),
        gens,
        portable::plus_t<int64_t>());
    total =
        score::common::checked_dispatch_size(sz, "expanded constraint rows");
  }
  auto owners = make_buf<Int, 1, D>(opts, {total}, false);
  if (total > 0)
    KernelOps<D>::load_balance_into(
        mgr, total, offsets.view.data(), gens, owners.view.data());
  auto atoms = make_buf<Vec<Int, 4>, 1, D>(opts, {total}, false);
  auto srcs = make_buf<Int, 1, D>(opts, {total}, false);
  auto inds = make_buf<Vec<int64_t, 3>, 1, D>(opts, {total}, false);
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
  std::vector<Tensor> a(args_in.size());
  for (size_t i = 0; i < args_in.size(); ++i) a[i] = ensure_contig(args_in[i]);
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
  std::vector<Tensor> a(args_in.size());
  for (size_t i = 0; i < args_in.size(); ++i) a[i] = ensure_contig(args_in[i]);
  // Forward: [orig_coords, a1..a12]; Backward: [orig_coords, a1..a12, dE_dnew]
  Tensor ref_t = a[0];
  Tensor out = backward ? tmol::native::zeros(ref_t.sizes(), ref_t.options())
                        : tmol::native::empty(ref_t.sizes(), ref_t.options());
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
  auto his_taut =
      make_buf<int64_t, 2, D>(a0.options(), {n_poses, max_n_blocks}, true);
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
  auto opts = a[0].options();
  int64_t const n0 = a[0].size(0), n1 = a[0].size(1);
  int64_t const d0 = a[10].size(0), d1 = a[10].size(1);
  auto out = make_buf<Vec<Real, 3>, 2, D>(opts, {n0, n1}, false);
  auto gd = make_buf<Real, 2, D>(opts, {mode ? d0 : 0, mode ? d1 : 0}, false);
  auto gw = make_buf<Vec<Real, 3>, 2, D>(
      opts, {mode == 2 ? n0 : 0, mode == 2 ? n1 : 0}, false);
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
  auto out = make_buf<bool, 3, D>(
      a[0].options(), {a[2].size(0), a[2].size(1), a[2].size(2)}, false);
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
  std::vector<Tensor> a(args_in.size());
  for (size_t i = 0; i < args_in.size(); ++i) a[i] = ensure_contig(args_in[i]);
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
  std::vector<Tensor> a(args_in.size());
  for (size_t i = 0; i < args_in.size(); ++i) a[i] = ensure_contig(args_in[i]);
  auto opts = a[0].options();
  ContextManager mgr;
  if (op == 0) {
    int n = score::common::checked_dispatch_size(i0, "conformer row indices");
    auto out = make_buf<int64_t, 2, D>(opts, {2, n}, false);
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
    auto out = make_buf<int64_t, 2, D>(opts, {2, n}, false);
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
    auto out = make_buf<int64_t, 2, D>(opts, {2, n}, false);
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
    auto out = make_buf<int64_t, 2, D>(opts, {2, n}, false);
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
    auto out = make_buf<int64_t, 2, D>(opts, {5, n}, false);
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
    auto ropts = a[1].options();
    auto gc = make_buf<Real, 2, D>(ropts, {a[1].size(0), 3}, true);
    auto gw = make_buf<Real, 2, D>(ropts, {flag ? a[2].size(0) : 0, 9}, true);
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
  std::vector<Tensor> a(args_in.size());
  for (size_t i = 0; i < args_in.size(); ++i) a[i] = ensure_contig(args_in[i]);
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
  TORCH_CHECK(
      gens.device().is_cpu()
          && gens.scalar_type() == tmol::native::ScalarType::Int,
      "kinematic gens must be a CPU int32 tensor");
  int64_t const count = dofs.size(0);
  auto opts = dofs.options();
  auto xyz = tmol::native::empty({count, 3}, opts);
  auto hts = tmol::native::empty({count, 4, 4}, opts);
  auto hts_flat = hts.reshape({count, 16});
  auto g_ptr = gens.const_data_ptr<int32_t>();
  size_t g_len = size_t(gens.numel());
  uint64_t ws_bytes = kernels::kinematic_workspace_bytes<D>(
      count, g_ptr, int64_t(g_len / 2), sizeof(Real) == 4 ? 32 : 64, 0);
  TORCH_CHECK(ws_bytes != UINT64_MAX, "invalid kinematic forward workspace");
  auto ws_raw = tmol::native::empty(
      {int64_t(ws_bytes + 64)}, opts.dtype(tmol::native::ScalarType::Byte));
  uintptr_t raw = reinterpret_cast<uintptr_t>(ws_raw.data_ptr());
  void* aligned = reinterpret_cast<void*>((raw + 63) & ~uintptr_t(63));
  TensorRef ws_r{aligned, {int64_t(ws_bytes)}, 1, DType::U8};
  std::array<TensorRef, 4> in_r = {
      to_ref(dofs), to_ref(kintree), to_ref(nodes), to_ref(scans)};
  std::array<TensorRef, 2> out_r = {to_ref(hts_flat), ws_r};
  kernels::execute_kinematic_scan<D, Real, false>(
      TensorSpan{in_r.data(), 4},
      to_ref(xyz),
      TensorSpan{out_r.data(), 2},
      g_ptr,
      g_len);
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
  TORCH_CHECK(
      gens.device().is_cpu()
          && gens.scalar_type() == tmol::native::ScalarType::Int,
      "kinematic gens must be a CPU int32 tensor");
  int64_t const count = dVdx.size(0);
  auto opts = dofs.options();
  auto ddofs = tmol::native::empty({count, 9}, opts);
  auto hts_flat = hts.reshape({count, 16});
  auto g_ptr = gens.const_data_ptr<int32_t>();
  size_t g_len = size_t(gens.numel());
  uint64_t ws_bytes = kernels::kinematic_workspace_bytes<D>(
      count, g_ptr, int64_t(g_len / 2), sizeof(Real) == 4 ? 32 : 64, 1);
  TORCH_CHECK(ws_bytes != UINT64_MAX, "invalid kinematic deriv workspace");
  auto ws_raw = tmol::native::empty(
      {int64_t(ws_bytes + 64)}, opts.dtype(tmol::native::ScalarType::Byte));
  uintptr_t raw = reinterpret_cast<uintptr_t>(ws_raw.data_ptr());
  void* aligned = reinterpret_cast<void*>((raw + 63) & ~uintptr_t(63));
  TensorRef ws_r{aligned, {int64_t(ws_bytes)}, 1, DType::U8};
  std::array<TensorRef, 6> in_r = {
      to_ref(dVdx),
      to_ref(hts_flat),
      to_ref(dofs),
      to_ref(kintree),
      to_ref(nodes),
      to_ref(scans)};
  kernels::execute_kinematic_scan<D, Real, true>(
      TensorSpan{in_r.data(), 6},
      to_ref(ddofs),
      TensorSpan{&ws_r, 1},
      g_ptr,
      g_len);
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
  std::vector<Tensor> a(args_in.size());
  for (size_t i = 0; i < args_in.size(); ++i) a[i] = ensure_contig(args_in[i]);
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
  using Ops = score::common::DeviceOperations<D>;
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
  int const max_n_blocks = int(n_rots_for_block.size(1));
  int const n_entries = score::common::checked_dispatch_size(
      sparse_inds.size(1), "interaction-graph construction");
  int64_t const n_unique =
      n_unique_entries < 0 ? int64_t(n_entries) : n_unique_entries;
  int const n_cells = score::common::checked_dispatch_product(
      n_poses, max_n_blocks, "interaction-graph block dispatch");
  LAUNCH_BOX_32;

  bool const static_ret = (!bump_check && a.size() == 21);
  Tensor max_bc_out, n_mb_out, n_bc_pose_out, bc_off_pose_out, n_bc_mb_out,
      bc_off_mb_out, mb_for_rot_out, fixed_out, n2o_out;
  TPack<int64_t, 1, D> keep_rot_tp, o2n_tp, n2o_tp, b2m_tp;
  TPack<int64_t, 2, D> keep_blk_tp, fixed_tp;
  TPack<Int, 1, D> mbo_tp, n_mb_pose_tp, n_bc_pose_tp, bc_off_pose_tp,
      mb_for_rot_tp;
  TPack<Int, 2, D> n_bc_mb_tp, bc_off_mb_tp;
  TView<int64_t, 1, D> keep_rot, o2n;
  TView<int64_t, 2, D> keep_blk, fixed;
  TView<Int, 2, D> n_bc_mb, bc_off_mb;
  TView<Int, 1, D> mb_for_rot;
  int max_mb = 0;
  int64_t n_kept = 0;

  if (static_ret) {
    max_bc_out = a[9];
    n_mb_out = a[10];
    n_bc_pose_out = a[11];
    bc_off_pose_out = a[12];
    n_bc_mb_out = a[13];
    bc_off_mb_out = a[14];
    mb_for_rot_out = a[15];
    fixed_out = a[16];
    n2o_out = a[17];
    n_bc_mb = TCAST(a[13]);
    bc_off_mb = TCAST(a[14]);
    mb_for_rot = TCAST(a[15]);
    fixed = TCAST(a[16]);
    o2n = TCAST(a[18]);
    keep_rot = TCAST(a[19]);
    keep_blk = TCAST(a[20]);
    max_mb = int(n_bc_mb.size(1));
    n_kept = mb_for_rot.size(0);
  } else {
    keep_rot_tp = TPack<int64_t, 1, D>::full({n_rotamers}, bump_check ? 0 : 1);
    keep_rot = keep_rot_tp.view;
    keep_blk_tp = TPack<int64_t, 2, D>::zeros({n_poses, max_n_blocks});
    keep_blk = keep_blk_tp.view;
    fixed_tp = TPack<int64_t, 2, D>::full({n_poses, max_n_blocks}, -1);
    fixed = fixed_tp.view;
    if (bump_check) {
      auto bounds = prepare_ig_bump_bounds<
          score::common::DeviceOperations,
          D,
          Real,
          Int,
          TPack>(
          mgr,
          chunk_size,
          n_rots_for_block,
          rot_offset_for_block,
          pose_for_rot,
          block_ind_for_rot,
          sparse_inds,
          sparse_energies,
          n_unique);
      launch_ig_keep_rotamers<score::common::DeviceOperations, D>(
          mgr,
          pose_for_rot,
          block_ind_for_rot,
          std::get<0>(bounds).view,
          std::get<1>(bounds).view,
          keep_rot);
    }
    launch_ig_keep_blocks<score::common::DeviceOperations, D>(
        mgr, n_rots_for_block, rot_offset_for_block, keep_rot, keep_blk, fixed);

    o2n_tp = TPack<int64_t, 1, D>::zeros({n_rotamers});
    o2n = o2n_tp.view;
    n_kept = Ops::template scan_and_return_total<
        tmol::portable::scan_type::exclusive>(
        mgr,
        keep_rot.data(),
        o2n.data(),
        n_rotamers,
        tmol::portable::plus_t<int64_t>());
    n2o_tp = TPack<int64_t, 1, D>::zeros({n_kept});
    launch_ig_invert_rotamers<score::common::DeviceOperations, D>(
        mgr, keep_rot, o2n, n2o_tp.view);

    b2m_tp = TPack<int64_t, 1, D>::zeros({n_cells});
    auto b2m = b2m_tp.view;
    int const n_molten = score::common::checked_dispatch_size(
        Ops::template scan_and_return_total<
            tmol::portable::scan_type::exclusive>(
            mgr,
            keep_blk.data(),
            b2m.data(),
            n_cells,
            tmol::portable::plus_t<int64_t>()),
        "interaction-graph molten-block dispatch");
    auto m2b_tp = TPack<int64_t, 1, D>::zeros({n_molten});
    launch_ig_invert_blocks<score::common::DeviceOperations, D>(
        mgr, keep_blk, b2m, m2b_tp.view);

    mbo_tp = TPack<Int, 1, D>::zeros({n_poses});
    auto mbo = mbo_tp.view;
    launch_ig_pose_block_offsets<score::common::DeviceOperations, D>(
        mgr, keep_blk, b2m, mbo);
    n_mb_pose_tp = TPack<Int, 1, D>::zeros({n_poses});
    launch_ig_pose_block_counts<score::common::DeviceOperations, D>(
        mgr, mbo, n_mb_pose_tp.view, n_molten);
    max_mb = int(Ops::reduce(
        mgr,
        n_mb_pose_tp.view.data(),
        n_poses,
        tmol::portable::maximum_t<Int>()));

    n_bc_pose_tp = TPack<Int, 1, D>::zeros({n_poses});
    bc_off_pose_tp = TPack<Int, 1, D>::zeros({n_poses});
    n_bc_mb_tp = TPack<Int, 2, D>::zeros({n_poses, max_mb});
    bc_off_mb_tp = TPack<Int, 2, D>::zeros({n_poses, max_mb});
    mb_for_rot_tp = TPack<Int, 1, D>::zeros({n_kept});
    n_bc_mb = n_bc_mb_tp.view;
    bc_off_mb = bc_off_mb_tp.view;
    mb_for_rot = mb_for_rot_tp.view;

    launch_ig_pose_rotamer_offsets<score::common::DeviceOperations, D>(
        mgr, rot_offset_for_pose, o2n, bc_off_pose_tp.view, n_kept);
    launch_ig_pose_rotamer_counts<score::common::DeviceOperations, D>(
        mgr, bc_off_pose_tp.view, n_bc_pose_tp.view, n_kept);
    int const max_bc_pose = int(Ops::reduce(
        mgr,
        n_bc_pose_tp.view.data(),
        n_poses,
        tmol::portable::maximum_t<Int>()));
    max_bc_out =
        TPack<int64_t, 1, Device::CPU>::full({1}, int64_t(max_bc_pose)).tensor;

    launch_ig_block_rotamer_offsets<score::common::DeviceOperations, D>(
        mgr, m2b_tp.view, mbo, rot_offset_for_block, o2n, bc_off_mb);
    launch_ig_block_rotamer_counts<score::common::DeviceOperations, D>(
        mgr,
        m2b_tp.view,
        mbo,
        n_mb_pose_tp.view,
        bc_off_mb,
        bc_off_pose_tp.view,
        n_bc_mb,
        max_n_blocks,
        n_kept);
    launch_ig_rotamer_blocks<score::common::DeviceOperations, D>(
        mgr,
        n2o_tp.view,
        block_ind_for_rot,
        pose_for_rot,
        b2m,
        mbo,
        mb_for_rot,
        max_n_blocks);
    n_mb_out = n_mb_pose_tp.tensor;
    n_bc_pose_out = n_bc_pose_tp.tensor;
    bc_off_pose_out = bc_off_pose_tp.tensor;
    n_bc_mb_out = n_bc_mb_tp.tensor;
    bc_off_mb_out = bc_off_mb_tp.tensor;
    mb_for_rot_out = mb_for_rot_tp.tensor;
    fixed_out = fixed_tp.tensor;
    n2o_out = n2o_tp.tensor;
  }
  int const n_mcells = score::common::checked_dispatch_product(
      n_poses, max_mb, "interaction-graph molten-block dispatch");

  auto adj_tp =
      TPack<int32_t, 3, D>::zeros({n_poses, max_mb, (max_mb + 31) / 32});
  auto adj = adj_tp.view;
  Ops::template forall_independent<launch_t>(
      mgr, n_entries, [=] TMOL_DEVICE_FUNC(int idx) {
        int p = sparse_inds[0][idx], r1 = sparse_inds[1][idx],
            r2 = sparse_inds[2][idx];
        if (!keep_rot[r1] || !keep_rot[r2]) return;
        int mb1 = int(mb_for_rot[o2n[r1]]), mb2 = int(mb_for_rot[o2n[r2]]);
        if (mb1 == mb2) return;
        Ops::bitwise_or(
            adj[p][mb1][mb2 / 32], int32_t(uint32_t(1) << (mb2 % 32)));
        Ops::bitwise_or(
            adj[p][mb2][mb1 / 32], int32_t(uint32_t(1) << (mb1 % 32)));
      });

  auto n_nb_tp = TPack<int64_t, 1, D>::zeros({n_mcells + 1});
  launch_ig_count_neighbors<score::common::DeviceOperations, D>(
      mgr, adj, n_nb_tp.view);
  auto nb_row_tp = TPack<int64_t, 1, D>::zeros({n_mcells + 1});
  auto nb_row = nb_row_tp.view;
  int const n_edges = score::common::checked_dispatch_size(
      Ops::template scan_and_return_total<tmol::portable::scan_type::exclusive>(
          mgr,
          n_nb_tp.view.data(),
          nb_row.data(),
          n_mcells + 1,
          tmol::portable::plus_t<int64_t>()),
      "interaction-graph directed block-pair dispatch");
  auto nb_blk_tp = TPack<int32_t, 1, D>::zeros({n_edges});
  auto nb_blk = nb_blk_tp.view;
  auto n_ch_tp = TPack<int64_t, 1, D>::zeros({n_edges});
  launch_ig_fill_neighbors<score::common::DeviceOperations, D>(
      mgr, chunk_size, n_bc_mb, adj, nb_row, nb_blk, n_ch_tp.view);
  auto nb_ch_off_tp = TPack<int64_t, 1, D>::zeros({n_edges});
  auto nb_ch_off = nb_ch_off_tp.view;
  int const n_ch_tot = score::common::checked_dispatch_size(
      Ops::template scan_and_return_total<tmol::portable::scan_type::exclusive>(
          mgr,
          n_ch_tp.view.data(),
          nb_ch_off.data(),
          n_edges,
          tmol::portable::plus_t<int64_t>()),
      "interaction-graph retained chunk-pair dispatch");

  auto find_nb = [=] TMOL_DEVICE_FUNC(int pose, int blk, int nb) {
    int const row = pose * max_mb + blk;
    int64_t lo = nb_row[row], hi = nb_row[row + 1];
    while (lo < hi) {
      int64_t mid = lo + (hi - lo) / 2;
      if (nb_blk[mid] < nb)
        lo = mid + 1;
      else
        hi = mid;
    }
    return lo;
  };

  auto ch_adj_tp = TPack<int64_t, 1, D>::zeros({n_ch_tot});
  auto ch_adj = ch_adj_tp.view;
  Ops::template forall_independent<launch_t>(
      mgr, n_entries, [=] TMOL_DEVICE_FUNC(int idx) {
        int p = sparse_inds[0][idx], r1 = sparse_inds[1][idx],
            r2 = sparse_inds[2][idx];
        if (!keep_rot[r1] || !keep_rot[r2]) return;
        int br1 = int(o2n[r1]), br2 = int(o2n[r2]);
        int mb1 = int(mb_for_rot[br1]), mb2 = int(mb_for_rot[br2]);
        if (mb1 == mb2) return;
        int lr1 = br1 - int(bc_off_mb[p][mb1]),
            lr2 = br2 - int(bc_off_mb[p][mb2]);
        int c1 = lr1 / chunk_size, c2 = lr2 / chunk_size;
        int nr1 = int(n_bc_mb[p][mb1]), nr2 = int(n_bc_mb[p][mb2]);
        int nc1 = (nr1 - 1) / chunk_size + 1, nc2 = (nr2 - 1) / chunk_size + 1;
        int cs1 = nr1 - c1 * chunk_size > chunk_size ? chunk_size
                                                     : nr1 - c1 * chunk_size;
        int cs2 = nr2 - c2 * chunk_size > chunk_size ? chunk_size
                                                     : nr2 - c2 * chunk_size;
        int64_t np = int64_t(cs1) * cs2;
        Ops::store_idempotent(
            ch_adj[nb_ch_off[find_nb(p, mb1, mb2)] + c1 * nc2 + c2], np);
        Ops::store_idempotent(
            ch_adj[nb_ch_off[find_nb(p, mb2, mb1)] + c2 * nc1 + c1], np);
      });

  auto ch_off_tp = TPack<int64_t, 1, D>::zeros({n_ch_tot});
  auto ch_off = ch_off_tp.view;
  int64_t const n_2b =
      Ops::template scan_and_return_total<tmol::portable::scan_type::exclusive>(
          mgr,
          ch_adj.data(),
          ch_off.data(),
          n_ch_tot,
          tmol::portable::plus_t<int64_t>());
  auto bg_tp = TPack<Real, 1, D>::zeros({n_poses});
  auto e1_tp = TPack<Real, 1, D>::zeros({n_kept});
  auto e2_tp = TPack<Real, 1, D>::zeros({n_2b});
  auto bg = bg_tp.view, e1 = e1_tp.view, e2 = e2_tp.view;

  auto record_disjoint = [=] TMOL_DEVICE_FUNC(int64_t idx) {
    int p = sparse_inds[0][idx], r1 = sparse_inds[1][idx],
        r2 = sparse_inds[2][idx];
    int b1 = block_ind_for_rot[r1], b2 = block_ind_for_rot[r2];
    if (!keep_blk[p][b1] || !keep_blk[p][b2] || !keep_rot[r1] || !keep_rot[r2])
      return;
    Real val = sparse_energies[idx];
    int br1 = int(o2n[r1]), br2 = int(o2n[r2]);
    if (b1 == b2) {
      score::common::accumulate<D, Real>::add(e1[br1], val);
      return;
    }
    int mb1 = int(mb_for_rot[br1]);
    int mb2 = int(mb_for_rot[br2]);
    int lr1 = br1 - int(bc_off_mb[p][mb1]), lr2 = br2 - int(bc_off_mb[p][mb2]);
    int c1 = lr1 / chunk_size, c2 = lr2 / chunk_size;
    int nr1 = int(n_bc_mb[p][mb1]), nr2 = int(n_bc_mb[p][mb2]);
    int nc1 = (nr1 - 1) / chunk_size + 1, nc2 = (nr2 - 1) / chunk_size + 1;
    int cs1 =
        nr1 - c1 * chunk_size > chunk_size ? chunk_size : nr1 - c1 * chunk_size;
    int cs2 =
        nr2 - c2 * chunk_size > chunk_size ? chunk_size : nr2 - c2 * chunk_size;
    int64_t o_ij = ch_off[nb_ch_off[find_nb(p, mb1, mb2)] + c1 * nc2 + c2];
    int64_t o_ji = ch_off[nb_ch_off[find_nb(p, mb2, mb1)] + c2 * nc1 + c1];
    score::common::accumulate<D, Real>::add(
        e2[o_ij + (lr1 - c1 * chunk_size) * cs2 + (lr2 - c2 * chunk_size)],
        val);
    score::common::accumulate<D, Real>::add(
        e2[o_ji + (lr2 - c2 * chunk_size) * cs1 + (lr1 - c1 * chunk_size)],
        val);
  };
  auto record_shared = [=] TMOL_DEVICE_FUNC(int64_t idx) {
    int p = sparse_inds[0][idx], r1 = sparse_inds[1][idx],
        r2 = sparse_inds[2][idx];
    int b1 = block_ind_for_rot[r1], b2 = block_ind_for_rot[r2];
    int64_t kb1 = keep_blk[p][b1], kb2 = keep_blk[p][b2];
    if (kb1 && kb2) return;
    Real val = sparse_energies[idx];
    if (!kb1 && !kb2) {
      if (r1 == fixed[p][b1] && r2 == fixed[p][b2])
        score::common::accumulate<D, Real>::add(bg[p], val);
      return;
    }
    if (!keep_rot[r1] && !keep_rot[r2]) return;
    if (!kb1) {
      if (r1 == fixed[p][b1])
        score::common::accumulate<D, Real>::add(e1[o2n[r2]], val);
      return;
    }
    if (r2 == fixed[p][b2])
      score::common::accumulate<D, Real>::add(e1[o2n[r1]], val);
  };

  Ops::template forall_independent<launch_t>(mgr, n_unique, record_disjoint);
  Ops::template forall<launch_t>(
      mgr, n_entries - n_unique, [=] TMOL_DEVICE_FUNC(int64_t off) {
        record_disjoint(n_unique + off);
      });
  if constexpr (D == Device::CPU) {
    auto flag_tp = TPack<int32_t, 1, D>::zeros({n_entries});
    auto flag = flag_tp.view;
    Ops::template forall_independent<launch_t>(
        mgr, n_entries, [=] TMOL_DEVICE_FUNC(int64_t idx) {
          int p = sparse_inds[0][idx];
          int b1 = block_ind_for_rot[sparse_inds[1][idx]];
          int b2 = block_ind_for_rot[sparse_inds[2][idx]];
          flag[idx] = (!keep_blk[p][b1] || !keep_blk[p][b2]) ? 1 : 0;
        });
    auto off_tp = TPack<int32_t, 1, D>::zeros({n_entries});
    auto off = off_tp.view;
    int32_t n_sh = Ops::template scan_and_return_total<
        tmol::portable::scan_type::exclusive>(
        mgr,
        flag.data(),
        off.data(),
        n_entries,
        tmol::portable::plus_t<int32_t>());
    auto gather_tp = TPack<int32_t, 1, D>::zeros({n_sh});
    auto gather = gather_tp.view;
    Ops::template forall_independent<launch_t>(
        mgr, n_entries, [=] TMOL_DEVICE_FUNC(int64_t idx) {
          if (flag[idx]) gather[off[idx]] = int32_t(idx);
        });
    Ops::template forall<launch_t>(mgr, n_sh, [=] TMOL_DEVICE_FUNC(int64_t s) {
      record_shared(gather[s]);
    });
  } else {
    Ops::template forall<launch_t>(mgr, n_entries, record_shared);
  }
  launch_ig_sentinel_empty_chunks<score::common::DeviceOperations, D>(
      mgr, ch_adj, ch_off);

  return {
      max_bc_out,
      n_mb_out,
      n_bc_pose_out,
      bc_off_pose_out,
      n_bc_mb_out,
      bc_off_mb_out,
      mb_for_rot_out,
      fixed_out,
      n2o_out,
      bg_tp.tensor,
      e1_tp.tensor,
      nb_row_tp.tensor,
      nb_blk_tp.tensor,
      nb_ch_off_tp.tensor,
      ch_off_tp.tensor,
      e2_tp.tensor};
}

template <Device D, typename Real>
inline std::vector<Tensor> pack_stream_ig_typed(
    int64_t op, int64_t chunk_size_in, const std::vector<Tensor>& a) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  using Int = int64_t;
  using Ops = score::common::DeviceOperations<D>;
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
    launch_ig_initialize_pose<score::common::DeviceOperations, D>(
        mgr, nr, o2m.view);
    out = {adj.tensor, o2m.tensor};
  } else if (op == 1) {
    Ctx c{};
    c.block_ind_for_rot = TCAST(a[0]);
    c.orig_block_to_molten = TCAST(a[1]);
    c.block_adjacency = TCAST(a[2]);
    c.sparse_inds = TCAST(a[3]);
    c.max_n_molten_blocks = int(c.block_adjacency.size(1));
    int n = score::common::checked_dispatch_size(
        c.sparse_inds.size(1), "streaming interaction-graph topology");
    Ops::template forall_independent<launch_t>(
        mgr, n, [=] TMOL_DEVICE_FUNC(int idx) {
          ig_note_block_pair<score::common::DeviceOperations, D>(c, idx);
        });
    out = {a[2]};
  } else if (op == 2) {
    TView<Int, 2, D> nrm = TCAST(a[0]);
    TView<int32_t, 3, D> adj = TCAST(a[1]);
    int rows = score::common::checked_dispatch_product(
        nrm.size(0), nrm.size(1), "streaming interaction-graph block dispatch");
    auto n_nb = TPack<int64_t, 1, D>::zeros({int64_t(rows) + 1});
    launch_ig_count_neighbors<score::common::DeviceOperations, D>(
        mgr, adj, n_nb.view);
    auto nb_row = TPack<int64_t, 1, D>::zeros({int64_t(rows) + 1});
    int edges = score::common::checked_dispatch_size(
        Ops::template scan_and_return_total<
            tmol::portable::scan_type::exclusive>(
            mgr,
            n_nb.view.data(),
            nb_row.view.data(),
            rows + 1,
            tmol::portable::plus_t<int64_t>()),
        "streaming interaction-graph edge dispatch");
    auto nb_blk = TPack<int32_t, 1, D>::zeros({edges});
    auto n_ch = TPack<int64_t, 1, D>::zeros({edges});
    launch_ig_fill_neighbors<score::common::DeviceOperations, D>(
        mgr, cs, nrm, adj, nb_row.view, nb_blk.view, n_ch.view);
    auto nb_ch_off = TPack<int64_t, 1, D>::zeros({edges});
    Ops::template scan_and_return_total<tmol::portable::scan_type::exclusive>(
        mgr,
        n_ch.view.data(),
        nb_ch_off.view.data(),
        edges,
        tmol::portable::plus_t<int64_t>());
    auto n_cw = TPack<int64_t, 1, D>::zeros({edges});
    launch_ig_count_chunk_words<score::common::DeviceOperations, D>(
        mgr, n_ch.view, n_cw.view);
    auto nb_bs_off = TPack<int64_t, 1, D>::zeros({edges});
    int64_t n_words = Ops::template scan_and_return_total<
        tmol::portable::scan_type::exclusive>(
        mgr,
        n_cw.view.data(),
        nb_bs_off.view.data(),
        edges,
        tmol::portable::plus_t<int64_t>());
    auto ch_adj = TPack<int32_t, 1, D>::zeros({n_words});
    out = {
        nb_row.tensor,
        nb_blk.tensor,
        nb_ch_off.tensor,
        nb_bs_off.tensor,
        ch_adj.tensor};
  } else if (op == 3) {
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
    Ops::template forall_independent<launch_t>(
        mgr, n, [=] TMOL_DEVICE_FUNC(int idx) {
          ig_note_chunk_pair<score::common::DeviceOperations, D>(c, idx);
        });
    out = {a[8]};
  } else if (op == 4) {
    TView<Int, 2, D> nrm = TCAST(a[0]);
    TView<int64_t, 1, D> nb_row = TCAST(a[1]);
    TView<int32_t, 1, D> nb_blk = TCAST(a[2]);
    TView<int64_t, 1, D> nb_ch_off = TCAST(a[3]);
    TView<int64_t, 1, D> nb_bs_off = TCAST(a[4]);
    TView<int32_t, 1, D> ch_adj = TCAST(a[5]);
    int edges = score::common::checked_dispatch_size(
        nb_blk.size(0), "streaming interaction-graph edge dispatch");
    auto n_ch = TPack<int64_t, 1, D>::zeros({edges});
    launch_ig_count_chunk_pairs<score::common::DeviceOperations, D>(
        mgr, cs, nrm, nb_row, nb_blk, n_ch.view);
    int64_t n_cp = Ops::template scan_and_return_total<
        tmol::portable::scan_type::exclusive>(
        mgr,
        n_ch.view.data(),
        nb_ch_off.data(),
        edges,
        tmol::portable::plus_t<int64_t>());
    auto cp_sz = TPack<int64_t, 1, D>::zeros({n_cp});
    launch_ig_fill_chunk_pair_sizes<score::common::DeviceOperations, D>(
        mgr, cs, nrm, nb_row, nb_blk, nb_ch_off, nb_bs_off, ch_adj, cp_sz.view);
    auto ch_off = TPack<int64_t, 1, D>::zeros({n_cp});
    int64_t n_2b = Ops::template scan_and_return_total<
        tmol::portable::scan_type::exclusive>(
        mgr,
        cp_sz.view.data(),
        ch_off.view.data(),
        int(n_cp),
        tmol::portable::plus_t<int64_t>());
    auto e2 = TPack<Real, 1, D>::zeros({n_2b});
    launch_ig_sentinel_empty_chunks<score::common::DeviceOperations, D>(
        mgr, cp_sz.view, ch_off.view);
    out = {ch_off.tensor, e2.tensor};
  } else if (op == 5) {
    Ctx c{};
    c.rot_offset_for_block = TCAST(a[1]);
    c.block_ind_for_rot = TCAST(a[2]);
    c.orig_block_to_molten = TCAST(a[3]);
    c.rotamer_for_nonmolten_block = TCAST(a[4]);
    c.n_bc_rots_for_molten_block = TCAST(a[5]);
    c.bc_rot_offset_for_molten_block = TCAST(a[6]);
    c.neighbor_row_offsets = TCAST(a[7]);
    c.neighbor_blocks = TCAST(a[8]);
    c.neighbor_chunk_offset_offsets = TCAST(a[9]);
    c.chunk_offsets = TCAST(a[10]);
    c.bg_bg_energies = TCAST(a[11]);
    c.energy1b = TCAST(a[12]);
    c.energy2b = TCAST(a[13]);
    c.sparse_inds = TCAST(a[14]);
    c.sparse_energies = TCAST(a[15]);
    c.chunk_size = cs;
    c.max_n_molten_blocks = int(c.n_bc_rots_for_molten_block.size(1));
    int n = score::common::checked_dispatch_size(
        c.sparse_inds.size(1), "streaming interaction-graph accumulation");
    Ops::template forall<launch_t>(mgr, n, [=] TMOL_DEVICE_FUNC(int idx) {
      ig_accumulate_entry<D, Real>(c, idx);
    });
    out = {a[11], a[12], a[13]};
  } else {
    TORCH_CHECK(false, "invalid pack_stream_ig op");
  }
  return out;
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
  std::vector<Tensor> out;
  dispatch_float_dev<D>(coords, [&](auto r) {
    out =
        exact_pose_forward_typed<D, decltype(r)>(op, coords, args, bp, derivs);
  });
  return out;
}

template <Device D>
Tensor ExactDispatch<D>::pose_bwd(
    int64_t op,
    const Tensor& coords,
    const std::vector<Tensor>& args,
    const Tensor& dTdV) {
  Tensor out;
  dispatch_float_dev<D>(coords, [&](auto r) {
    out = exact_pose_backward_typed<D, decltype(r)>(op, coords, args, dTdV);
  });
  return out;
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::rot_fwd(
    int64_t op,
    const Tensor& coords,
    const std::vector<Tensor>& args,
    bool bp,
    bool derivs,
    bool topo) {
  std::vector<Tensor> out;
  dispatch_float_dev<D>(coords, [&](auto r) {
    out = exact_rotamer_forward_typed<D, decltype(r)>(
        op, coords, args, bp, derivs, topo);
  });
  return out;
}

template <Device D>
Tensor ExactDispatch<D>::rot_bwd(
    int64_t op,
    const Tensor& coords,
    const std::vector<Tensor>& args,
    const std::vector<Tensor>& aux,
    const Tensor& dTdV) {
  Tensor out;
  dispatch_float_dev<D>(coords, [&](auto r) {
    out = exact_rotamer_backward_typed<D, decltype(r)>(
        op, coords, args, aux, dTdV);
  });
  return out;
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::na_score(
    const Tensor& coords,
    const std::vector<Tensor>& args,
    double pt,
    double bbs,
    bool derivs,
    const Tensor& ew) {
  std::vector<Tensor> out;
  dispatch_float_dev<D>(coords, [&](auto r) {
    out = na_torsion_score_typed<D, decltype(r)>(
        coords, args, pt, bbs, derivs, ew);
  });
  return out;
}

template <Device D>
Tensor ExactDispatch<D>::na_bwd(const Tensor& derivs, const Tensor& grad_out) {
  Tensor out;
  dispatch_float_dev<D>(derivs, [&](auto r) {
    out = na_torsion_backward_typed<D, decltype(r)>(derivs, grad_out);
  });
  return out;
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::na_topo(const std::vector<Tensor>& args) {
  std::vector<Tensor> out;
  with_device_guard<D>(
      args[0], [&] { out = na_rotamer_topology_dev<D>(args); });
  return out;
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::torsion_angle(const Tensor& coords) {
  std::vector<Tensor> out;
  dispatch_float_dev<D>(coords, [&](auto r) {
    out = torsion_angle_typed<D, decltype(r)>(coords);
  });
  return out;
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::expand_constraint(
    const std::vector<Tensor>& args, bool expanded) {
  std::vector<Tensor> out;
  with_device_guard<D>(args[0], [&] {
    auto st = args[0].scalar_type();
    if (st == tmol::native::ScalarType::Int)
      out = expand_constraint_typed<D, int32_t>(args, expanded);
    else if (st == tmol::native::ScalarType::Long)
      out = expand_constraint_typed<D, int64_t>(args, expanded);
    else
      TORCH_CHECK(false, "expand_constraint requires int32 or int64 indices");
  });
  return out;
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::armijo(
    int64_t op, const std::vector<Tensor>& args, double f0, double f1) {
  std::vector<Tensor> out;
  with_device_guard<D>(
      args[1], [&] { out = armijo_typed<D>(op, args, f0, f1); });
  return out;
}

template <Device D>
Tensor ExactDispatch<D>::leaf_atoms(
    bool backward, const std::vector<Tensor>& args) {
  Tensor out;
  with_device_guard<D>(
      args[0], [&] { out = leaf_atoms_typed<D>(backward, args); });
  return out;
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::io_op(
    int64_t op, const std::vector<Tensor>& args_in, double f0, int64_t i0) {
  std::vector<Tensor> a(args_in.size());
  for (size_t i = 0; i < args_in.size(); ++i) a[i] = ensure_contig(args_in[i]);
  std::vector<Tensor> out;
  const Tensor& f_anchor = (op == 2) ? a[1] : a[0];
  dispatch_float_dev<D>(f_anchor, [&](auto r) {
    using Real = decltype(r);
    if (op == 0) {
      out = {resolve_his_taut_typed<D, Real>(a)};
    } else if (op == 1) {
      auto st = a[1].scalar_type();
      if (st == tmol::native::ScalarType::Int)
        out = hydrogen_completion_typed<D, Real, int32_t>(a, i0);
      else if (st == tmol::native::ScalarType::Long)
        out = hydrogen_completion_typed<D, Real, int64_t>(a, i0);
      else
        TORCH_CHECK(
            false, "hydrogen_completion requires int32 or int64 indices");
    } else if (op == 2) {
      auto st = a[0].scalar_type();
      if (st == tmol::native::ScalarType::Int)
        out = {hydrogen_input_typed<D, Real, int32_t>(a, f0)};
      else if (st == tmol::native::ScalarType::Long)
        out = {hydrogen_input_typed<D, Real, int64_t>(a, f0)};
      else
        TORCH_CHECK(false, "hydrogen_input requires int32 or int64 indices");
    } else {
      TORCH_CHECK(false, "invalid io_op");
    }
  });
  return out;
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
  std::vector<Tensor> out;
  const Tensor& anchor = (op == 3) ? args[8] : (op == 5 ? args[1] : args[0]);
  if (op == 3 || op == 5) {
    dispatch_float_dev<D>(anchor, [&](auto r) {
      out = conformer_op_typed<D, decltype(r)>(op, args, i0, i1, flag);
    });
  } else {
    with_device_guard<D>(anchor, [&] {
      out = conformer_op_typed<D, float>(op, args, i0, i1, flag);
    });
  }
  return out;
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::dun_sample_chi(
    const std::vector<Tensor>& args, int64_t max_samples) {
  std::vector<Tensor> out;
  dispatch_float_dev<D>(args[0], [&](auto r) {
    out = dun_sample_chi_typed<D, decltype(r)>(args, max_samples);
  });
  return out;
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::kin_fwd(
    const Tensor& dofs,
    const Tensor& nodes,
    const Tensor& scans,
    const Tensor& gens,
    const Tensor& kintree) {
  std::vector<Tensor> out;
  dispatch_float_dev<D>(dofs, [&](auto r) {
    out = kin_forward_typed<D, decltype(r)>(dofs, nodes, scans, gens, kintree);
  });
  return out;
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
  Tensor out;
  dispatch_float_dev<D>(hts, [&](auto r) {
    out = kin_deriv_typed<D, decltype(r)>(
        dVdx, hts, dofs, nodes, scans, gens, kintree);
  });
  return out;
}

template <Device D>
Tensor ExactDispatch<D>::kin_inv(
    const Tensor& coords,
    const Tensor& parent,
    const Tensor& fx,
    const Tensor& fy,
    const Tensor& fz,
    const Tensor& doftype) {
  Tensor out;
  dispatch_float_dev<D>(coords, [&](auto r) {
    out =
        kin_inverse_typed<D, decltype(r)>(coords, parent, fx, fy, fz, doftype);
  });
  return out;
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::kin_stencil(
    int64_t op, const std::vector<Tensor>& args, int64_t i0, int64_t i1) {
  std::vector<Tensor> out;
  with_device_guard<D>(
      args[0], [&] { out = kin_stencil_dev<D>(op, args, i0, i1); });
  return out;
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::hbond_bases(
    bool compute_coords, const std::vector<Tensor>& a) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(a[0], [&](auto real_tag) {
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
    out = {dc.tensor, di.tensor};
  });
  return out;
}

template <Device D>
Tensor ExactDispatch<D>::gather_hbond_bases(
    const Tensor& coords, const Tensor& indices) {
  Tensor out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    using Int = int32_t;
    using namespace score::hbond::potentials;
    auto res = TPack<Vec<Real, 3>, 2, D>::empty({indices.size(0), 3});
    HBondBasesCtxT<score::common::TViewBinder<D>::template View, Real, Int> c{};
    c.rot_coords = TCAST(coords);
    c.derived_atom_inds = TCAST(indices);
    c.derived_coords = res.view;
    score::hbond::potentials::
        gather_hbond_bases<score::common::DeviceOperations, D, Real>(mgr, c);
    out = res.tensor;
  });
  return out;
}

template <Device D>
Tensor ExactDispatch<D>::water_gen_fwd(
    const Tensor& rot_coords, const std::vector<Tensor>& a) {
  Tensor out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    using namespace score::lk_ball::potentials;
    auto waters = TPack<Vec<Real, 3>, 2, D>::full(
        {rot_coords.size(0), lk_max_n_water}, Real(NAN));
    auto c = bind_water_ctx<D, Real>(rot_coords, a);
    c.water_coords = waters.view;
    water_gen_forward<score::common::DeviceOperations, D, Real, int32_t>(
        mgr, c);
    out = waters.tensor;
  });
  return out;
}

template <Device D>
Tensor ExactDispatch<D>::water_gen_bwd(
    const Tensor& dE_dWxyz,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a) {
  Tensor out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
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
    out = dE.template cast<Vec<Real, 3>>().tensor;
  });
  return out;
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::pack_build_ig(
    int64_t bump_check,
    int64_t chunk_size_in,
    int64_t n_unique_entries,
    const std::vector<Tensor>& a) {
  std::vector<Tensor> out;
  dispatch_float_dev<D>(a[8], [&](auto real_tag) {
    out = pack_build_ig_typed<D, decltype(real_tag)>(
        bump_check, chunk_size_in, n_unique_entries, a);
  });
  return out;
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::pack_stream_ig(
    int64_t op, int64_t chunk_size_in, const std::vector<Tensor>& a) {
  std::vector<Tensor> out;
  dispatch_float_dev<D>(a.back(), [&](auto real_tag) {
    out = pack_stream_ig_typed<D, decltype(real_tag)>(op, chunk_size_in, a);
  });
  return out;
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::pack_anneal(
    int64_t max_n_rots_per_pose,
    int64_t chunk_size_in,
    int64_t n_hitemp_traj,
    const std::vector<Tensor>& a) {
  std::vector<Tensor> out;
  with_device_guard<D>(a[10], [&] {
    using namespace pack::compiled;
    int const cs = int(chunk_size_in);
    int const n_poses = int(a[0].size(0));
    int const max_n_res = int(a[3].size(1));
    int const n_rotamers = int(a[5].size(0));
    TView<int, 1, D> pose_n_res = TCAST(a[0]);
    TView<int, 1, D> pose_n_rots = TCAST(a[1]);
    TView<int, 1, D> pose_rot_off = TCAST(a[2]);
    TView<int, 2, D> n_rots_res = TCAST(a[3]);
    TView<int, 2, D> oneb_off = TCAST(a[4]);
    TView<int, 1, D> res_for_rot = TCAST(a[5]);
    TView<int64_t, 1, D> nb_row = TCAST(a[6]);
    TView<int32_t, 1, D> nb_blk = TCAST(a[7]);
    TView<int64_t, 1, D> nb_ch_off = TCAST(a[8]);
    TView<int64_t, 1, D> ch_off = TCAST(a[9]);
    TView<float, 1, D> e1 = TCAST(a[10]);
    TView<float, 1, D> e2 = TCAST(a[11]);
#ifdef __CUDACC__
    if constexpr (D == Device::CUDA) {
      int const n_final = AnnealerTrajectoryCounts(int(n_hitemp_traj)).final;
      CudaAnnealerWorkspace shape(
          n_poses,
          max_n_res,
          int(max_n_rots_per_pose),
          int(nb_blk.size(0)),
          nullptr,
          -1,
          int(n_hitemp_traj));
      auto scratch = TPack<uint8_t, 1, D>::empty({shape.bytes});
      CudaAnnealerWorkspace ws(
          n_poses,
          max_n_res,
          int(max_n_rots_per_pose),
          int(nb_blk.size(0)),
          scratch.view.data(),
          shape.bytes,
          int(n_hitemp_traj));
      auto scores = TPack<float, 2, D>::empty({n_poses, n_final});
      auto best = TPack<int32_t, 3, D>::empty({n_poses, n_final, max_n_res});
      Tensor phase_seeds =
          (a.size() >= 13)
              ? a[12]
              : native::random_seed_tensor({3}, native::Device(native::kCUDA));
      bool const indep =
          (a.size() >= 13 && n_poses > 1
           && to_ref(phase_seeds).size_bytes()
                  == size_t(n_poses) * 3 * sizeof(uint64_t));
      auto seeds = reinterpret_cast<uint64_t const*>(phase_seeds.data_ptr());
      auto context = current_context(shared_ctx_mgr());
      CudaInteractionGraph<D, int, float> ig(
          {int(max_n_rots_per_pose),
           pose_n_res,
           pose_n_rots,
           pose_rot_off,
           n_rots_res,
           oneb_off,
           res_for_rot,
           cs,
           nb_row,
           nb_blk,
           nb_ch_off,
           ws.reverse_offsets,
           ch_off,
           e1,
           e2});
      if (cs == 16)
        run_cuda_annealer<16>(
            *context, ig, seeds, ws, scores.view, best.view, indep);
      else if (cs == 32)
        run_cuda_annealer<32>(
            *context, ig, seeds, ws, scores.view, best.view, indep);
      else
        run_cuda_annealer<0>(
            *context, ig, seeds, ws, scores.view, best.view, indep);
      out = {scores.tensor, best.tensor};
      return;
    }
#else
    if constexpr (D == Device::CPU) {
      (void)max_n_rots_per_pose;
      AnnealerTrajectoryCounts counts(int(n_hitemp_traj), true);
      bool const funnel =
          native::get_num_threads() >= AnnealerTrajectoryCounts::min_cpu_threads;
      int const n_traj = funnel ? counts.final : 1;
      auto scores = TPack<float, 2, D>::zeros({n_poses, n_traj});
      auto curr = TPack<int, 3, D>::zeros({funnel ? 0 : n_poses, 1, max_n_res});
      auto best = TPack<int, 3, D>::zeros({n_poses, n_traj, max_n_res});
      auto qord = TPack<int, 1, D>::zeros({funnel ? 0 : n_rotamers});
      CpuAnnealerContext<score::common::TViewBinder<D>::template View> c{};
      c.pose_n_res = pose_n_res;
      c.n_rotamers_for_pose = pose_n_rots;
      c.rotamer_offset_for_pose = pose_rot_off;
      c.res_for_rot = res_for_rot;
      c.quench_order = qord.view;
      c.n_rotamers_for_res = n_rots_res;
      c.oneb_offsets = oneb_off;
      c.neighbor_row_offsets = nb_row;
      c.neighbor_chunk_offset_offsets = nb_ch_off;
      c.chunk_offsets = ch_off;
      c.energy1b = e1;
      c.energy2b = e2;
      c.scores = scores.view;
      c.current_rotamer_assignments = curr.view;
      c.best_rotamer_assignments = best.view;
      c.neighbor_blocks = nb_blk;
      c.chunk_size = cs;
      Tensor seed =
          (a.size() >= 13)
              ? a[12]
              : native::random_seed_tensor({}, native::Device(native::kCPU));
      if (funnel) {
        CpuFunnelWorkspace shape(n_poses, max_n_res, int(n_hitemp_traj));
        auto scratch = TPack<uint8_t, 1, D>::empty({shape.bytes});
        CpuFunnelWorkspace ws(
            n_poses, max_n_res, int(n_hitemp_traj), scratch.view.data(),
            shape.bytes);
        run_cpu_funnel(
            c, ws, static_cast<uint64_t>(seed.item<int64_t>()),
            [](int64_t begin, int64_t end, int64_t grain, auto fn) {
              native::parallel_for(begin, end, grain, fn);
            });
      } else {
        run_cpu_annealer(c, static_cast<uint64_t>(seed.item<int64_t>()));
      }
      out = {scores.tensor, best.tensor};
    }
#endif
  });
  return out;
}

}  // namespace tmol::torch_bridge
