// Shared CPU/CUDA nonbonded Torch kernel dispatch (compiled WITH
// --use_fast_math on CUDA).
#pragma once

#include <cstdint>
#include <type_traits>
#include <vector>

#include <tmol/backends/torch/torch_common.hh>
#ifdef __CUDACC__
#include <tmol/backends/cuda/score/common/device_operations.cuda.impl.cuh>
#else
#include <tmol/backends/cpu/score/common/device_operations.cpu.impl.hh>
#endif

#include <tmol/score/common/counting.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/pose_energy_accumulation.hh>
#include <tmol/score/common/sphere_overlap.impl.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/elec/potentials/elec_ctx.hh>
#include <tmol/score/elec/potentials/elec_pose_kernels.hh>
#include <tmol/score/elec/potentials/params.hh>
#include <tmol/score/hbond/potentials/hbond_ctx_tensor.hh>
#include <tmol/score/hbond/potentials/native_hbond_pose.hh>
#include <tmol/score/hbond/potentials/params.hh>
#include <tmol/score/ljlk/potentials/ljlk_ctx.hh>
#include <tmol/score/ljlk/potentials/ljlk_elec_ctx.hh>
#include <tmol/score/ljlk/potentials/ljlk_elec_pose_kernels.hh>
#include <tmol/score/ljlk/potentials/ljlk_pose_kernels.hh>
#include <tmol/score/ljlk/potentials/params.hh>
#include <tmol/score/lk_ball/potentials/constants.hh>
#include <tmol/score/lk_ball/potentials/lk_ball_ctx.hh>
#include <tmol/score/lk_ball/potentials/lk_ball_pose_kernels.hh>
#include <tmol/score/lk_ball/potentials/native_lk_ball_score_water.hh>
#include <tmol/score/lk_ball/potentials/params.hh>

namespace tmol::torch_bridge {

enum NonbondedOp : int64_t {
  NB_ELEC = 0,
  NB_LJLK = 1,
  NB_HBOND = 2,
};

template <Device D, typename Real>
TPack<int32_t, 1, D> resolve_pose_nb(
    ContextManager& mgr,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& shared_nb,
    Real reach) {
  TPack<int32_t, 1, D> nb(shared_nb);
  if (nb.view.size(0) == 0) {
    nb = score::common::sphere_overlap::build_block_neighbor_indices<
        score::common::DeviceOperations,
        D,
        Real,
        int32_t>::
        f(mgr,
          TCAST(rot_coords),
          TCAST(a[0]),
          TCAST(a[3]),
          TCAST(a[4]),
          TCAST(a[5]),
          TCAST(a[6]),
          TCAST(a[13]),
          TPack<int32_t, 2, D>::empty({0, 0}).view,
          reach);
  }
  return nb;
}

template <Device D, typename Real>
TPack<int32_t, 1, D> resolve_pose_nb_with_n_atoms(
    ContextManager& mgr,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& n_atoms_t,
    const Tensor& shared_nb,
    Real reach) {
  TPack<int32_t, 1, D> nb(shared_nb);
  if (nb.view.size(0) == 0) {
    nb = score::common::sphere_overlap::build_block_neighbor_indices<
        score::common::DeviceOperations,
        D,
        Real,
        int32_t>::
        f(mgr,
          TCAST(rot_coords),
          TCAST(a[0]),
          TCAST(a[3]),
          TCAST(a[4]),
          TCAST(a[5]),
          TCAST(a[6]),
          TCAST(n_atoms_t),
          TPack<int32_t, 2, D>::empty({0, 0}).view,
          reach);
  }
  return nb;
}

template <Device D, typename Real>
TPack<int32_t, 2, D> resolve_rot_dispatch(
    ContextManager& mgr,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& n_atoms_t,
    const Tensor& shared_disp,
    Real reach,
    int64_t cand_begin = 0,
    int64_t cand_count = -1) {
  if (shared_disp.defined() && shared_disp.size(0) == 3)
    return TPack<int32_t, 2, D>(shared_disp);
  int64_t n_rots = a[0].size(0);
  int64_t n_poses = a[3].size(0), max_blocks = a[3].size(1);
  auto rot_sph = D == Device::CPU ? TPack<Real, 2, D>::zeros({n_rots, 4})
                                  : TPack<Real, 2, D>::empty({n_rots, 4});
  auto blk_sph = D == Device::CPU
                     ? TPack<Real, 3, D>::zeros({n_poses, max_blocks, 4})
                     : TPack<Real, 3, D>::empty({n_poses, max_blocks, 4});
  score::common::sphere_overlap::
      compute_rot_spheres<score::common::DeviceOperations, D, Real, int32_t>::f(
          mgr,
          TCAST(rot_coords),
          TCAST(a[0]),
          TCAST(a[6]),
          TCAST(n_atoms_t),
          rot_sph.view);
  score::common::sphere_overlap::compute_block_spheres_from_rot_spheres<
      score::common::DeviceOperations,
      D,
      Real,
      int32_t>::f(mgr, rot_sph.view, TCAST(a[9]), TCAST(a[10]), blk_sph.view);
  return score::common::sphere_overlap::
      rot_neighbor_indices_from_block_neighbors<
          score::common::DeviceOperations,
          D,
          Real,
          int32_t>::
          f(mgr,
            TCAST(a[3]),
            blk_sph.view,
            TCAST(a[9]),
            TCAST(a[10]),
            rot_sph.view,
            TCAST(a[11]),
            reach,
            cand_begin,
            cand_count);
}

template <Device D, typename Real, int OutRank, typename GradReal = Real>
score::elec::potentials::ElecCtx<Real, int32_t, D, OutRank, GradReal>
bind_elec_ctx(
    const Tensor& rot_coords, const std::vector<Tensor>& a, size_t o) {
  score::elec::potentials::ElecCtx<Real, int32_t, D, OutRank, GradReal> c{};
  c.rot_coords = TCAST(rot_coords);
  c.rot_coord_offset = TCAST(a[0]);
  c.block_ind_for_rot = TCAST(a[4]);
  c.block_type_ind_for_rot = TCAST(a[6]);
  c.rot_offset_for_block = TCAST(a[10]);
  c.pose_stack_near_blocks = TCAST(a[o]);
  c.pose_stack_inter_block_bondsep = TCAST(a[o + 1]);
  c.block_type_n_atoms = TCAST(a[o + 2]);
  c.block_type_partial_charge = TCAST(a[o + 3]);
  c.block_type_n_interblock_bonds = TCAST(a[o + 4]);
  c.block_type_atoms_forming_chemical_bonds = TCAST(a[o + 5]);
  c.block_type_inter_repr_path_distance = TCAST(a[o + 6]);
  c.block_type_intra_repr_path_distance = TCAST(a[o + 7]);
  c.block_type_all_atoms_ligand_typed = TCAST(a[o + 8]);
  c.global_params = TCAST(a[o + 9]);
  c.max_n_blocks = int32_t(a[2].size(1));
  return c;
}

template <Device D, typename Real, int OutRank>
score::ljlk::potentials::LJLKCtx<Real, int32_t, D, OutRank> bind_ljlk_ctx(
    const Tensor& rot_coords, const std::vector<Tensor>& a, size_t o) {
  score::ljlk::potentials::LJLKCtx<Real, int32_t, D, OutRank> c{};
  c.rot_coords = TCAST(rot_coords);
  c.rot_coord_offset = TCAST(a[0]);
  c.first_rot_block_type = TCAST(a[3]);
  c.block_ind_for_rot = TCAST(a[4]);
  c.pose_ind_for_rot = TCAST(a[5]);
  c.block_type_ind_for_rot = TCAST(a[6]);
  c.rot_offset_for_block = TCAST(a[10]);
  c.pose_stack_near_blocks = TCAST(a[o]);
  c.pose_stack_inter_block_bondsep = TCAST(a[o + 1]);
  c.block_type_n_atoms = TCAST(a[o + 2]);
  // a[o+3], a[o+4] are legacy heavy-atom tile arrays (unused by kernel body).
  c.block_type_atom_types = TCAST(a[o + 5]);
  c.block_type_n_interblock_bonds = TCAST(a[o + 6]);
  c.block_type_atoms_forming_chemical_bonds = TCAST(a[o + 7]);
  c.block_type_path_distance = TCAST(a[o + 8]);
  c.block_type_all_atoms_ligand_typed = TCAST(a[o + 9]);
  c.type_params = TCAST(a[o + 10]);
  c.global_params = TCAST(a[o + 11]);
  c.max_n_blocks = int32_t(a[2].size(1));
  return c;
}

template <
    Device D,
    typename Real,
    int OutRank,
    int DispRank,
    int DerivRank,
    typename EnergyReal = Real,
    typename GradReal = Real>
score::hbond::potentials::HBondCtx<
    Real,
    int32_t,
    D,
    OutRank,
    DispRank,
    DerivRank,
    EnergyReal,
    GradReal>
bind_hbond_ctx(
    const Tensor& rot_coords, const std::vector<Tensor>& a, size_t o) {
  score::hbond::potentials::HBondCtx<
      Real,
      int32_t,
      D,
      OutRank,
      DispRank,
      DerivRank,
      EnergyReal,
      GradReal>
      c{};
  c.rot_coords = TCAST(rot_coords);
  c.rot_coord_offset = TCAST(a[0]);
  c.block_ind_for_rot = TCAST(a[4]);
  c.block_type_ind_for_rot = TCAST(a[6]);
  c.rot_offset_for_block = TCAST(a[10]);
  // a[o] is pose_stack_inter_residue_connections (unused by pairwise scorer).
  c.pose_stack_near_blocks = TCAST(a[o + 1]);
  c.pose_stack_inter_block_bondsep = TCAST(a[o + 2]);
  c.block_type_n_atoms = TCAST(a[o + 3]);
  c.block_type_n_interblock_bonds = TCAST(a[o + 4]);
  c.block_type_atoms_forming_chemical_bonds = TCAST(a[o + 5]);
  // a[o+6..o+8] are bond tables (unused by pairwise scorer).
  c.block_type_path_distance = TCAST(a[o + 9]);
  c.block_type_tile_n_donH = TCAST(a[o + 10]);
  c.block_type_tile_n_acc = TCAST(a[o + 11]);
  c.block_type_tile_donH_inds = TCAST(a[o + 12]);
  c.block_type_tile_acc_inds = TCAST(a[o + 13]);
  c.block_type_tile_donor_type = TCAST(a[o + 14]);
  c.block_type_tile_acceptor_type = TCAST(a[o + 15]);
  c.block_type_tile_hybridization = TCAST(a[o + 16]);
  // a[o+17] is block_type_atom_is_hydrogen (unused by pairwise scorer).
  c.pair_params = TCAST(a[o + 18]);
  c.pair_polynomials = TCAST(a[o + 19]);
  c.global_params = TCAST(a[o + 20]);
  c.derived_coords = TCAST(a[o + 21]);
  c.derived_atom_inds = TCAST(a[o + 22]);
  c.max_n_blocks = int32_t(a[2].size(1));
  return c;
}

template <
    Device D,
    typename Real,
    int OutRank,
    typename Accum = Real,
    typename EnergyReal = Real>
score::lk_ball::potentials::
    LKBallCtx<Real, int32_t, D, OutRank, Accum, EnergyReal>
    bind_lk_ball_ctx(
        const Tensor& rot_coords,
        const Tensor& water_coords,
        const std::vector<Tensor>& a,
        size_t o) {
  score::lk_ball::potentials::
      LKBallCtx<Real, int32_t, D, OutRank, Accum, EnergyReal>
          c{};
  c.rot_coords = TCAST(rot_coords);
  c.water_coords = TCAST(water_coords);
  c.rot_coord_offset = TCAST(a[0]);
  c.block_ind_for_rot = TCAST(a[4]);
  c.block_type_ind_for_rot = TCAST(a[6]);
  c.rot_offset_for_block = TCAST(a[10]);
  c.pose_stack_inter_residue_connections = TCAST(a[o]);
  c.pose_stack_near_blocks = TCAST(a[o + 1]);
  c.pose_stack_inter_block_bondsep = TCAST(a[o + 2]);
  c.block_type_n_atoms = TCAST(a[o + 3]);
  c.block_type_n_interblock_bonds = TCAST(a[o + 4]);
  c.block_type_atoms_forming_chemical_bonds = TCAST(a[o + 5]);
  c.block_type_tile_n_polar_atoms = TCAST(a[o + 6]);
  c.block_type_tile_n_occluder_atoms = TCAST(a[o + 7]);
  c.block_type_tile_pol_occ_inds = TCAST(a[o + 8]);
  c.block_type_tile_lk_ball_params = TCAST(a[o + 9]);
  c.block_type_path_distance = TCAST(a[o + 10]);
  c.global_params = TCAST(a[o + 11]);
  c.max_n_blocks = int32_t(a[2].size(1));
  return c;
}

template <
    bool RequireGrad,
    bool Weighted,
    bool RotPairs,
    Device D,
    typename Real>
std::tuple<Tensor, Tensor> run_ljlk_elec_typed(
    ContextManager& mgr,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    size_t o,
    TView<int32_t, 1, D> compact_nb,
    TView<int32_t, 2, D> rot_disp,
    TView<Real, 1, D> weights,
    TView<Real, 1, D> out_grads,
    int32_t n_valid_rots) {
  constexpr bool compute_scores = !RequireGrad || !RotPairs;
  constexpr int n_scores = Weighted ? 1 : 4;
  int64_t n_atoms = rot_coords.size(0);
  int64_t n_poses = a[2].size(0);
  int64_t n_outputs = RotPairs ? rot_disp.size(1) : n_poses;
  auto output_t = RotPairs
                      ? TPack<Real, 4, D>::empty(
                            {n_scores, 1, 1, compute_scores ? n_outputs : 0})
                      : TPack<Real, 4, D>::zeros({n_scores, n_outputs, 1, 1});
  std::vector<double> cpu_tot;
  TPack<double, 1, D> cuda_tot;
  double* pose_accum = nullptr;
  if constexpr (!RotPairs) {
    if constexpr (D == Device::CPU) {
      cpu_tot.resize(size_t(n_scores) * n_outputs, 0.0);
      pose_accum = cpu_tot.data();
    } else {
      cuda_tot = TPack<double, 1, D>::zeros({n_scores * n_outputs});
      pose_accum = cuda_tot.view.data();
    }
  }
  constexpr bool wide_grad =
      RequireGrad && D == Device::CUDA && std::is_same_v<Real, float>;
  using GradReal = std::conditional_t<wide_grad, double, Real>;
  auto dV_t =
      RequireGrad
          ? (wide_grad ? TPack<Vec<Real, 3>, 2, D>::empty({n_scores, n_atoms})
                       : TPack<Vec<Real, 3>, 2, D>::zeros({n_scores, n_atoms}))
          : TPack<Vec<Real, 3>, 2, D>::empty({n_scores, 0});
  TPack<Vec<GradReal, 3>, 2, D> wide_t;
  auto grad_v = [&]() {
    if constexpr (wide_grad) {
      wide_t = TPack<Vec<GradReal, 3>, 2, D>::zeros({n_scores, n_atoms});
      return wide_t.view;
    } else {
      return dV_t.view;
    }
  }();

  score::ljlk::potentials::ljlk_elec_native_forward<
      RequireGrad,
      Weighted,
      RotPairs,
      score::common::DeviceOperations,
      D,
      Real,
      int32_t>(
      mgr,
      TCAST(rot_coords),
      TCAST(a[0]),
      TCAST(a[2]),
      TCAST(a[4]),
      TCAST(a[6]),
      TCAST(a[10]),
      TCAST(a[o]),
      TCAST(a[o + 1]),
      TCAST(a[o + 2]),
      TCAST(a[o + 3]),
      TCAST(a[o + 4]),
      TCAST(a[o + 5]),
      TCAST(a[o + 6]),
      TCAST(a[o + 7]),
      TCAST(a[o + 8]),
      TCAST(a[o + 9]),
      TCAST(a[o + 10]),
      TCAST(a[o + 11]),
      TCAST(a[o + 12]),
      TCAST(a[o + 13]),
      compact_nb,
      rot_disp,
      weights,
      out_grads,
      n_valid_rots,
      output_t.view,
      grad_v,
      pose_accum);
  if constexpr (wide_grad) {
    auto dst = dV_t.view;
    int na = int(n_atoms);
    LAUNCH_BOX_32;
    score::common::DeviceOperations<D>::template forall<launch_t>(
        mgr, n_scores * na, [=] TMOL_DEVICE_FUNC(int idx) {
          int t = idx / na, at = idx % na;
          for (int k = 0; k < 3; ++k) dst[t][at][k] = Real(grad_v[t][at][k]);
        });
  }
  return {output_t.tensor, dV_t.tensor};
}

template <Device D, typename Real>
inline Tensor nb_pose_bwd_typed(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& block_neighbors,
    const Tensor& dTdV) {
  Tensor out;
  auto& mgr = shared_ctx_mgr();
  using Int = int32_t;
  int64_t n_atoms = rot_coords.size(0);
  int64_t n_poses = a[2].size(0), max_blocks = a[2].size(1);
  TView<Int, 1, D> nb = TCAST(block_neighbors);
  if (op_id == NB_ELEC) {
    auto dV = TPack<Vec<Real, 3>, 2, D>::zeros({1, n_atoms});
    auto c = bind_elec_ctx<D, Real, 4>(rot_coords, a, 11);
    c.dTdV = TCAST(dTdV);
    c.dV_dcoords = dV.view;
    c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
        max_blocks, true, "electrostatics derivative block-pair dispatch");
    c.block_neighbors = nb;
    score::elec::potentials::elec_pose_backward_native<
        score::common::DeviceOperations,
        D,
        Real,
        Int>(mgr, c, nb, int(n_poses));
    out = dV.tensor;
  } else if (op_id == NB_LJLK) {
    auto dV = TPack<Vec<Real, 3>, 1, D>::zeros({n_atoms});
    auto c = bind_ljlk_ctx<D, Real, 4>(rot_coords, a, 11);
    c.dTdV = TCAST(dTdV);
    int64_t gs[] = {1, n_atoms}, st[] = {n_atoms, 1};
    c.dV_dcoords = TView<Vec<Real, 3>, 2, D>(dV.view.data(), gs, st);
    c.shared_compact_block_neighbors = nb;
    c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
        max_blocks, true, "LJ/LK derivative block-pair dispatch");
    score::ljlk::potentials::ljlk_backward_native<
        false,
        score::common::DeviceOperations,
        D,
        Real,
        Int>(mgr, c, int(n_poses), nb);
    out = dV.tensor;
  } else if (op_id == NB_HBOND) {
    using namespace score::hbond::potentials;
    auto dV = TPack<Vec<Real, 3>, 1, D>::zeros({n_atoms});
    auto c = bind_hbond_ctx<D, Real, 4, 1, 1>(rot_coords, a, 11);
    c.dispatch_indices = nb;
    c.output = TCAST(dTdV);
    c.dTdV = c.output;
    c.dV_dcoords = dV.view;
    c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
        max_blocks, true, "hydrogen-bond derivative block-pair dispatch");
    c.output_block_pair_energies = true;
    c.accumulate_derivs = true;
    LAUNCH_BOX_32;
    auto eval = [=] TMOL_DEVICE_FUNC(int cta) {
      SHARED_MEMORY HBondSharedMem<Real, TILE_SIZE, MAX_N_CONN, launch_t>
          shared;
      hbond_pose_eval_derivs<
          score::common::DeviceOperations,
          D,
          Real,
          Int,
          launch_t>(c, shared, cta);
    };
    score::common::sphere_overlap::launch_precomputed_block_neighbors<
        score::common::DeviceOperations,
        D,
        launch_t,
        Int>(mgr, nb, int(n_poses), int(max_blocks), eval);
    out = dV.tensor;
  } else {
    TORCH_CHECK(false, "invalid nb_pose_bwd op_id");
  }
  return out;
}

template <Device D, typename Real>
inline Tensor weighted_fused_sum_fwd_typed(
    const Tensor& lanes,
    const Tensor& weights,
    int64_t f_begin,
    int64_t f_width) {
  auto& mgr = shared_ctx_mgr();
  TView<Real, 2, D> sl = TCAST(lanes), sw = TCAST(weights);
  int nl = int(sl.size(0)), np = int(sl.size(1));
  int fb = int(f_begin), fw = int(f_width);
  auto res = TPack<Real, 1, D>::empty({np});
  auto rv = res.view;
  LAUNCH_BOX_32_OCC_AS(launch_t, 32);
  score::common::DeviceOperations<D>::template forall<launch_t>(
      mgr, np, [=] TMOL_DEVICE_FUNC(int p) {
        Real tot = 0;
        for (int l = 0; l < nl; ++l) {
          if (l == fb) {
            tot += sl[l][p];
          } else {
            int wi = l > fb ? l + fw - 1 : l;
            tot += sw[wi][0] * sl[l][p];
          }
        }
        rv[p] = tot;
      });
  return res.tensor;
}

template <Device D, typename Real>
inline Tensor weighted_fused_sum_bwd_typed(
    const Tensor& out_grad,
    const Tensor& weights,
    int64_t n_lanes,
    int64_t f_begin,
    int64_t f_width) {
  auto& mgr = shared_ctx_mgr();
  TView<Real, 1, D> og = TCAST(out_grad);
  TView<Real, 2, D> sw = TCAST(weights);
  int nl = int(n_lanes), np = int(og.size(0));
  int fb = int(f_begin), fw = int(f_width);
  auto res = TPack<Real, 2, D>::empty({nl, np});
  auto rv = res.view;
  LAUNCH_BOX_32_OCC_AS(launch_t, 32);
  score::common::DeviceOperations<D>::template forall<launch_t>(
      mgr, nl * np, [=] TMOL_DEVICE_FUNC(int idx) {
        int l = idx / np, p = idx - l * np;
        Real mul = 1;
        if (l != fb) mul = sw[l > fb ? l + fw - 1 : l][0];
        rv[l][p] = mul * og[p];
      });
  return res.tensor;
}

template <Device D>
struct NonbondedDispatch {
  static Tensor build_compact_block_neighbors(
      const Tensor& rot_coords, const std::vector<Tensor>& a, double reach);
  static std::vector<Tensor> rotamer_spheres(
      const Tensor& rot_coords, const std::vector<Tensor>& a);
  static Tensor rotamer_dispatch_page(
      const Tensor& block_spheres,
      const std::vector<Tensor>& a,
      double reach,
      int64_t cand_begin,
      int64_t cand_end);
  static Tensor ljlk_elec_rotamer_dispatch(
      const Tensor& rot_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      int64_t cand_begin,
      int64_t cand_count);
  static std::vector<Tensor> nb_pose_fwd(
      int64_t op_id,
      const Tensor& rot_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      bool output_block_pair,
      bool compute_derivs,
      bool allow_split_pairs);
  static Tensor nb_pose_bwd(
      int64_t op_id,
      const Tensor& rot_coords,
      const std::vector<Tensor>& a,
      const Tensor& block_neighbors,
      const Tensor& dTdV);
  static std::vector<Tensor> nb_rot_fwd(
      int64_t op_id,
      const Tensor& rot_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      bool output_block_pair,
      bool compute_derivs);
  static Tensor nb_rot_bwd(
      int64_t op_id,
      const Tensor& rot_coords,
      const std::vector<Tensor>& a,
      const Tensor& dispatch_indices,
      const Tensor& dTdV);
  static std::vector<Tensor> ljlk_elec_pose_fwd(
      const Tensor& rot_coords,
      const std::vector<Tensor>& a,
      const Tensor& score_weights,
      bool weighted,
      bool require_grad,
      int64_t n_valid_rots);
  static std::vector<Tensor> ljlk_elec_weighted_rot(
      const Tensor& rot_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      const Tensor& score_weights,
      const Tensor& output_gradients,
      const Tensor& shared_dispatch_indices);
  static Tensor weighted_fused_sum_fwd(
      const Tensor& lanes,
      const Tensor& weights,
      int64_t f_begin,
      int64_t f_width);
  static Tensor weighted_fused_sum_bwd(
      const Tensor& out_grad,
      const Tensor& weights,
      int64_t n_lanes,
      int64_t f_begin,
      int64_t f_width);
  static std::vector<Tensor> lk_ball_pose_fwd(
      const Tensor& rot_coords,
      const Tensor& water_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      bool output_block_pair);
  static std::vector<Tensor> lk_ball_pose_bwd(
      const Tensor& rot_coords,
      const Tensor& water_coords,
      const std::vector<Tensor>& a,
      const Tensor& block_neighbors,
      const Tensor& dTdV,
      bool block_pair_scoring,
      bool allow_split_pairs,
      const std::vector<Tensor>& water_meta);
  static std::vector<Tensor> lk_ball_rot_fwd(
      const Tensor& rot_coords,
      const Tensor& water_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      bool output_block_pair);
  static std::vector<Tensor> lk_ball_rot_bwd(
      const Tensor& rot_coords,
      const Tensor& water_coords,
      const std::vector<Tensor>& a,
      const Tensor& dispatch_indices,
      const Tensor& dTdV);
};

template <Device D>
Tensor NonbondedDispatch<D>::build_compact_block_neighbors(
    const Tensor& rot_coords, const std::vector<Tensor>& a, double reach) {
  Tensor out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    out = score::common::sphere_overlap::build_block_neighbor_indices<
              score::common::DeviceOperations,
              D,
              Real,
              int32_t>::
              f(mgr,
                TCAST(rot_coords),
                TCAST(a[0]),
                TCAST(a[1]),
                TCAST(a[2]),
                TCAST(a[3]),
                TCAST(a[4]),
                TCAST(a[5]),
                TCAST(a[6]),
                Real(reach))
                  .tensor;
  });
  return out;
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::rotamer_spheres(
    const Tensor& rot_coords, const std::vector<Tensor>& a) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    auto rs = TPack<Real, 2, D>::empty({a[0].size(0), 4});
    auto bs = TPack<Real, 3, D>::empty({a[1].size(0), a[1].size(1), 4});
    score::common::sphere_overlap::
        compute_rot_spheres<score::common::DeviceOperations, D, Real, int32_t>::
            f(mgr,
              TCAST(rot_coords),
              TCAST(a[0]),
              TCAST(a[2]),
              TCAST(a[5]),
              rs.view);
    score::common::sphere_overlap::compute_block_spheres_from_rot_spheres<
        score::common::DeviceOperations,
        D,
        Real,
        int32_t>::f(mgr, rs.view, TCAST(a[3]), TCAST(a[4]), bs.view);
    out = {rs.tensor, bs.tensor};
  });
  return out;
}

template <Device D>
Tensor NonbondedDispatch<D>::rotamer_dispatch_page(
    const Tensor& block_spheres,
    const std::vector<Tensor>& a,
    double reach,
    int64_t cand_begin,
    int64_t cand_end) {
  Tensor out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(block_spheres, [&](auto real_tag) {
    using Real = decltype(real_tag);
    out = score::common::sphere_overlap::
              rot_neighbor_indices_from_block_neighbors<
                  score::common::DeviceOperations,
                  D,
                  Real,
                  int32_t>::
                  f(mgr,
                    TCAST(a[0]),
                    TCAST(block_spheres),
                    TCAST(a[1]),
                    TCAST(a[2]),
                    TCAST(a[3]),
                    TCAST(a[4]),
                    Real(reach),
                    cand_begin,
                    cand_end < 0 ? int64_t(-1) : cand_end - cand_begin)
                      .tensor;
  });
  return out;
}

template <Device D>
Tensor NonbondedDispatch<D>::ljlk_elec_rotamer_dispatch(
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    int64_t cand_begin,
    int64_t cand_count) {
  Tensor out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    int64_t n_rots = a[0].size(0), n_poses = a[1].size(0),
            max_blocks = a[1].size(1);
    auto rs = D == Device::CPU ? TPack<Real, 2, D>::zeros({n_rots, 4})
                               : TPack<Real, 2, D>::empty({n_rots, 4});
    auto bs = D == Device::CPU
                  ? TPack<Real, 3, D>::zeros({n_poses, max_blocks, 4})
                  : TPack<Real, 3, D>::empty({n_poses, max_blocks, 4});
    score::common::sphere_overlap::
        compute_rot_spheres<score::common::DeviceOperations, D, Real, int32_t>::
            f(mgr,
              TCAST(rot_coords),
              TCAST(a[0]),
              TCAST(a[2]),
              TCAST(a[6]),
              rs.view);
    score::common::sphere_overlap::compute_block_spheres_from_rot_spheres<
        score::common::DeviceOperations,
        D,
        Real,
        int32_t>::f(mgr, rs.view, TCAST(a[3]), TCAST(a[4]), bs.view);
    out = score::common::sphere_overlap::
              rot_neighbor_indices_from_block_neighbors<
                  score::common::DeviceOperations,
                  D,
                  Real,
                  int32_t>::
                  f(mgr,
                    TCAST(a[1]),
                    bs.view,
                    TCAST(a[3]),
                    TCAST(a[4]),
                    rs.view,
                    TCAST(a[5]),
                    Real(max_dis),
                    cand_begin,
                    cand_count)
                      .tensor;
  });
  return out;
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::nb_pose_fwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair,
    bool compute_derivs,
    bool allow_split_pairs) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    using Int = int32_t;
    int64_t n_atoms = rot_coords.size(0);
    int64_t n_poses = a[2].size(0), max_blocks = a[2].size(1);
    int64_t n_rots = a[0].size(0);
    bool accum_derivs = compute_derivs && !output_block_pair;
    if (op_id == NB_ELEC) {
      auto nb =
          resolve_pose_nb<D, Real>(mgr, rot_coords, a, a[21], Real(max_dis));
      auto dV = accum_derivs ? TPack<Vec<Real, 3>, 2, D>::zeros({1, n_atoms})
                             : TPack<Vec<Real, 3>, 2, D>::empty({1, 0});
      auto sc =
          output_block_pair
              ? TPack<Real, 4, D>::zeros({1, n_poses, max_blocks, max_blocks})
              : TPack<Real, 4, D>::zeros({1, n_poses, 1, 1});
      auto c = bind_elec_ctx<D, Real, 4>(rot_coords, a, 11);
      c.output = sc.view;
      c.dV_dcoords = dV.view;
      c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
          max_blocks, true, "electrostatics block-pair dispatch");
      c.output_block_pair_energies = output_block_pair;
      c.block_neighbors = nb.view;
      score::elec::potentials::elec_pose_forward_native<
          score::common::DeviceOperations,
          D,
          Real,
          Int>(mgr, c, nb.view, int(n_poses), compute_derivs);
      out = {sc.tensor, dV.tensor, nb.tensor};
    } else if (op_id == NB_LJLK) {
      auto nb =
          resolve_pose_nb<D, Real>(mgr, rot_coords, a, a[23], Real(max_dis));
      auto dV = accum_derivs ? TPack<Vec<Real, 3>, 2, D>::zeros({3, n_atoms})
                             : TPack<Vec<Real, 3>, 2, D>::empty({3, 0});
      auto sc =
          output_block_pair
              ? TPack<Real, 4, D>::zeros({3, n_poses, max_blocks, max_blocks})
              : TPack<Real, 4, D>::zeros({3, n_poses, 1, 1});
      std::vector<double> cpu_tot;
      if constexpr (D == Device::CPU)
        if (!output_block_pair) cpu_tot.resize(size_t(3) * n_poses, 0.0);
      auto c = bind_ljlk_ctx<D, Real, 4>(rot_coords, a, 11);
      c.shared_compact_block_neighbors = nb.view;
      c.output = sc.view;
      c.dV_dcoords = dV.view;
      c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
          max_blocks, true, "LJ/LK block-pair dispatch");
      c.output_block_pair_energies = output_block_pair;
      c.require_gradient = compute_derivs;
      c.max_dis = Real(max_dis);
      score::ljlk::potentials::ljlk_pose_forward_native<
          score::common::DeviceOperations,
          D,
          Real,
          Int>(mgr, c, nb.view, int(n_poses), cpu_tot.data());
      out = {sc.tensor, dV.tensor, nb.tensor};
    } else if (op_id == NB_HBOND) {
      using namespace score::hbond::potentials;
      auto nb = resolve_pose_nb_with_n_atoms<D, Real>(
          mgr, rot_coords, a, a[14], a[34], Real(hbond_neighbor_reach()));
      auto tup = score::common::with_pose_energy_accumulation<D, Real>(
          output_block_pair, [&](auto prec) {
            using EReal = decltype(prec);
            auto dV = accum_derivs
                          ? TPack<Vec<EReal, 3>, 2, D>::zeros({1, n_atoms})
                          : TPack<Vec<EReal, 3>, 2, D>::empty({1, 0});
            auto sc = output_block_pair
                          ? TPack<EReal, 4, D>::zeros(
                                {1, n_poses, max_blocks, max_blocks})
                          : TPack<EReal, 4, D>::zeros({1, n_poses, 1, 1});
            auto c = bind_hbond_ctx<D, Real, 4, 1, 2, EReal, EReal>(
                rot_coords, a, 11);
            c.dispatch_indices = nb.view;
            c.output = sc.view;
            c.dV_dcoords = dV.view;
            if constexpr (std::is_same_v<EReal, Real>) c.dTdV = sc.view;
            c.max_n_upper_triangle_inds =
                score::common::checked_triangular_size(
                    max_blocks, true, "hydrogen-bond block-pair dispatch");
            c.output_block_pair_energies = output_block_pair;
            c.accumulate_derivs = accum_derivs;
            LAUNCH_BOX_32;
            auto launch = [&](auto eval) {
              score::common::sphere_overlap::launch_precomputed_block_neighbors<
                  score::common::DeviceOperations,
                  D,
                  launch_t,
                  Int>(mgr, nb.view, int(n_poses), int(max_blocks), eval);
            };
            launch_hbond_pose<score::common::DeviceOperations, D, Real, Int>(
                c,
                int(n_poses),
                int(n_rots),
                int(nb.view.size(0) - 1),
                allow_split_pairs,
                launch);
            return std::make_tuple(
                sc.template cast<Real>().tensor,
                dV.template cast<Vec<Real, 3>>().tensor);
          });
      out = {std::get<0>(tup), std::get<1>(tup), nb.tensor};
    } else {
      TORCH_CHECK(false, "invalid nb_pose_fwd op_id");
    }
  });
  return out;
}

template <Device D>
Tensor NonbondedDispatch<D>::nb_pose_bwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& block_neighbors,
    const Tensor& dTdV) {
  Tensor out;
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    out = nb_pose_bwd_typed<D, decltype(real_tag)>(
        op_id, rot_coords, a, block_neighbors, dTdV);
  });
  return out;
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::nb_rot_fwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair,
    bool compute_derivs) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    using Int = int32_t;
    int64_t n_atoms = rot_coords.size(0), n_poses = a[2].size(0);
    if (op_id == NB_ELEC) {
      auto disp = resolve_rot_dispatch<D, Real>(
          mgr, rot_coords, a, a[14], a[22], Real(max_dis));
      auto dV = TPack<Vec<Real, 3>, 2, D>::empty({1, 0});
      auto sc = output_block_pair
                    ? TPack<Real, 2, D>::zeros({1, disp.view.size(1)})
                    : TPack<Real, 2, D>::zeros({1, n_poses});
      auto c = bind_elec_ctx<D, Real, 2>(rot_coords, a, 12);
      c.dispatch_indices = disp.view;
      c.output = sc.view;
      c.output_block_pair_energies = output_block_pair;
      score::elec::potentials::elec_rotamer_forward_native<
          score::common::DeviceOperations,
          D,
          Real,
          Int>(mgr, c);
      out = {sc.tensor, dV.tensor, disp.tensor};
    } else if (op_id == NB_LJLK) {
      auto disp = resolve_rot_dispatch<D, Real>(
          mgr, rot_coords, a, a[14], Tensor(), Real(max_dis));
      auto dV = TPack<Vec<Real, 3>, 2, D>::empty({3, 0});
      auto sc = output_block_pair
                    ? TPack<Real, 2, D>::zeros({3, disp.view.size(1)})
                    : TPack<Real, 2, D>::zeros({3, n_poses});
      auto c = bind_ljlk_ctx<D, Real, 2>(rot_coords, a, 12);
      c.dispatch_indices = disp.view;
      c.output = sc.view;
      c.output_block_pair_energies = true;
      c.max_dis = Real(max_dis);
      score::ljlk::potentials::ljlk_rotamer_forward_native<
          score::common::DeviceOperations,
          D,
          Real,
          Int>(mgr, c);
      out = {sc.tensor, dV.tensor, disp.tensor};
    } else if (op_id == NB_HBOND) {
      using namespace score::hbond::potentials;
      auto disp = resolve_rot_dispatch<D, Real>(
          mgr, rot_coords, a, a[15], a[35], Real(hbond_neighbor_reach()));
      auto dV = compute_derivs ? TPack<Vec<Real, 3>, 2, D>::zeros({1, n_atoms})
                               : TPack<Vec<Real, 3>, 2, D>::empty({1, 0});
      auto sc = output_block_pair
                    ? TPack<Real, 2, D>::zeros({1, disp.view.size(1)})
                    : TPack<Real, 2, D>::zeros({1, n_poses});
      auto c = bind_hbond_ctx<D, Real, 2, 2, 2>(rot_coords, a, 12);
      c.dispatch_indices = disp.view;
      c.output = sc.view;
      c.dV_dcoords = dV.view;
      c.dTdV = sc.view;
      c.output_block_pair_energies = output_block_pair;
      c.accumulate_derivs = compute_derivs;
      launch_hbond_rotamer<
          false,
          score::common::DeviceOperations,
          D,
          Real,
          Int>(mgr, c, compute_derivs);
      out = {sc.tensor, dV.tensor, disp.tensor};
    } else {
      TORCH_CHECK(false, "invalid nb_rot_fwd op_id");
    }
  });
  return out;
}

template <Device D>
Tensor NonbondedDispatch<D>::nb_rot_bwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& dispatch_indices,
    const Tensor& dTdV) {
  Tensor out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    using Int = int32_t;
    int64_t n_atoms = rot_coords.size(0), n_poses = a[2].size(0);
    if (op_id == NB_ELEC) {
      using GReal = std::conditional_t<
          D == Device::CUDA && std::is_same_v<Real, float>,
          double,
          Real>;
      auto dV = TPack<Vec<GReal, 3>, 2, D>::zeros({1, n_atoms});
      auto c = bind_elec_ctx<D, Real, 2, GReal>(rot_coords, a, 12);
      c.dispatch_indices = TCAST(dispatch_indices);
      c.dTdV = TCAST(dTdV);
      c.dV_dcoords = dV.view;
      score::elec::potentials::elec_rotamer_backward_native<
          score::common::DeviceOperations,
          D,
          Real,
          Int>(mgr, c);
      out = dV.template cast<Vec<Real, 3>>().tensor;
    } else if (op_id == NB_LJLK) {
      auto dV = TPack<Vec<Real, 3>, 1, D>::zeros({n_atoms});
      auto c = bind_ljlk_ctx<D, Real, 2>(rot_coords, a, 12);
      c.dispatch_indices = TCAST(dispatch_indices);
      c.dTdV = TCAST(dTdV);
      int64_t gs[] = {1, n_atoms}, st[] = {n_atoms, 1};
      c.dV_dcoords = TView<Vec<Real, 3>, 2, D>(dV.view.data(), gs, st);
      score::ljlk::potentials::ljlk_backward_native<
          true,
          score::common::DeviceOperations,
          D,
          Real,
          Int>(mgr, c, int(n_poses));
      out = dV.tensor;
    } else if (op_id == NB_HBOND) {
      using namespace score::hbond::potentials;
      auto dV = TPack<Vec<Real, 3>, 1, D>::zeros({n_atoms});
      auto c = bind_hbond_ctx<D, Real, 2, 2, 1>(rot_coords, a, 12);
      c.dispatch_indices = TCAST(dispatch_indices);
      c.output = TCAST(dTdV);
      c.dTdV = c.output;
      c.dV_dcoords = dV.view;
      c.output_block_pair_energies = true;
      c.accumulate_derivs = true;
      launch_hbond_rotamer<true, score::common::DeviceOperations, D, Real, Int>(
          mgr, c);
      out = dV.tensor;
    } else {
      TORCH_CHECK(false, "invalid nb_rot_bwd op_id");
    }
  });
  return out;
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::ljlk_elec_pose_fwd(
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& score_weights,
    bool weighted,
    bool require_grad,
    int64_t n_valid_rots) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    auto empty_d = TPack<int32_t, 2, D>::empty({0, 0});
    auto empty_w = TPack<Real, 1, D>::empty({0});
    TView<int32_t, 1, D> nb = TCAST(a[25]);
    TView<Real, 1, D> wv =
        weighted ? TView<Real, 1, D>(TCAST(score_weights)) : empty_w.view;
    auto run = [&](auto rg_tag, auto w_tag) {
      return run_ljlk_elec_typed<
          decltype(rg_tag)::value,
          decltype(w_tag)::value,
          false,
          D,
          Real>(
          mgr,
          rot_coords,
          a,
          11,
          nb,
          empty_d.view,
          wv,
          empty_w.view,
          int32_t(n_valid_rots));
    };
    std::tuple<Tensor, Tensor> res;
    if (weighted) {
      res = require_grad ? run(std::true_type{}, std::true_type{})
                         : run(std::false_type{}, std::true_type{});
    } else {
      res = require_grad ? run(std::true_type{}, std::false_type{})
                         : run(std::false_type{}, std::false_type{});
    }
    Tensor sc = std::get<0>(res);
    sc = sc.reshape({sc.size(0), sc.size(1)});
    out = {sc, std::get<1>(res)};
  });
  return out;
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::ljlk_elec_weighted_rot(
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    const Tensor& score_weights,
    const Tensor& output_gradients,
    const Tensor& shared_dispatch_indices) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    auto disp = resolve_rot_dispatch<D, Real>(
        mgr, rot_coords, a, a[14], shared_dispatch_indices, Real(max_dis));
    auto empty_nb = TPack<int32_t, 1, D>::empty({0});
    TView<Real, 1, D> wv = TCAST(score_weights);
    TView<Real, 1, D> og = TCAST(output_gradients);
    bool bwd = shared_dispatch_indices.size(0) == 3 && og.size(0) != 0;
    auto res =
        bwd ? run_ljlk_elec_typed<true, true, true, D, Real>(
                  mgr, rot_coords, a, 12, empty_nb.view, disp.view, wv, og, -1)
            : run_ljlk_elec_typed<false, true, true, D, Real>(
                  mgr, rot_coords, a, 12, empty_nb.view, disp.view, wv, og, -1);
    Tensor sc = std::get<0>(res).squeeze(1).squeeze(1);
    Tensor dV = std::get<1>(res).squeeze(0);
    out = {sc, disp.tensor, dV};
  });
  return out;
}

template <Device D>
Tensor NonbondedDispatch<D>::weighted_fused_sum_fwd(
    const Tensor& lanes,
    const Tensor& weights,
    int64_t f_begin,
    int64_t f_width) {
  Tensor out;
  dispatch_float_dev<D>(lanes, [&](auto real_tag) {
    out = weighted_fused_sum_fwd_typed<D, decltype(real_tag)>(
        lanes, weights, f_begin, f_width);
  });
  return out;
}

template <Device D>
Tensor NonbondedDispatch<D>::weighted_fused_sum_bwd(
    const Tensor& out_grad,
    const Tensor& weights,
    int64_t n_lanes,
    int64_t f_begin,
    int64_t f_width) {
  Tensor out;
  dispatch_float_dev<D>(out_grad, [&](auto real_tag) {
    out = weighted_fused_sum_bwd_typed<D, decltype(real_tag)>(
        out_grad, weights, n_lanes, f_begin, f_width);
  });
  return out;
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::lk_ball_pose_fwd(
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    using Int = int32_t;
    using Accum = std::conditional_t<
        D == Device::CUDA && std::is_same_v<Real, float>,
        double,
        Real>;
    using namespace score::lk_ball::potentials;
    int64_t n_poses = a[7].size(0), max_blocks = a[2].size(1);
    auto nb = resolve_pose_nb_with_n_atoms<D, Real>(
        mgr, rot_coords, a, a[14], a[23], Real(max_dis));
    auto sc =
        output_block_pair
            ? TPack<Accum, 4, D>::zeros(
                  {n_lk_ball_score_types, n_poses, max_blocks, max_blocks})
            : TPack<Accum, 4, D>::zeros({n_lk_ball_score_types, n_poses, 1, 1});
    auto c = bind_lk_ball_ctx<D, Real, 4, Real, Accum>(
        rot_coords, water_coords, a, 11);
    c.output = sc.view;
    c.n_block_pairs = score::common::checked_triangular_size(
        max_blocks, true, "LK-ball block-pair dispatch");
    c.output_block_pair_energies = output_block_pair;
    c.block_neighbors = nb.view;
    LAUNCH_BOX_32_OCC(16);
    auto eval = lk_ball_pose_evaluator<
        false,
        score::common::DeviceOperations,
        D,
        Real,
        Int,
        launch_t>(c);
#ifdef __NVCC__
    if constexpr (D == Device::CUDA) {
      launch_lk_ball_compact_pose_pair_workgroups<
          score::common::DeviceOperations,
          D,
          launch_t,
          Int>(
          mgr,
          nb.view,
          int(n_poses),
          int(max_blocks),
          eval,
          !output_block_pair);
    } else {
      score::common::sphere_overlap::launch_precomputed_block_neighbors<
          score::common::DeviceOperations,
          D,
          launch_t,
          Int>(mgr, nb.view, int(n_poses), int(max_blocks), eval);
    }
#else
    score::common::sphere_overlap::launch_precomputed_block_neighbors<
        score::common::DeviceOperations, D, launch_t, Int>(
        mgr, nb.view, int(n_poses), int(max_blocks), eval);
#endif
    out = {sc.template cast<Real>().tensor, nb.tensor};
  });
  return out;
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::lk_ball_pose_bwd(
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    const Tensor& block_neighbors,
    const Tensor& dTdV,
    bool block_pair_scoring,
    bool allow_split_pairs,
    const std::vector<Tensor>& water_meta) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    using Int = int32_t;
    using Accum = std::conditional_t<
        D == Device::CUDA && std::is_same_v<Real, float>,
        double,
        Real>;
    using namespace score::lk_ball::potentials;
    int64_t n_poses = a[7].size(0), max_blocks = a[2].size(1);
    int64_t n_atoms = water_coords.size(0);
    auto dP = TPack<Vec<Accum, 3>, 1, D>::zeros({n_atoms});
    auto dW = TPack<Vec<Accum, 3>, 2, D>::zeros({n_atoms, lk_max_n_water});
    TView<Int, 1, D> nb = TCAST(block_neighbors);
    auto c =
        bind_lk_ball_ctx<D, Real, 4, Accum>(rot_coords, water_coords, a, 11);
    c.block_neighbors = nb;
    c.dTdV = TCAST(dTdV);
    c.dV_d_pose_coords = dP.view;
    c.dV_d_water_coords = dW.view;
    c.n_block_pairs = score::common::checked_triangular_size(
        max_blocks, true, "LK-ball derivative block-pair dispatch");
    c.block_pair_scoring = block_pair_scoring;
    c.output_block_pair_energies = false;
    if constexpr (D == Device::CUDA && std::is_same_v<Real, float>) {
      if (!water_meta.empty()) {
        TORCH_CHECK(water_meta.size() == 34, "Invalid LK-ball water metadata");
        WaterGenCtxT<score::common::TViewBinder<D>::template View, Real, Int>
            wctx{};
        constexpr int order[] = {0,  1,  6,  5,  7,  3,  4,  12, 11, 13,
                                 14, 15, 16, 17, 18, 19, 28, 20, 21, 22,
                                 23, 24, 25, 26, 27, 29, 30, 31, 32, 33};
        int field = 0;
        wctx.visit_views(
            [&](auto& view) { view = TCAST(water_meta[order[field++]]); });
        wctx.n_rots_total = int32_t(wctx.rot_coord_offset.size(0));
        lk_ball_score_water_backward<
            false,
            score::common::DeviceOperations,
            D,
            Real,
            Int>(mgr, c, wctx, nb, int(n_poses), allow_split_pairs);
        out = {dP.template cast<Vec<Real, 3>>().tensor, Tensor()};
        return;
      }
    }
    lk_ball_pose_native<true, score::common::DeviceOperations, D, Real, Int>(
        mgr, c, nb, int(n_poses), allow_split_pairs);
    out = {
        dP.template cast<Vec<Real, 3>>().tensor,
        dW.template cast<Vec<Real, 3>>().tensor};
  });
  return out;
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::lk_ball_rot_fwd(
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    using Int = int32_t;
    using Accum = std::conditional_t<
        D == Device::CUDA && std::is_same_v<Real, float>,
        double,
        Real>;
    using namespace score::lk_ball::potentials;
    int64_t n_poses = a[7].size(0);
    auto disp = resolve_rot_dispatch<D, Real>(
        mgr, rot_coords, a, a[15], a[24], Real(max_dis));
    auto sc = output_block_pair
                  ? TPack<Accum, 2, D>::zeros(
                        {n_lk_ball_score_types, disp.view.size(1)})
                  : TPack<Accum, 2, D>::zeros({n_lk_ball_score_types, n_poses});
    auto c = bind_lk_ball_ctx<D, Real, 2, Real, Accum>(
        rot_coords, water_coords, a, 12);
    c.dispatch_indices = disp.view;
    c.output = sc.view;
    c.output_block_pair_energies = output_block_pair;
    lk_ball_rotamer_native<
        false,
        score::common::DeviceOperations,
        D,
        Real,
        Int>(mgr, c);
    out = {sc.template cast<Real>().tensor, disp.tensor};
  });
  return out;
}

template <Device D>
std::vector<Tensor> NonbondedDispatch<D>::lk_ball_rot_bwd(
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    const Tensor& dispatch_indices,
    const Tensor& dTdV) {
  std::vector<Tensor> out;
  auto& mgr = shared_ctx_mgr();
  dispatch_float_dev<D>(rot_coords, [&](auto real_tag) {
    using Real = decltype(real_tag);
    using Int = int32_t;
    using Accum = std::conditional_t<
        D == Device::CUDA && std::is_same_v<Real, float>,
        double,
        Real>;
    using namespace score::lk_ball::potentials;
    int64_t n_atoms = rot_coords.size(0);
    auto dP = TPack<Vec<Accum, 3>, 1, D>::zeros({n_atoms});
    auto dW = TPack<Vec<Accum, 3>, 2, D>::zeros({n_atoms, lk_max_n_water});
    auto c =
        bind_lk_ball_ctx<D, Real, 2, Accum>(rot_coords, water_coords, a, 12);
    c.dispatch_indices = TCAST(dispatch_indices);
    TView<Real, 2, D> dv = TCAST(dTdV);
    int64_t ws[] = {4, dv.size(1), 1, 1},
            wst[] = {dv.stride(0), dv.stride(1), 1, 1};
    c.dTdV = TView<Real, 4, D>(dv.data(), ws, wst);
    c.dV_d_pose_coords = dP.view;
    c.dV_d_water_coords = dW.view;
    lk_ball_rotamer_native<true, score::common::DeviceOperations, D, Real, Int>(
        mgr, c);
    out = {
        dP.template cast<Vec<Real, 3>>().tensor,
        dW.template cast<Vec<Real, 3>>().tensor};
  });
  return out;
}

}  // namespace tmol::torch_bridge
