// Unified Apple Metal (MPS) dispatch unit (replaces 8 per-term .mps.cpp files).
#include <tmol/backends/metal/mps_dispatch.hh>
#include <tmol/backends/metal/score/common/device_operations.mps.host.impl.hh>
#include <tmol/backends/metal/score/common/mps_launch.hh>
#include <tmol/backends/torch/torch_common.hh>

#include <tmol/backends/metal/pack/compiled/annealer.mps.impl.hh>
#include <tmol/backends/metal/pack/compiled/streaming_interaction_graph_mps_kernels_source.h>
#include <tmol/backends/metal/score/elec/potentials/elec_mps_kernels_source.h>
#include <tmol/backends/metal/score/hbond/potentials/gen_hbond_bases_mps_kernels_source.h>
#include <tmol/backends/metal/score/hbond/potentials/hbond_mps_kernels_source.h>
#include <tmol/backends/metal/score/ljlk/potentials/ljlk_elec_mps_kernels_source.h>
#include <tmol/backends/metal/score/ljlk/potentials/ljlk_mps_kernels_source.h>
#include <tmol/backends/metal/score/lk_ball/potentials/gen_pose_waters_mps_kernels_source.h>
#include <tmol/backends/metal/score/lk_ball/potentials/lk_ball_mps_kernels_source.h>

#include <tmol/pack/compiled/streaming_interaction_graph_kernels.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/pose_total_reduce.hh>
#include <tmol/score/common/sphere_overlap.impl.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/elec/potentials/elec_ctx.hh>
#include <tmol/score/elec/potentials/params.hh>
#include <tmol/score/hbond/potentials/gen_hbond_bases_ctx.hh>
#include <tmol/score/hbond/potentials/hbond_ctx_tensor.hh>
#include <tmol/score/hbond/potentials/native_hbond_pose.hh>
#include <tmol/score/hbond/potentials/params.hh>
#include <tmol/score/ljlk/potentials/ljlk_ctx.hh>
#include <tmol/score/ljlk/potentials/ljlk_elec_ctx.hh>
#include <tmol/score/ljlk/potentials/params.hh>
#include <tmol/score/lk_ball/potentials/constants.hh>
#include <tmol/score/lk_ball/potentials/gen_pose_waters_ctx.hh>
#include <tmol/score/lk_ball/potentials/lk_ball_ctx.hh>
#include <tmol/score/lk_ball/potentials/params.hh>

namespace tmol::torch_bridge {

namespace {
constexpr Device D = Device::MPS;
using Ops = score::common::DeviceOperations<D>;
using Real = float;
using Int = int32_t;

void check_mps_f32(const Tensor& t, const char* name) {
  TORCH_CHECK(
      t.scalar_type() == tmol::native::ScalarType::Float,
      "tmol Metal backend supports float32 only in ",
      name);
}

TPack<Int, 1, D> mps_resolve_pose_nb(
    ContextManager& mgr,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& n_atoms_t,
    const Tensor& shared_nb,
    Real reach) {
  TPack<Int, 1, D> nb(shared_nb);
  if (nb.view.size(0) == 0) {
    nb = score::common::sphere_overlap::build_block_neighbor_indices<
        score::common::DeviceOperations,
        D,
        Real,
        Int>::
        f(mgr,
          TCAST(rot_coords),
          TCAST(a[0]),
          TCAST(a[3]),
          TCAST(a[4]),
          TCAST(a[5]),
          TCAST(a[6]),
          TCAST(n_atoms_t),
          TPack<Int, 2, D>::empty({0, 0}).view,
          reach);
  }
  return nb;
}

TPack<Int, 2, D> mps_resolve_rot_dispatch(
    ContextManager& mgr,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& n_atoms_t,
    const Tensor& shared_disp,
    Real reach,
    int64_t cand_begin = 0,
    int64_t cand_count = -1) {
  if (shared_disp.defined() && shared_disp.size(0) == 3)
    return TPack<Int, 2, D>(shared_disp);
  int64_t n_rots = a[0].size(0);
  int64_t n_poses = a[3].size(0), max_blocks = a[3].size(1);
  auto rs = TPack<Real, 2, D>::empty({n_rots, 4});
  auto bs = TPack<Real, 3, D>::empty({n_poses, max_blocks, 4});
  score::common::sphere_overlap::
      compute_rot_spheres<score::common::DeviceOperations, D, Real, Int>::f(
          mgr,
          TCAST(rot_coords),
          TCAST(a[0]),
          TCAST(a[6]),
          TCAST(n_atoms_t),
          rs.view);
  score::common::sphere_overlap::compute_block_spheres_from_rot_spheres<
      score::common::DeviceOperations,
      D,
      Real,
      Int>::f(mgr, rs.view, TCAST(a[9]), TCAST(a[10]), bs.view);
  return score::common::sphere_overlap::
      rot_neighbor_indices_from_block_neighbors<
          score::common::DeviceOperations,
          D,
          Real,
          Int>::
          f(mgr,
            TCAST(a[3]),
            bs.view,
            TCAST(a[9]),
            TCAST(a[10]),
            rs.view,
            TCAST(a[11]),
            reach,
            cand_begin,
            cand_count);
}

template <int OutRank>
score::elec::potentials::
    ElecCtxT<score::common::TViewBinder<D>::template View, Real, Int, OutRank>
    mps_elec_ctx(
        const Tensor& rot_coords, const std::vector<Tensor>& a, size_t o) {
  score::elec::potentials::
      ElecCtxT<score::common::TViewBinder<D>::template View, Real, Int, OutRank>
          c{};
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
  c.max_n_blocks = Int(a[2].size(1));
  return c;
}

template <int OutRank>
score::ljlk::potentials::
    LJLKCtxT<score::common::TViewBinder<D>::template View, Real, Int, OutRank>
    mps_ljlk_ctx(
        const Tensor& rot_coords, const std::vector<Tensor>& a, size_t o) {
  score::ljlk::potentials::
      LJLKCtxT<score::common::TViewBinder<D>::template View, Real, Int, OutRank>
          c{};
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
  c.block_type_atom_types = TCAST(a[o + 5]);
  c.block_type_n_interblock_bonds = TCAST(a[o + 6]);
  c.block_type_atoms_forming_chemical_bonds = TCAST(a[o + 7]);
  c.block_type_path_distance = TCAST(a[o + 8]);
  c.block_type_all_atoms_ligand_typed = TCAST(a[o + 9]);
  c.type_params = TCAST(a[o + 10]);
  c.global_params = TCAST(a[o + 11]);
  c.max_n_blocks = Int(a[2].size(1));
  return c;
}

template <int OutRank, int DispRank, int DerivRank>
score::hbond::potentials::HBondCtx<Real, Int, D, OutRank, DispRank, DerivRank>
mps_hbond_ctx(
    const Tensor& rot_coords, const std::vector<Tensor>& a, size_t o) {
  score::hbond::potentials::HBondCtx<Real, Int, D, OutRank, DispRank, DerivRank>
      c{};
  c.rot_coords = TCAST(rot_coords);
  c.rot_coord_offset = TCAST(a[0]);
  c.block_ind_for_rot = TCAST(a[4]);
  c.block_type_ind_for_rot = TCAST(a[6]);
  c.rot_offset_for_block = TCAST(a[10]);
  c.pose_stack_near_blocks = TCAST(a[o + 1]);
  c.pose_stack_inter_block_bondsep = TCAST(a[o + 2]);
  c.block_type_n_atoms = TCAST(a[o + 3]);
  c.block_type_n_interblock_bonds = TCAST(a[o + 4]);
  c.block_type_atoms_forming_chemical_bonds = TCAST(a[o + 5]);
  c.block_type_path_distance = TCAST(a[o + 9]);
  c.block_type_tile_n_donH = TCAST(a[o + 10]);
  c.block_type_tile_n_acc = TCAST(a[o + 11]);
  c.block_type_tile_donH_inds = TCAST(a[o + 12]);
  c.block_type_tile_acc_inds = TCAST(a[o + 13]);
  c.block_type_tile_donor_type = TCAST(a[o + 14]);
  c.block_type_tile_acceptor_type = TCAST(a[o + 15]);
  c.block_type_tile_hybridization = TCAST(a[o + 16]);
  c.pair_params = TCAST(a[o + 18]);
  c.pair_polynomials = TCAST(a[o + 19]);
  c.global_params = TCAST(a[o + 20]);
  c.derived_coords = TCAST(a[o + 21]);
  c.derived_atom_inds = TCAST(a[o + 22]);
  c.max_n_blocks = Int(a[2].size(1));
  return c;
}

template <int OutRank>
score::lk_ball::potentials::
    LKBallCtxT<score::common::TViewBinder<D>::template View, Real, Int, OutRank>
    mps_lk_ball_ctx(
        const Tensor& rot_coords,
        const Tensor& water_coords,
        const std::vector<Tensor>& a,
        size_t o) {
  score::lk_ball::potentials::LKBallCtxT<
      score::common::TViewBinder<D>::template View,
      Real,
      Int,
      OutRank>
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
  c.max_n_blocks = Int(a[2].size(1));
  return c;
}
}  // namespace

Tensor MpsDispatch::build_compact_block_neighbors(
    const Tensor& rot_coords, const std::vector<Tensor>& a, double reach) {
  check_mps_f32(rot_coords, "build_compact_block_neighbors");
  return score::common::sphere_overlap::build_block_neighbor_indices<
             score::common::DeviceOperations,
             D,
             Real,
             Int>::
      f(shared_ctx_mgr(),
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
}

std::vector<Tensor> MpsDispatch::rotamer_spheres(
    const Tensor& rot_coords, const std::vector<Tensor>& a) {
  check_mps_f32(rot_coords, "rotamer_spheres");
  auto& mgr = shared_ctx_mgr();
  auto rs = TPack<Real, 2, D>::empty({a[0].size(0), 4});
  auto bs = TPack<Real, 3, D>::empty({a[1].size(0), a[1].size(1), 4});
  score::common::sphere_overlap::
      compute_rot_spheres<score::common::DeviceOperations, D, Real, Int>::f(
          mgr,
          TCAST(rot_coords),
          TCAST(a[0]),
          TCAST(a[2]),
          TCAST(a[5]),
          rs.view);
  score::common::sphere_overlap::compute_block_spheres_from_rot_spheres<
      score::common::DeviceOperations,
      D,
      Real,
      Int>::f(mgr, rs.view, TCAST(a[3]), TCAST(a[4]), bs.view);
  return {rs.tensor, bs.tensor};
}

Tensor MpsDispatch::rotamer_dispatch_page(
    const Tensor& block_spheres,
    const std::vector<Tensor>& a,
    double reach,
    int64_t cand_begin,
    int64_t cand_end) {
  check_mps_f32(block_spheres, "rotamer_dispatch_page");
  return score::common::sphere_overlap::
      rot_neighbor_indices_from_block_neighbors<
             score::common::DeviceOperations,
             D,
             Real,
             Int>::
          f(shared_ctx_mgr(),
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
}

Tensor MpsDispatch::ljlk_elec_rotamer_dispatch(
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    int64_t cand_begin,
    int64_t cand_count) {
  check_mps_f32(rot_coords, "ljlk_elec_rotamer_dispatch");
  auto& mgr = shared_ctx_mgr();
  auto rs = TPack<Real, 2, D>::empty({a[0].size(0), 4});
  auto bs = TPack<Real, 3, D>::empty({a[1].size(0), a[1].size(1), 4});
  score::common::sphere_overlap::
      compute_rot_spheres<score::common::DeviceOperations, D, Real, Int>::f(
          mgr,
          TCAST(rot_coords),
          TCAST(a[0]),
          TCAST(a[2]),
          TCAST(a[6]),
          rs.view);
  score::common::sphere_overlap::compute_block_spheres_from_rot_spheres<
      score::common::DeviceOperations,
      D,
      Real,
      Int>::f(mgr, rs.view, TCAST(a[3]), TCAST(a[4]), bs.view);
  return score::common::sphere_overlap::
      rot_neighbor_indices_from_block_neighbors<
             score::common::DeviceOperations,
             D,
             Real,
             Int>::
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
}

std::vector<Tensor> MpsDispatch::nb_pose_fwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair,
    bool compute_derivs,
    bool /*allow_split_pairs*/) {
  check_mps_f32(rot_coords, "nb_pose_fwd");
  auto& mgr = shared_ctx_mgr();
  int64_t n_atoms = rot_coords.size(0);
  int64_t n_poses = a[2].size(0), max_blocks = a[2].size(1);
  bool accum_derivs = compute_derivs && !output_block_pair;
  bool cell_red = !output_block_pair;
  if (op_id == 0) {
    auto nb =
        mps_resolve_pose_nb(mgr, rot_coords, a, a[13], a[21], Real(max_dis));
    auto dV = accum_derivs ? TPack<Vec<Real, 3>, 2, D>::zeros({1, n_atoms})
                           : TPack<Vec<Real, 3>, 2, D>::empty({1, 0});
    auto sc =
        output_block_pair
            ? TPack<Real, 4, D>::zeros({1, n_poses, max_blocks, max_blocks})
            : TPack<Real, 4, D>::zeros({1, n_poses, 1, 1});
    auto cells =
        cell_red
            ? TPack<Real, 4, D>::zeros({1, n_poses, max_blocks, max_blocks})
            : TPack<Real, 4, D>{};
    auto c = mps_elec_ctx<4>(rot_coords, a, 11);
    c.output = cell_red ? cells.view : sc.view;
    c.dV_dcoords = dV.view;
    c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
        max_blocks, true, "electrostatics block-pair dispatch");
    c.output_block_pair_energies = true;
    c.block_neighbors = nb.view;
    score::common::sphere_overlap::mps_launch_block_neighbors<D>(
        TMOL_MPS_SOURCE(kElecMetalShaderSource),
        accum_derivs ? "elec_eval_energies_f32"
                     : "elec_eval_energies_by_block_2_f32",
        c,
        nb.view);
    if (cell_red)
      score::common::
          pose_total_reduce<score::common::DeviceOperations, D, Real>::f(
              mgr, cells.view, sc.view);
    return {sc.tensor, dV.tensor, nb.tensor};
  }
  if (op_id == 1) {
    auto nb =
        mps_resolve_pose_nb(mgr, rot_coords, a, a[13], a[23], Real(max_dis));
    auto dV = accum_derivs ? TPack<Vec<Real, 3>, 2, D>::zeros({3, n_atoms})
                           : TPack<Vec<Real, 3>, 2, D>::empty({3, 0});
    auto sc =
        output_block_pair
            ? TPack<Real, 4, D>::zeros({3, n_poses, max_blocks, max_blocks})
            : TPack<Real, 4, D>::zeros({3, n_poses, 1, 1});
    auto cells =
        cell_red
            ? TPack<Real, 4, D>::zeros({3, n_poses, max_blocks, max_blocks})
            : TPack<Real, 4, D>{};
    auto c = mps_ljlk_ctx<4>(rot_coords, a, 11);
    c.shared_compact_block_neighbors = nb.view;
    c.output = cell_red ? cells.view : sc.view;
    c.dV_dcoords = dV.view;
    c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
        max_blocks, true, "LJ/LK block-pair dispatch");
    c.output_block_pair_energies = true;
    c.require_gradient = compute_derivs;
    c.max_dis = Real(max_dis);
    score::common::sphere_overlap::mps_launch_block_neighbors<D>(
        TMOL_MPS_SOURCE(kLJLKMetalShaderSource),
        accum_derivs ? "ljlk_eval_energies_f32"
                     : "ljlk_eval_energies_by_block_f32",
        c,
        nb.view);
    if (cell_red)
      score::common::
          pose_total_reduce<score::common::DeviceOperations, D, Real>::f(
              mgr, cells.view, sc.view);
    return {sc.tensor, dV.tensor, nb.tensor};
  }
  TORCH_CHECK(op_id == 2, "invalid Metal nb_pose_fwd op_id");
  auto nb = mps_resolve_pose_nb(
      mgr,
      rot_coords,
      a,
      a[14],
      a[34],
      Real(score::hbond::potentials::hbond_neighbor_reach()));
  auto dV = accum_derivs ? TPack<Vec<Real, 3>, 2, D>::zeros({1, n_atoms})
                         : TPack<Vec<Real, 3>, 2, D>::empty({1, 0});
  auto sc = output_block_pair
                ? TPack<Real, 4, D>::zeros({1, n_poses, max_blocks, max_blocks})
                : TPack<Real, 4, D>::zeros({1, n_poses, 1, 1});
  auto cells =
      cell_red ? TPack<Real, 4, D>::zeros({1, n_poses, max_blocks, max_blocks})
               : TPack<Real, 4, D>{};
  auto c = mps_hbond_ctx<4, 1, 2>(rot_coords, a, 11);
  c.dispatch_indices = nb.view;
  c.output = cell_red ? cells.view : sc.view;
  c.dTdV = c.output;
  c.dV_dcoords = dV.view;
  c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
      max_blocks, true, "hydrogen-bond block-pair dispatch");
  c.output_block_pair_energies = true;
  c.accumulate_derivs = accum_derivs;
  score::common::sphere_overlap::mps_launch_block_neighbors<D>(
      TMOL_MPS_SOURCE(kHBondMetalShaderSource),
      accum_derivs ? "hbond_pose_eval_energies_derivs_f32"
                   : "hbond_pose_eval_energies_f32",
      c,
      nb.view);
  if (cell_red)
    score::common::pose_total_reduce<score::common::DeviceOperations, D, Real>::
        f(mgr, cells.view, sc.view);
  return {sc.tensor, dV.tensor, nb.tensor};
}

Tensor MpsDispatch::nb_pose_bwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& block_neighbors,
    const Tensor& dTdV) {
  check_mps_f32(rot_coords, "nb_pose_bwd");
  TORCH_CHECK(
      op_id == 2, "Metal pose block-pair backward is only supported for hbond");
  int64_t n_atoms = rot_coords.size(0), max_blocks = a[2].size(1);
  auto dV = TPack<Vec<Real, 3>, 1, D>::zeros({n_atoms});
  TView<Int, 1, D> nb = TCAST(block_neighbors);
  auto c = mps_hbond_ctx<4, 1, 1>(rot_coords, a, 11);
  c.dispatch_indices = nb;
  c.output = TCAST(dTdV);
  c.dTdV = c.output;
  c.dV_dcoords = dV.view;
  c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
      max_blocks, true, "hydrogen-bond derivative block-pair dispatch");
  c.output_block_pair_energies = true;
  c.accumulate_derivs = true;
  score::common::sphere_overlap::mps_launch_block_neighbors<D>(
      TMOL_MPS_SOURCE(kHBondMetalShaderSource),
      "hbond_pose_eval_derivs_f32",
      c,
      nb);
  return dV.tensor;
}

std::vector<Tensor> MpsDispatch::nb_rot_fwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair,
    bool compute_derivs) {
  check_mps_f32(rot_coords, "nb_rot_fwd");
  auto& mgr = shared_ctx_mgr();
  int64_t n_atoms = rot_coords.size(0), n_poses = a[2].size(0);
  if (op_id == 0) {
    auto disp = mps_resolve_rot_dispatch(
        mgr, rot_coords, a, a[14], a[22], Real(max_dis));
    auto dV = TPack<Vec<Real, 3>, 2, D>::empty({1, 0});
    auto sc = output_block_pair
                  ? TPack<Real, 2, D>::zeros({1, disp.view.size(1)})
                  : TPack<Real, 2, D>::zeros({1, n_poses});
    auto c = mps_elec_ctx<2>(rot_coords, a, 12);
    c.dispatch_indices = disp.view;
    c.output = sc.view;
    c.output_block_pair_energies = output_block_pair;
    c.max_n_upper_triangle_inds = 0;
    score::common::mps_launch_if<D>(
        TMOL_MPS_SOURCE(kElecMetalShaderSource),
        "elec_eval_energies_by_block_f32",
        c,
        disp.view.size(1),
        true);
    return {sc.tensor, dV.tensor, disp.tensor};
  }
  if (op_id == 1) {
    auto disp = mps_resolve_rot_dispatch(
        mgr, rot_coords, a, a[14], Tensor(), Real(max_dis));
    auto dV = TPack<Vec<Real, 3>, 2, D>::empty({3, 0});
    auto sc = output_block_pair
                  ? TPack<Real, 2, D>::zeros({3, disp.view.size(1)})
                  : TPack<Real, 2, D>::zeros({3, n_poses});
    auto c = mps_ljlk_ctx<2>(rot_coords, a, 12);
    c.dispatch_indices = disp.view;
    c.output = sc.view;
    c.output_block_pair_energies = true;
    c.max_dis = Real(max_dis);
    c.max_n_upper_triangle_inds = 0;
    c.require_gradient = false;
    score::common::mps_launch_if<D>(
        TMOL_MPS_SOURCE(kLJLKMetalShaderSource),
        "ljlk_eval_rotamer_energies_by_block_f32",
        c,
        disp.view.size(1),
        true);
    return {sc.tensor, dV.tensor, disp.tensor};
  }
  TORCH_CHECK(op_id == 2, "invalid Metal nb_rot_fwd op_id");
  auto disp = mps_resolve_rot_dispatch(
      mgr,
      rot_coords,
      a,
      a[15],
      a[35],
      Real(score::hbond::potentials::hbond_neighbor_reach()));
  auto dV = compute_derivs ? TPack<Vec<Real, 3>, 2, D>::zeros({1, n_atoms})
                           : TPack<Vec<Real, 3>, 2, D>::empty({1, 0});
  auto sc = output_block_pair ? TPack<Real, 2, D>::zeros({1, disp.view.size(1)})
                              : TPack<Real, 2, D>::zeros({1, n_poses});
  auto c = mps_hbond_ctx<2, 2, 2>(rot_coords, a, 12);
  c.dispatch_indices = disp.view;
  c.output = sc.view;
  c.dTdV = sc.view;
  c.dV_dcoords = dV.view;
  c.max_n_upper_triangle_inds = 0;
  c.output_block_pair_energies = output_block_pair;
  c.accumulate_derivs = compute_derivs;
  score::common::mps_launch_if<D>(
      TMOL_MPS_SOURCE(kHBondMetalShaderSource),
      compute_derivs ? "hbond_rotamer_eval_derivs_energies_f32"
                     : "hbond_rotamer_eval_energies_f32",
      c,
      disp.view.size(1),
      true);
  return {sc.tensor, dV.tensor, disp.tensor};
}

std::vector<Tensor> MpsDispatch::ljlk_elec_weighted_rot(
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    const Tensor& score_weights,
    const Tensor& output_gradients,
    const Tensor& shared_dispatch_indices) {
  check_mps_f32(rot_coords, "ljlk_elec_weighted_rot");
  if (output_gradients.numel() != 0)
    throw std::runtime_error(
        "tmol: the fused LJ/LK-elec rotamer backward has no Metal kernel");
  auto disp = mps_resolve_rot_dispatch(
      shared_ctx_mgr(),
      rot_coords,
      a,
      a[14],
      shared_dispatch_indices,
      Real(max_dis));
  int64_t n_pairs = disp.view.size(1);
  auto out_t = TPack<Real, 4, D>::empty({1, 1, 1, n_pairs});
  score::ljlk::potentials::
      LJLKElecRotCtxT<score::common::TViewBinder<D>::template View, Real, Int>
          c{};
  c.rot_coords = TCAST(rot_coords);
  c.rot_coord_offset = TCAST(a[0]);
  c.block_ind_for_rot = TCAST(a[4]);
  c.block_type_ind_for_rot = TCAST(a[6]);
  c.pose_stack_near_blocks = TCAST(a[12]);
  c.pose_stack_inter_block_bondsep = TCAST(a[13]);
  c.dispatch_indices = disp.view;
  c.block_type_n_atoms = TCAST(a[14]);
  c.block_type_atom_types = TCAST(a[15]);
  c.block_type_n_interblock_bonds = TCAST(a[16]);
  c.block_type_atoms_forming_chemical_bonds = TCAST(a[17]);
  c.block_type_ljlk_path_distance = TCAST(a[18]);
  c.block_type_all_atoms_ligand_typed = TCAST(a[19]);
  c.ljlk_type_params = TCAST(a[20]);
  c.ljlk_global_params = TCAST(a[21]);
  c.block_type_partial_charge = TCAST(a[22]);
  c.block_type_elec_inter_repr_path_distance = TCAST(a[23]);
  c.block_type_elec_intra_repr_path_distance = TCAST(a[24]);
  c.elec_global_params = TCAST(a[25]);
  c.score_weights = TCAST(score_weights);
  c.output = out_t.view;
  if (n_pairs > 0) {
    score::common::mps_launch_if<D>(
        TMOL_MPS_SOURCE(kLJLKElecMetalShaderSource),
        "ljlk_elec_eval_weighted_rotamer_energies_f32",
        c,
        n_pairs,
        true);
  }
  auto empty_g = TPack<Vec<Real, 3>, 2, D>::empty({1, 0});
  return {
      out_t.tensor.squeeze(1).squeeze(1),
      disp.tensor,
      empty_g.tensor.squeeze(0)};
}

std::vector<Tensor> MpsDispatch::hbond_bases(
    bool compute_coords, const std::vector<Tensor>& a) {
  check_mps_f32(a[0], "hbond_bases");
  int64_t n_atoms = a[0].size(0), n_rots = a[1].size(0);
  auto dc = compute_coords
                ? TPack<Vec<Real, 3>, 2, D>::full({n_atoms, 3}, Real(NAN))
                : TPack<Vec<Real, 3>, 2, D>::empty({0, 3});
  auto di = TPack<Int, 2, D>::full({n_atoms, 3}, -1);
  score::hbond::potentials::
      HBondBasesCtxT<score::common::TViewBinder<D>::template View, Real, Int>
          c{};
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
  score::common::mps_launch_if<D>(
      TMOL_MPS_SOURCE(kHBondBasesMetalShaderSource),
      compute_coords ? "hbond_bases_gen_f32" : "hbond_bases_indices_f32",
      c,
      n_rots,
      true);
  return {dc.tensor, di.tensor};
}

Tensor MpsDispatch::water_gen_fwd(
    const Tensor& rot_coords, const std::vector<Tensor>& a) {
  check_mps_f32(rot_coords, "water_gen_fwd");
  int64_t n_rots = a[0].size(0);
  auto waters = TPack<Vec<Real, 3>, 2, D>::full(
      {rot_coords.size(0), score::lk_ball::potentials::lk_max_n_water},
      Real(NAN));
  score::lk_ball::potentials::
      WaterGenCtxT<score::common::TViewBinder<D>::template View, Real, Int>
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
  c.water_coords = waters.view;
  c.n_rots_total = Int(n_rots);
  score::common::mps_launch_if<D>(
      TMOL_MPS_SOURCE(kWaterGenMetalShaderSource),
      "water_gen_build_waters_f32",
      c,
      n_rots,
      true);
  return waters.tensor;
}

Tensor MpsDispatch::water_gen_bwd(
    const Tensor& dE_dWxyz,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a) {
  check_mps_f32(rot_coords, "water_gen_bwd");
  int64_t n_rots = a[0].size(0);
  int64_t lens[3] = {a[29].size(0), a[30].size(0), a[31].size(0)};
  int64_t max_len = std::max(lens[0], std::max(lens[1], lens[2]));
  Tensor packed = tmol::native::zeros({3, max_len}, a[29].options());
  for (int row = 0; row < 3; ++row) {
    if (lens[row] == 0) continue;
    auto dst = packed.select(0, row).narrow(0, 0, lens[row]);
    tmol::native::copy_into(dst, a[29 + row]);
  }
  auto dE = TPack<Vec<Real, 3>, 1, D>::zeros({rot_coords.size(0)});
  score::lk_ball::potentials::
      WaterGenDerivCtxT<score::common::TViewBinder<D>::template View, Real, Int>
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
  c.water_tors = TCAST(packed);
  c.dE_dWxyz = TCAST(dE_dWxyz);
  c.dE_d_pose_coords = dE.view;
  c.n_sp2_water_tors = Int(lens[0]);
  c.n_sp3_water_tors = Int(lens[1]);
  c.n_ring_water_tors = Int(lens[2]);
  score::common::mps_launch_if<D>(
      TMOL_MPS_SOURCE(kWaterGenMetalShaderSource),
      "water_gen_build_water_derivs_f32",
      c,
      n_rots,
      true);
  return dE.tensor;
}

std::vector<Tensor> MpsDispatch::lk_ball_pose_fwd(
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair) {
  check_mps_f32(rot_coords, "lk_ball_pose_fwd");
  int64_t n_poses = a[7].size(0), max_blocks = a[2].size(1);
  auto nb = mps_resolve_pose_nb(
      shared_ctx_mgr(), rot_coords, a, a[14], a[23], Real(max_dis));
  auto sc = output_block_pair
                ? TPack<Real, 4, D>::zeros({4, n_poses, max_blocks, max_blocks})
                : TPack<Real, 4, D>::zeros({4, n_poses, 1, 1});
  auto c = mps_lk_ball_ctx<4>(rot_coords, water_coords, a, 11);
  c.output = sc.view;
  c.n_block_pairs = score::common::checked_triangular_size(
      max_blocks, true, "LK-ball block-pair dispatch");
  c.output_block_pair_energies = output_block_pair;
  c.block_neighbors = nb.view;
  score::common::sphere_overlap::mps_launch_block_neighbors<D>(
      TMOL_MPS_SOURCE(kLKBallMetalShaderSource),
      "lk_ball_eval_energies_by_block_f32",
      c,
      nb.view);
  return {sc.tensor, nb.tensor};
}

std::vector<Tensor> MpsDispatch::lk_ball_pose_bwd(
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    const Tensor& block_neighbors,
    const Tensor& dTdV_in,
    bool block_pair_scoring,
    bool /*allow_split_pairs*/,
    const std::vector<Tensor>& /*water_meta*/) {
  check_mps_f32(rot_coords, "lk_ball_pose_bwd");
  int64_t n_atoms = water_coords.size(0), max_blocks = a[2].size(1);
  Tensor dTdV = tmol::native::realigned_copy(dTdV_in);
  auto dP = TPack<Vec<Real, 3>, 1, D>::zeros({n_atoms});
  auto dW = TPack<Vec<Real, 3>, 2, D>::zeros(
      {n_atoms, score::lk_ball::potentials::lk_max_n_water});
  TView<Int, 1, D> nb = TCAST(block_neighbors);
  auto c = mps_lk_ball_ctx<4>(rot_coords, water_coords, a, 11);
  c.block_neighbors = nb;
  c.dTdV = TCAST(dTdV);
  c.dV_d_pose_coords = dP.view;
  c.dV_d_water_coords = dW.view;
  c.n_block_pairs = score::common::checked_triangular_size(
      max_blocks, true, "LK-ball derivative block-pair dispatch");
  c.block_pair_scoring = block_pair_scoring;
  c.output_block_pair_energies = false;
  score::common::sphere_overlap::mps_launch_block_neighbors<D>(
      TMOL_MPS_SOURCE(kLKBallMetalShaderSource),
      "lk_ball_eval_derivs_f32",
      c,
      nb);
  return {dP.tensor, dW.tensor};
}

std::vector<Tensor> MpsDispatch::lk_ball_rot_fwd(
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair) {
  check_mps_f32(rot_coords, "lk_ball_rot_fwd");
  int64_t n_poses = a[7].size(0);
  auto disp = mps_resolve_rot_dispatch(
      shared_ctx_mgr(), rot_coords, a, a[15], a[24], Real(max_dis));
  auto sc = output_block_pair ? TPack<Real, 2, D>::zeros({4, disp.view.size(1)})
                              : TPack<Real, 2, D>::zeros({4, n_poses});
  auto c = mps_lk_ball_ctx<2>(rot_coords, water_coords, a, 12);
  c.dispatch_indices = disp.view;
  c.output = sc.view;
  c.output_block_pair_energies = output_block_pair;
  c.n_block_pairs = 0;
  score::common::mps_launch_if<D>(
      TMOL_MPS_SOURCE(kLKBallMetalShaderSource),
      "lk_ball_eval_rotamer_energies_by_block_f32",
      c,
      disp.view.size(1),
      true);
  return {sc.tensor, disp.tensor};
}

std::vector<Tensor> MpsDispatch::pack_stream_ig(
    int64_t op, int64_t chunk_size, const std::vector<Tensor>& a) {
  check_mps_f32(a.back(), "pack_stream_ig");
  using Ctx = pack::compiled::InteractionGraphEntryCtxT<
      score::common::TViewBinder<D>::template View,
      Real,
      int64_t>;
  if (op == 1) {
    Ctx c{};
    c.block_ind_for_rot = TCAST(a[0]);
    c.orig_block_to_molten = TCAST(a[1]);
    c.block_adjacency = TCAST(a[2]);
    c.sparse_inds = TCAST(a[3]);
    c.chunk_size = 0;
    c.max_n_molten_blocks = Int(c.block_adjacency.size(1));
    score::common::mps_launch_if<D>(
        TMOL_MPS_SOURCE(kStreamingInteractionGraphMetalShaderSource),
        "ig_note_block_pairs_f32",
        c,
        c.sparse_inds.size(1),
        false,
        256);
    return {a[2]};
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
    c.chunk_size = Int(chunk_size);
    c.max_n_molten_blocks = Int(c.n_bc_rots_for_molten_block.size(1));
    score::common::mps_launch_if<D>(
        TMOL_MPS_SOURCE(kStreamingInteractionGraphMetalShaderSource),
        "ig_note_chunk_pairs_f32",
        c,
        c.sparse_inds.size(1),
        false,
        256);
    return {a[8]};
  }
  TORCH_CHECK(op == 5, "invalid Metal pack_stream_ig op");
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
  c.chunk_size = Int(chunk_size);
  c.max_n_molten_blocks = Int(c.n_bc_rots_for_molten_block.size(1));
  score::common::mps_launch_if<D>(
      TMOL_MPS_SOURCE(kStreamingInteractionGraphMetalShaderSource),
      "ig_accumulate_entries_f32",
      c,
      c.sparse_inds.size(1),
      false,
      256);
  return {a[11], a[12], a[13]};
}

std::vector<Tensor> MpsDispatch::pack_anneal(
    int64_t max_n_rots_per_pose,
    int64_t chunk_size,
    int64_t n_hitemp_traj,
    const std::vector<Tensor>& a) {
  auto r = pack::compiled::anneal_mps(
      max_n_rots_per_pose,
      a[0],
      a[1],
      a[2],
      a[3],
      a[4],
      a[5],
      chunk_size,
      a[6],
      a[7],
      a[8],
      a[9],
      a[10],
      a[11],
      n_hitemp_traj);
  return {std::get<0>(r), std::get<1>(r)};
}

}  // namespace tmol::torch_bridge
