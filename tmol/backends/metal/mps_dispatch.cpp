// Unified Apple Metal (MPS) dispatch unit (replaces 8 per-term .mps.cpp files).
#include <tmol/backends/metal/mps_dispatch.hh>
#include <tmol/backends/metal/score/common/mps_launch.hh>
#include <tmol/backends/torch/hbond_bases.hh>
#include <tmol/backends/torch/nonbonded_inputs.hh>
#include <tmol/backends/torch/torch_common.hh>
#include <tmol/backends/torch/water_gen.hh>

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
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/hbond/potentials/native_hbond_pose.hh>
#include <tmol/score/elec/potentials/elec.hh>
#include <tmol/score/ljlk/potentials/ljlk.hh>
#include <tmol/score/ljlk/potentials/ljlk_elec_ctx.hh>
#include <tmol/score/lk_ball/potentials/constants.hh>

namespace tmol::torch_bridge {

namespace {
constexpr Device D = Device::MPS;
using Real = float;
using Int = int32_t;

enum class PairLayout { AtomType, Charge, HBond };

struct WaterShader {
  const char* pose;
  const char* backward;
  const char* rotamers;
};

WaterShader water_shader(WaterScore op) {
  switch (op) {
#define TMOL_WATER_SHADER(name, type)        \
  case WaterScore::name:                     \
    return {                                 \
        #name "_eval_energies_by_block_f32", \
        #name "_eval_derivs_f32",            \
        #name "_eval_rotamer_energies_by_block_f32"};
    TMOL_WATER_PAIR_SCORES(TMOL_WATER_SHADER)
#undef TMOL_WATER_SHADER
  }
  TORCH_CHECK(false, "unknown water score");
}

struct PairShader {
  PairLayout layout;
  int channels;
  const char* pose;
  const char* derivatives;
  const char* rotamers;
  const char* backward = nullptr;
  const char* rotamer_derivatives = nullptr;
};

PairShader pair_shader(int64_t op_id) {
  switch (op_id) {
#define TMOL_TYPED_SHADER(name, type, id)    \
  case id:                                   \
    return {                                 \
        PairLayout::AtomType,                \
        type::channels,                      \
        #name "_eval_energies_by_block_f32", \
        #name "_eval_energies_f32",          \
        #name "_eval_rotamer_energies_by_block_f32"};
#define TMOL_CHARGED_SHADER(name, type, id)    \
  case id:                                     \
    return {                                   \
        PairLayout::Charge,                    \
        type::channels,                        \
        #name "_eval_energies_by_block_2_f32", \
        #name "_eval_energies_f32",            \
        #name "_eval_energies_by_block_f32"};
#define TMOL_HBOND_SHADER(name, type, id)       \
  case id:                                      \
    return {                                    \
        PairLayout::HBond,                      \
        1,                                      \
        #name "_pose_eval_energies_f32",        \
        #name "_pose_eval_energies_derivs_f32", \
        #name "_rotamer_eval_energies_f32",     \
        #name "_pose_eval_derivs_f32",          \
        #name "_rotamer_eval_derivs_energies_f32"};
    TMOL_HBOND_SCORES(TMOL_HBOND_SHADER)
#undef TMOL_HBOND_SHADER
    TMOL_ATOM_PAIR_SCORES(TMOL_TYPED_SHADER)
    TMOL_CHARGE_PAIR_SCORES(TMOL_CHARGED_SHADER)
#undef TMOL_TYPED_SHADER
#undef TMOL_CHARGED_SHADER
    default:
      TORCH_CHECK(false, "unknown Metal atom-pair score op_id");
  }
}
}  // namespace

std::vector<Tensor> MpsDispatch::nb_pose_fwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair,
    bool compute_derivs,
    bool /*allow_split_pairs*/) {
  detail::check_mps_f32(rot_coords, "nb_pose_fwd");
  auto& mgr = shared_ctx_mgr();
  int64_t n_atoms = rot_coords.size(0);
  int64_t n_poses = a[2].size(0), max_blocks = a[2].size(1);
  bool accum_derivs = compute_derivs && !output_block_pair;
  bool cell_red = !output_block_pair;
  auto const shader = pair_shader(op_id);
  if (shader.layout != PairLayout::HBond) {
    auto const channels = shader.channels;
    auto nb = detail::resolve_pose_nb<D, Real>(
        mgr,
        rot_coords,
        a,
        a[13],
        a[shader.layout == PairLayout::Charge ? 21 : 23],
        Real(max_dis));
    auto dV = accum_derivs
                  ? TPack<Vec<Real, 3>, 2, D>::zeros({channels, n_atoms})
                  : TPack<Vec<Real, 3>, 2, D>::empty({channels, 0});
    auto sc = output_block_pair
                  ? TPack<Real, 4, D>::zeros(
                        {channels, n_poses, max_blocks, max_blocks})
                  : TPack<Real, 4, D>::zeros({channels, n_poses, 1, 1});
    auto cells = cell_red ? TPack<Real, 4, D>::zeros(
                                {channels, n_poses, max_blocks, max_blocks})
                          : TPack<Real, 4, D>{};
    auto launch = [&](auto& c, auto source) {
      c.output = cell_red ? cells.view : sc.view;
      c.dV_dcoords = dV.view;
      c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
          max_blocks, true, "atom-pair dispatch");
      c.output_block_pair_energies = true;
      score::common::sphere_overlap::mps_launch_block_neighbors<D>(
          source, accum_derivs ? shader.derivatives : shader.pose, c, nb.view);
    };
    if (shader.layout == PairLayout::Charge) {
      auto c = detail::bind_elec_ctx<D, Real, 4>(rot_coords, a);
      c.block_neighbors = nb.view;
      launch(c, TMOL_MPS_SOURCE(kElecMetalShaderSource));
    } else {
      auto c = detail::bind_ljlk_ctx<D, Real, 4>(rot_coords, a);
      c.shared_compact_block_neighbors = nb.view;
      c.require_gradient = compute_derivs;
      c.max_dis = Real(max_dis);
      launch(c, TMOL_MPS_SOURCE(kLJLKMetalShaderSource));
    }
    if (cell_red)
      score::common::
          pose_total_reduce<score::common::DeviceOperations, D, Real>::f(
              mgr, cells.view, sc.view);
    return {sc.tensor, dV.tensor, nb.tensor};
  }
  auto nb = detail::resolve_pose_nb<D, Real>(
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
  auto c = detail::bind_hbond_ctx<D, Real, 4, 1, 2>(rot_coords, a);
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
      accum_derivs ? shader.derivatives : shader.pose,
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
  detail::check_mps_f32(rot_coords, "nb_pose_bwd");
  auto const shader = pair_shader(op_id);
  TORCH_CHECK(
      shader.layout == PairLayout::HBond,
      "Metal pose block-pair backward is only supported for hbond");
  int64_t n_atoms = rot_coords.size(0), max_blocks = a[2].size(1);
  auto dV = TPack<Vec<Real, 3>, 1, D>::zeros({n_atoms});
  TView<Int, 1, D> nb = TCAST(block_neighbors);
  auto c = detail::bind_hbond_ctx<D, Real, 4, 1, 1>(rot_coords, a);
  c.dispatch_indices = nb;
  c.output = TCAST(dTdV);
  c.dTdV = c.output;
  c.dV_dcoords = dV.view;
  c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
      max_blocks, true, "hydrogen-bond derivative block-pair dispatch");
  c.output_block_pair_energies = true;
  c.accumulate_derivs = true;
  score::common::sphere_overlap::mps_launch_block_neighbors<D>(
      TMOL_MPS_SOURCE(kHBondMetalShaderSource), shader.backward, c, nb);
  return dV.tensor;
}

std::vector<Tensor> MpsDispatch::nb_rot_fwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair,
    bool compute_derivs) {
  detail::check_mps_f32(rot_coords, "nb_rot_fwd");
  auto& mgr = shared_ctx_mgr();
  int64_t n_atoms = rot_coords.size(0), n_poses = a[2].size(0);
  auto const shader = pair_shader(op_id);
  if (shader.layout != PairLayout::HBond) {
    auto const channels = shader.channels;
    auto disp = detail::resolve_rot_dispatch<D, Real>(
        mgr,
        rot_coords,
        a,
        a[14],
        shader.layout == PairLayout::Charge ? a[22] : Tensor(),
        Real(max_dis));
    auto dV = TPack<Vec<Real, 3>, 2, D>::empty({channels, 0});
    auto sc = output_block_pair
                  ? TPack<Real, 2, D>::zeros({channels, disp.view.size(1)})
                  : TPack<Real, 2, D>::zeros({channels, n_poses});
    auto launch = [&](auto& c, auto source) {
      c.dispatch_indices = disp.view;
      c.output = sc.view;
      c.output_block_pair_energies = true;
      c.max_n_upper_triangle_inds = 0;
      score::common::mps_launch_if<D>(
          source, shader.rotamers, c, disp.view.size(1), true);
    };
    if (shader.layout == PairLayout::Charge) {
      auto c = detail::bind_elec_ctx<D, Real, 2>(rot_coords, a);
      launch(c, TMOL_MPS_SOURCE(kElecMetalShaderSource));
    } else {
      auto c = detail::bind_ljlk_ctx<D, Real, 2>(rot_coords, a);
      c.max_dis = Real(max_dis);
      launch(c, TMOL_MPS_SOURCE(kLJLKMetalShaderSource));
    }
    return {sc.tensor, dV.tensor, disp.tensor};
  }
  auto disp = detail::resolve_rot_dispatch<D, Real>(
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
  auto c = detail::bind_hbond_ctx<D, Real, 2, 2, 2>(rot_coords, a);
  c.dispatch_indices = disp.view;
  c.output = sc.view;
  c.dTdV = sc.view;
  c.dV_dcoords = dV.view;
  c.max_n_upper_triangle_inds = 0;
  c.output_block_pair_energies = output_block_pair;
  c.accumulate_derivs = compute_derivs;
  score::common::mps_launch_if<D>(
      TMOL_MPS_SOURCE(kHBondMetalShaderSource),
      compute_derivs ? shader.rotamer_derivatives : shader.rotamers,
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
  detail::check_mps_f32(rot_coords, "ljlk_elec_weighted_rot");
  if (output_gradients.numel() != 0)
    throw std::runtime_error(
        "tmol: the fused LJ/LK-elec rotamer backward has no Metal kernel");
  auto disp = detail::resolve_rot_dispatch<D, Real>(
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
  detail::check_mps_f32(a[0], "hbond_bases");
  return detail::hbond_bases<D, Real>(compute_coords, a, [&](auto& c) {
    score::common::mps_launch_if<D>(
        TMOL_MPS_SOURCE(kHBondBasesMetalShaderSource),
        compute_coords ? "hbond_bases_gen_f32" : "hbond_bases_indices_f32",
        c,
        c.rot_coord_offset.size(0),
        true);
  });
}

Tensor MpsDispatch::water_gen_fwd(
    const Tensor& rot_coords, const std::vector<Tensor>& a) {
  detail::check_mps_f32(rot_coords, "water_gen_fwd");
  auto waters = TPack<Vec<Real, 3>, 2, D>::full(
      {rot_coords.size(0), score::lk_ball::potentials::lk_max_n_water},
      Real(NAN));
  score::lk_ball::potentials::
      WaterGenCtxT<score::common::TViewBinder<D>::template View, Real, Int>
          c{detail::bind_water_inputs<D, Real>(rot_coords, a), waters.view};
  score::common::mps_launch_if<D>(
      TMOL_MPS_SOURCE(kWaterGenMetalShaderSource),
      "water_gen_build_waters_f32",
      c,
      c.inputs.rot_coord_offset.size(0),
      true);
  return waters.tensor;
}

Tensor MpsDispatch::water_gen_bwd(
    const Tensor& dE_dWxyz,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a) {
  detail::check_mps_f32(rot_coords, "water_gen_bwd");
  auto dE = TPack<Vec<Real, 3>, 1, D>::zeros({rot_coords.size(0)});
  score::lk_ball::potentials::
      WaterGenDerivCtxT<score::common::TViewBinder<D>::template View, Real, Int>
          c{detail::bind_water_inputs<D, Real>(rot_coords, a),
            TCAST(dE_dWxyz),
            dE.view};
  score::common::mps_launch_if<D>(
      TMOL_MPS_SOURCE(kWaterGenMetalShaderSource),
      "water_gen_build_water_derivs_f32",
      c,
      c.inputs.rot_coord_offset.size(0),
      true);
  return dE.tensor;
}

std::vector<Tensor> MpsDispatch::lk_ball_pose_fwd(
    WaterScore op,
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair) {
  detail::check_mps_f32(rot_coords, "lk_ball_pose_fwd");
  int64_t n_poses = a[7].size(0), max_blocks = a[2].size(1);
  auto nb = detail::resolve_pose_nb<D, Real>(
      shared_ctx_mgr(), rot_coords, a, a[14], a[23], Real(max_dis));
  auto sc = output_block_pair
                ? TPack<Real, 4, D>::zeros({4, n_poses, max_blocks, max_blocks})
                : TPack<Real, 4, D>::zeros({4, n_poses, 1, 1});
  auto c = detail::bind_lk_ball_ctx<D, Real, 4>(rot_coords, water_coords, a);
  c.output = sc.view;
  c.n_block_pairs = score::common::checked_triangular_size(
      max_blocks, true, "LK-ball block-pair dispatch");
  c.output_block_pair_energies = output_block_pair;
  c.block_neighbors = nb.view;
  score::common::sphere_overlap::mps_launch_block_neighbors<D>(
      TMOL_MPS_SOURCE(kLKBallMetalShaderSource),
      water_shader(op).pose,
      c,
      nb.view);
  return {sc.tensor, nb.tensor};
}

std::vector<Tensor> MpsDispatch::lk_ball_pose_bwd(
    WaterScore op,
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    const Tensor& block_neighbors,
    const Tensor& dTdV_in,
    bool block_pair_scoring,
    bool /*allow_split_pairs*/,
    const std::vector<Tensor>& /*water_meta*/) {
  detail::check_mps_f32(rot_coords, "lk_ball_pose_bwd");
  int64_t n_atoms = water_coords.size(0), max_blocks = a[2].size(1);
  Tensor dTdV = tmol::native::realigned_copy(dTdV_in);
  auto dP = TPack<Vec<Real, 3>, 1, D>::zeros({n_atoms});
  auto dW = TPack<Vec<Real, 3>, 2, D>::zeros(
      {n_atoms, score::lk_ball::potentials::lk_max_n_water});
  TView<Int, 1, D> nb = TCAST(block_neighbors);
  auto c = detail::bind_lk_ball_ctx<D, Real, 4>(rot_coords, water_coords, a);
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
      water_shader(op).backward,
      c,
      nb);
  return {dP.tensor, dW.tensor};
}

std::vector<Tensor> MpsDispatch::lk_ball_rot_fwd(
    WaterScore op,
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a,
    double max_dis,
    bool output_block_pair) {
  detail::check_mps_f32(rot_coords, "lk_ball_rot_fwd");
  int64_t n_poses = a[7].size(0);
  auto disp = detail::resolve_rot_dispatch<D, Real>(
      shared_ctx_mgr(), rot_coords, a, a[15], a[24], Real(max_dis));
  auto sc = output_block_pair ? TPack<Real, 2, D>::zeros({4, disp.view.size(1)})
                              : TPack<Real, 2, D>::zeros({4, n_poses});
  auto c = detail::bind_lk_ball_ctx<D, Real, 2>(rot_coords, water_coords, a);
  c.dispatch_indices = disp.view;
  c.output = sc.view;
  c.output_block_pair_energies = output_block_pair;
  c.n_block_pairs = 0;
  score::common::mps_launch_if<D>(
      TMOL_MPS_SOURCE(kLKBallMetalShaderSource),
      water_shader(op).rotamers,
      c,
      disp.view.size(1),
      true);
  return {sc.tensor, disp.tensor};
}

std::vector<Tensor> MpsDispatch::pack_stream_ig(
    int64_t op, int64_t chunk_size, const std::vector<Tensor>& a) {
  detail::check_mps_f32(a.back(), "pack_stream_ig");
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
