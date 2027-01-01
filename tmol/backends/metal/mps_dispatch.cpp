// Unified Apple Metal (MPS) dispatch unit (replaces 8 per-term .mps.cpp files).
#include <tmol/backends/metal/mps_dispatch.hh>
#include <tmol/backends/metal/score/common/mps_launch.hh>
#include <tmol/backends/torch/hbond_bases.hh>
#include <tmol/backends/torch/nonbonded_inputs.hh>
#include <tmol/backends/torch/torch_common.hh>
#include <tmol/backends/torch/water_gen.hh>

#include <tmol/backends/metal/pack/compiled/annealer.mps.impl.hh>
#include <tmol/backends/metal/pack/compiled/streaming_interaction_graph_mps_kernels_source.h>
#include <tmol/backends/metal/score/common/atom_pair_mps_kernels_source.h>
#include <tmol/backends/metal/score/hbond/potentials/gen_hbond_bases_mps_kernels_source.h>
#include <tmol/backends/metal/score/hbond/potentials/hbond_mps_kernels_source.h>
#include <tmol/backends/metal/score/ljlk/potentials/ljlk_elec_mps_kernels_source.h>
#include <tmol/backends/metal/score/lk_ball/potentials/gen_pose_waters_mps_kernels_source.h>
#include <tmol/backends/metal/score/lk_ball/potentials/lk_ball_mps_kernels_source.h>

#include <tmol/kernels/pack_ig.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/pose_total_reduce.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/hbond/potentials/native_hbond_pose.hh>
#include <tmol/score/elec/potentials/elec.hh>
#include <tmol/score/ljlk/potentials/ljlk.hh>
#include <tmol/score/lk_ball/potentials/constants.hh>

namespace tmol::torch_bridge {

namespace {
using Tensors = std::vector<Tensor>;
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

using VectorTable = TPack<Vec<Real, 3>, 2, D>;
using PoseScores = TPack<Real, 4, D>;
using RotamerScores = TPack<Real, 2, D>;
using score::common::mps_launch_if;
using score::common::sphere_overlap::mps_launch_block_neighbors;
constexpr auto water_source = TMOL_MPS_SOURCE(kLKBallMetalShaderSource);
constexpr auto hbond_source = TMOL_MPS_SOURCE(kHBondMetalShaderSource);
constexpr auto atom_source = TMOL_MPS_SOURCE(kAtomPairMetalShaderSource);

template <class Ctx>
void launch_water(const char* entry, Ctx& c) {
  mps_launch_if<D>(
      TMOL_MPS_SOURCE(kWaterGenMetalShaderSource),
      entry,
      c,
      c.inputs.rot_coord_offset.size(0),
      true);
}

// Bind the registered layout before entering the shared pose or rotamer launch.
template <int Rank, class F>
void with_pair(
    int64_t op, const Tensor& coords, const Tensors& inputs, F launch) {
  switch (op) {
#define TMOL_PAIR_LAYOUT(name, type, id, layout)                       \
  case id:                                                             \
    return launch(                                                     \
        detail::bind_atom_pair<layout, D, Real, Rank>(coords, inputs), \
        atom_source,                                                   \
        std::false_type{});
    TMOL_PAIR_SCORES(TMOL_PAIR_LAYOUT)
#undef TMOL_PAIR_LAYOUT
#define TMOL_HBOND_LAYOUT(name, type, id)                            \
  case id:                                                           \
    return launch(                                                   \
        detail::bind_hbond_ctx<D, Real, Rank, Rank == 4 ? 1 : 2, 2>( \
            coords, inputs),                                         \
        hbond_source,                                                \
        std::true_type{});
    TMOL_HBOND_SCORES(TMOL_HBOND_LAYOUT)
#undef TMOL_HBOND_LAYOUT
    default:
      TORCH_CHECK(false, "unknown Metal atom-pair score op_id");
  }
}

PairShader pair_shader(int64_t op_id) {
  switch (op_id) {
#define TMOL_PAIR_SHADER(name, type, id, layout)                     \
  case id:                                                           \
    return {                                                         \
        layout::charged ? PairLayout::Charge : PairLayout::AtomType, \
        type::channels,                                              \
        #name "_eval_energies_by_block_f32",                         \
        #name "_eval_energies_f32",                                  \
        #name "_eval_rotamer_energies_by_block_f32"};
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
    TMOL_PAIR_SCORES(TMOL_PAIR_SHADER)
#undef TMOL_PAIR_SHADER
    default:
      TORCH_CHECK(false, "unknown Metal atom-pair score op_id");
  }
}
}  // namespace

Tensors MpsDispatch::nb_pose_fwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const Tensors& a,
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
  auto nb = detail::resolve_pose_nb<D, Real>(
      mgr, rot_coords, a, a[13], Real(max_dis));
  auto channels = shader.channels;
  auto dV = accum_derivs ? VectorTable::zeros({channels, n_atoms})
                         : VectorTable::empty({channels, 0});
  auto blocks = output_block_pair ? max_blocks : 1;
  auto sc = PoseScores::zeros({channels, n_poses, blocks, blocks});
  auto cells =
      cell_red ? PoseScores::zeros({channels, n_poses, max_blocks, max_blocks})
               : PoseScores{};
  with_pair<4>(
      op_id, rot_coords, a, [&](auto c, const char* source, auto hbond) {
        c.output = cell_red ? cells.view : sc.view;
        c.dV_dcoords = dV.view;
        if constexpr (decltype(hbond)::value) {
          c.dispatch_indices = nb.view;
          c.dTdV = c.output;
          c.accumulate_derivs = accum_derivs;
        } else {
          c.block_neighbors = nb.view;
        }
        c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
            max_blocks,
            true,
            hbond ? "hydrogen-bond block-pair dispatch" : "atom-pair dispatch");
        c.output_block_pair_energies = true;
        mps_launch_block_neighbors<D>(
            source,
            accum_derivs ? shader.derivatives : shader.pose,
            c,
            nb.view);
      });
  if (cell_red)
    score::common::pose_total_reduce<score::common::DeviceOperations, D, Real>::
        f(mgr, cells.view, sc.view);
  return {sc.tensor, dV.tensor, nb.tensor};
}

Tensor MpsDispatch::nb_pose_bwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const Tensors& a,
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
  mps_launch_block_neighbors<D>(hbond_source, shader.backward, c, nb);
  return dV.tensor;
}

Tensors MpsDispatch::nb_rot_fwd(
    int64_t op_id,
    const Tensor& rot_coords,
    const Tensors& a,
    double max_dis,
    bool output_block_pair,
    bool compute_derivs) {
  TORCH_CHECK(
      output_block_pair,
      "LJ/LK, Elec and HBond rotamer scores support only per-entry output "
      "(output_block_pair_energies=True)");
  detail::check_mps_f32(rot_coords, "nb_rot_fwd");
  auto& mgr = shared_ctx_mgr();
  int64_t n_atoms = rot_coords.size(0);
  auto const shader = pair_shader(op_id);
  auto disp = detail::resolve_rot_dispatch<D, Real>(
      mgr,
      rot_coords,
      a,
      a[14],
      shader.layout == PairLayout::AtomType ? Tensor() : a.back(),
      Real(max_dis));
  auto channels = shader.channels;
  bool deriv = shader.layout == PairLayout::HBond && compute_derivs;
  auto dV = deriv ? VectorTable::zeros({channels, n_atoms})
                  : VectorTable::empty({channels, 0});
  auto sc = RotamerScores::zeros({channels, disp.view.size(1)});
  with_pair<2>(
      op_id, rot_coords, a, [&](auto c, const char* source, auto hbond) {
        c.dispatch_indices = disp.view;
        c.output = sc.view;
        c.max_n_upper_triangle_inds = 0;
        c.output_block_pair_energies = true;
        if constexpr (decltype(hbond)::value) {
          c.dTdV = sc.view;
          c.dV_dcoords = dV.view;
          c.accumulate_derivs = compute_derivs;
        }
        mps_launch_if<D>(
            source,
            deriv ? shader.rotamer_derivatives : shader.rotamers,
            c,
            disp.view.size(1),
            true);
      });
  return {sc.tensor, dV.tensor, disp.tensor};
}

Tensors MpsDispatch::ljlk_elec_weighted_rot(
    const Tensor& rot_coords,
    const Tensors& a,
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
  auto out_t = PoseScores::empty({1, 1, 1, n_pairs});
  auto c = detail::bind_fused_pair<D, Real, 2>(rot_coords, a);
  c.dispatch_indices = disp.view;
  c.score_weights = TCAST(score_weights);
  c.output = out_t.view;
  if (n_pairs > 0)
    mps_launch_if<D>(
        TMOL_MPS_SOURCE(kLJLKElecMetalShaderSource),
        "ljlk_elec_eval_weighted_rotamer_energies_f32",
        c,
        n_pairs,
        true);
  auto empty_g = VectorTable::empty({1, 0});
  return {
      out_t.tensor.squeeze(1).squeeze(1),
      disp.tensor,
      empty_g.tensor.squeeze(0)};
}

Tensor MpsDispatch::hbond_base_indices(int64_t n_atoms, const Tensors& a) {
  return detail::hbond_base_indices<D>(n_atoms, a, [](auto& c) {
    mps_launch_if<D>(
        TMOL_MPS_SOURCE(kHBondBasesMetalShaderSource),
        "hbond_base_indices",
        c,
        c.rot_coord_offset.size(0),
        true);
  });
}

Tensor MpsDispatch::water_gen_fwd(const Tensor& rot_coords, const Tensors& a) {
  detail::check_mps_f32(rot_coords, "water_gen_fwd");
  auto waters = VectorTable::full(
      {rot_coords.size(0), score::lk_ball::potentials::lk_max_n_water},
      Real(NAN));
  score::lk_ball::potentials::
      WaterGenCtxT<score::common::TViewBinder<D>::template View, Real, Int>
          c{detail::bind_water_inputs<D, Real>(rot_coords, a), waters.view};
  launch_water("water_gen_build_waters_f32", c);
  return waters.tensor;
}

Tensor MpsDispatch::water_gen_bwd(
    const Tensor& dE_dWxyz, const Tensor& rot_coords, const Tensors& a) {
  detail::check_mps_f32(rot_coords, "water_gen_bwd");
  auto dE = TPack<Vec<Real, 3>, 1, D>::zeros({rot_coords.size(0)});
  score::lk_ball::potentials::
      WaterGenDerivCtxT<score::common::TViewBinder<D>::template View, Real, Int>
          c{detail::bind_water_inputs<D, Real>(rot_coords, a),
            TCAST(dE_dWxyz),
            dE.view};
  launch_water("water_gen_build_water_derivs_f32", c);
  return dE.tensor;
}

Tensors MpsDispatch::lk_ball_pose_fwd(
    WaterScore op,
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const Tensors& a,
    double max_dis,
    bool output_block_pair) {
  detail::check_mps_f32(rot_coords, "lk_ball_pose_fwd");
  int64_t n_poses = a[7].size(0), max_blocks = a[2].size(1);
  auto nb = detail::resolve_pose_nb<D, Real>(
      shared_ctx_mgr(), rot_coords, a, a[14], Real(max_dis));
  auto blocks = output_block_pair ? max_blocks : 1;
  auto sc = PoseScores::zeros({4, n_poses, blocks, blocks});
  auto c = detail::bind_lk_ball_ctx<D, Real, 4>(rot_coords, water_coords, a);
  c.output = sc.view;
  c.n_block_pairs = score::common::checked_triangular_size(
      max_blocks, true, "LK-ball block-pair dispatch");
  c.output_block_pair_energies = output_block_pair;
  c.block_neighbors = nb.view;
  mps_launch_block_neighbors<D>(
      water_source, water_shader(op).pose, c, nb.view);
  return {sc.tensor, nb.tensor};
}

Tensors MpsDispatch::lk_ball_pose_bwd(
    WaterScore op,
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const Tensors& a,
    const Tensor& block_neighbors,
    const Tensor& dTdV_in,
    bool block_pair_scoring,
    bool /*allow_split_pairs*/,
    const Tensors& /*water_meta*/) {
  detail::check_mps_f32(rot_coords, "lk_ball_pose_bwd");
  int64_t n_atoms = water_coords.size(0), max_blocks = a[2].size(1);
  Tensor dTdV = tmol::native::realigned_copy(dTdV_in);
  auto dP = TPack<Vec<Real, 3>, 1, D>::zeros({n_atoms});
  auto dW =
      VectorTable::zeros({n_atoms, score::lk_ball::potentials::lk_max_n_water});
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
  mps_launch_block_neighbors<D>(water_source, water_shader(op).backward, c, nb);
  return {dP.tensor, dW.tensor};
}

Tensors MpsDispatch::lk_ball_rot_fwd(
    WaterScore op,
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const Tensors& a,
    double max_dis,
    bool output_block_pair) {
  detail::check_mps_f32(rot_coords, "lk_ball_rot_fwd");
  int64_t n_poses = a[7].size(0);
  auto disp = detail::resolve_rot_dispatch<D, Real>(
      shared_ctx_mgr(), rot_coords, a, a[15], a.back(), Real(max_dis));
  auto sc = RotamerScores::zeros(
      {4, output_block_pair ? disp.view.size(1) : n_poses});
  auto c = detail::bind_lk_ball_ctx<D, Real, 2>(rot_coords, water_coords, a);
  c.dispatch_indices = disp.view;
  c.output = sc.view;
  c.output_block_pair_energies = output_block_pair;
  c.n_block_pairs = 0;
  mps_launch_if<D>(
      water_source, water_shader(op).rotamers, c, disp.view.size(1), true);
  return {sc.tensor, disp.tensor};
}

Tensors MpsDispatch::pack_stream_ig(
    int64_t op, int64_t chunk_size, const Tensors& a) {
  detail::check_mps_f32(a.back(), "pack_stream_ig");
  TorchViews<D> in{a};
  auto launch = [&](char const* shader, auto c) {
    mps_launch_if<D>(
        TMOL_MPS_SOURCE(kStreamingInteractionGraphMetalShaderSource),
        shader,
        c,
        c.sparse_inds.size(1),
        false,
        256);
  };
  if (op == 1) {
    launch("ig_note_block_pairs_f32", kernels::bind_ig_blocks<D, int64_t>(in));
    return {a[2]};
  }
  if (op == 3) {
    launch(
        "ig_note_chunk_pairs_f32",
        kernels::bind_ig_chunks<D, int64_t>(in, int(chunk_size)));
    return {a[7]};
  }
  TORCH_CHECK(op == 5, "invalid Metal pack_stream_ig op");
  launch(
      "ig_accumulate_entries_f32",
      kernels::bind_ig_energies<D, int64_t, Real>(in, int(chunk_size)));
  return {a[12], a[13], a[14]};
}

Tensors MpsDispatch::pack_anneal(
    int64_t max_n_rots_per_pose,
    int64_t chunk_size,
    int64_t n_hitemp_traj,
    const Tensors& a) {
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
