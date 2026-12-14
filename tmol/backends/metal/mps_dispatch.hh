// Unified Apple Metal (MPS) dispatch declarations for torch_bridge.cpp.
#pragma once

#include <cstdint>
#include <vector>

#include <tmol/utility/tensor/native.hh>

namespace tmol::torch_bridge {

using tmol::native::Tensor;

struct MpsDispatch {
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
      bool /*allow_split_pairs*/);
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
  static std::vector<Tensor> ljlk_elec_weighted_rot(
      const Tensor& rot_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      const Tensor& score_weights,
      const Tensor& output_gradients,
      const Tensor& shared_dispatch_indices);
  static std::vector<Tensor> hbond_bases(
      bool compute_coords, const std::vector<Tensor>& a);
  static Tensor water_gen_fwd(
      const Tensor& rot_coords, const std::vector<Tensor>& a);
  static Tensor water_gen_bwd(
      const Tensor& dE_dWxyz,
      const Tensor& rot_coords,
      const std::vector<Tensor>& a);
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
      bool /*allow_split_pairs*/,
      const std::vector<Tensor>& /*water_meta*/);
  static std::vector<Tensor> lk_ball_rot_fwd(
      const Tensor& rot_coords,
      const Tensor& water_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      bool output_block_pair);
  static std::vector<Tensor> pack_stream_ig(
      int64_t op, int64_t chunk_size, const std::vector<Tensor>& a);
  static std::vector<Tensor> pack_anneal(
      int64_t max_n_rots_per_pose,
      int64_t chunk_size,
      int64_t n_hitemp_traj,
      const std::vector<Tensor>& a);
};

}  // namespace tmol::torch_bridge
