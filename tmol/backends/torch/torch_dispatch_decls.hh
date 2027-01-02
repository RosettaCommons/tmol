#pragma once
// Lightweight declarations for Torch CPU/CUDA dispatch structs.
// Keeps kernel headers out of torch_bridge.cpp and enables parallel TUs.

#include <tmol/native_scores.hh>

#include <cstdint>
#include <vector>

#include <tmol/backends/torch/torch_common.hh>

namespace tmol::torch_bridge {

// This tag is internal. Serialized Torch calls keep the registered operator
// name.
enum class WaterScore {
#define TMOL_WATER_TAG(name, type) name,
  TMOL_WATER_PAIR_SCORES(TMOL_WATER_TAG)
#undef TMOL_WATER_TAG
};

double hbond_neighbor_reach_op();

namespace detail {

inline constexpr std::size_t water_input_count = 27;

inline std::vector<Tensor> exact_args(
    const Tensor& coords, const std::vector<Tensor>& args) {
  TORCH_CHECK(args.size() >= 11, "missing scoring topology");
  auto const device = coords.device();
  for (auto const& arg : args)
    TORCH_CHECK(arg.device() == device, "score operands must share a device");
  return contig_vec(args);
}

template <Device D, typename Real>
TPack<int32_t, 1, D> resolve_pose_nb(
    ContextManager& mgr,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& n_atoms_t,
    Real reach);

template <Device D, typename Real>
TPack<int32_t, 2, D> resolve_rot_dispatch(
    ContextManager& mgr,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    const Tensor& n_atoms_t,
    const Tensor& shared_disp,
    Real reach);

}  // namespace detail

template <Device D>
struct NeighborDispatch {
 private:
  template <typename Fn>
  static auto with_real(const Tensor& anchor, const char* name, Fn fn) {
    if constexpr (D == Device::MPS) {
      detail::check_mps_f32(anchor, name);
      return fn(float{});
    } else {
      return dispatch_float_ret<D>(anchor, fn);
    }
  }

 public:
  // Define these out of class so extern template keeps CUDA kernel
  // instantiation in the nvcc translation unit, including under GCC.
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
};

template <Device D>
struct NonbondedDispatch {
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
      WaterScore op,
      const Tensor& rot_coords,
      const Tensor& water_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      bool output_block_pair);
  static std::vector<Tensor> lk_ball_pose_bwd(
      WaterScore op,
      const Tensor& rot_coords,
      const Tensor& water_coords,
      const std::vector<Tensor>& a,
      const Tensor& block_neighbors,
      const Tensor& dTdV,
      bool block_pair_scoring,
      bool allow_split_pairs,
      const std::vector<Tensor>& water_meta);
  static std::vector<Tensor> lk_ball_rot_fwd(
      WaterScore op,
      const Tensor& rot_coords,
      const Tensor& water_coords,
      const std::vector<Tensor>& a,
      double max_dis,
      bool output_block_pair);
  static std::vector<Tensor> lk_ball_rot_bwd(
      WaterScore op,
      const Tensor& rot_coords,
      const Tensor& water_coords,
      const std::vector<Tensor>& a,
      const Tensor& dispatch_indices,
      const Tensor& dTdV);
};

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
  static std::vector<Tensor> kin_fwd_batched(
      const Tensor& dofs,
      const Tensor& nodes_0,
      const Tensor& scans_0,
      const Tensor& gens_0,
      const Tensor& kintree,
      int64_t n_poses,
      int64_t atoms_per_pose);
  static Tensor kin_deriv(
      const Tensor& dVdx,
      const Tensor& hts,
      const Tensor& dofs,
      const Tensor& nodes,
      const Tensor& scans,
      const Tensor& gens,
      const Tensor& kintree);
  static Tensor kin_deriv_batched(
      const Tensor& dVdx,
      const Tensor& hts,
      const Tensor& dofs,
      const Tensor& nodes_0,
      const Tensor& scans_0,
      const Tensor& gens_0,
      const Tensor& kintree,
      int64_t n_poses,
      int64_t atoms_per_pose);
  static Tensor kin_inv(
      const Tensor& coords,
      const Tensor& parent,
      const Tensor& fx,
      const Tensor& fy,
      const Tensor& fz,
      const Tensor& doftype);
  static std::vector<Tensor> kin_stencil(
      int64_t op, const std::vector<Tensor>& args, int64_t i0, int64_t i1);
  static Tensor hbond_base_indices(
      int64_t n_atoms, const std::vector<Tensor>& a);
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
      const std::vector<Tensor>& a,
      bool allow_metal = false);
};

}  // namespace tmol::torch_bridge
