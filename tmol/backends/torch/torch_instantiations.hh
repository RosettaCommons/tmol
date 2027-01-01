#pragma once

// Instantiate only the methods owned by this translation unit. Derive their
// signatures from torch_dispatch_decls.hh so CPU and CUDA cannot drift.
#define TMOL_INSTANTIATE(type, member) \
  template decltype(type::member) type::member
#define TMOL_EXACT(device, member) \
  TMOL_INSTANTIATE(                \
      tmol::torch_bridge::ExactDispatch<tmol::Device::device>, member)
#define TMOL_NONBONDED(device, member) \
  TMOL_INSTANTIATE(                    \
      tmol::torch_bridge::NonbondedDispatch<tmol::Device::device>, member)
#define TMOL_RESOLVE(device, real)                              \
  template decltype(resolve_pose_nb<Device::device, real>)      \
      resolve_pose_nb<Device::device, real>;                    \
  template decltype(resolve_rot_dispatch<Device::device, real>) \
      resolve_rot_dispatch<Device::device, real>

#define TMOL_EXACT_KIN(device)            \
  TMOL_EXACT(device, conformer_inplace);  \
  TMOL_EXACT(device, conformer_op);       \
  TMOL_EXACT(device, dun_sample_chi);     \
  TMOL_EXACT(device, kin_fwd);            \
  TMOL_EXACT(device, kin_fwd_batched);    \
  TMOL_EXACT(device, kin_deriv);          \
  TMOL_EXACT(device, kin_deriv_batched);  \
  TMOL_EXACT(device, kin_inv);            \
  TMOL_EXACT(device, kin_stencil);        \
  TMOL_EXACT(device, hbond_base_indices); \
  TMOL_EXACT(device, water_gen_fwd);      \
  TMOL_EXACT(device, water_gen_bwd)

#define TMOL_EXACT_PACK(device)       \
  TMOL_EXACT(device, armijo);         \
  TMOL_EXACT(device, lbfgs_op);       \
  TMOL_EXACT(device, leaf_atoms);     \
  TMOL_EXACT(device, io_op);          \
  TMOL_EXACT(device, pack_build_ig);  \
  TMOL_EXACT(device, pack_stream_ig); \
  TMOL_EXACT(device, pack_anneal)

#define TMOL_NB_PAIR_ROT(device)                  \
  TMOL_NONBONDED(device, nb_rot_fwd);             \
  TMOL_NONBONDED(device, nb_rot_bwd);             \
  TMOL_NONBONDED(device, weighted_fused_sum_fwd); \
  TMOL_NONBONDED(device, weighted_fused_sum_bwd)

#define TMOL_NB_LK_BALL_POSE(device)        \
  TMOL_NONBONDED(device, lk_ball_pose_fwd); \
  TMOL_NONBONDED(device, lk_ball_pose_bwd)

#define TMOL_NB_LK_BALL_ROT(device)        \
  TMOL_NONBONDED(device, lk_ball_rot_fwd); \
  TMOL_NONBONDED(device, lk_ball_rot_bwd)
