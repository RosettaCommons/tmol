// Unified PyTorch Stable ABI bridge (autograd, operator registry,
// WholePosePlan).
#include <array>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

#include <tmol/backends/torch/torch_exact_kernels.hh>
#include <tmol/backends/torch/torch_nonbonded_kernels.hh>
#include <tmol/pack/compiled/annealer_cpu.hh>
#include <tmol/score/common/whole_pose_scoring.hh>
#include <tmol/utility/tensor/autograd_operator.hh>
#include <tmol/utility/tensor/native_library.hh>
#ifdef WITH_CUDA
#include <tmol/utility/tensor/native_cuda.hh>
#endif
#ifdef WITH_MPS
#include <tmol/backends/metal/mps_dispatch.hh>
#endif

namespace tmol::torch_bridge {

#ifdef WITH_CUDA
extern template struct ExactDispatch<Device::CUDA>;
extern template struct NonbondedDispatch<Device::CUDA>;
extern template struct NeighborDispatch<Device::CUDA>;
#endif

// Keep the CUDA instantiations in their separate precision-specific units.
template <Device D>
struct TorchDispatch : ExactDispatch<D>,
                       NonbondedDispatch<D>,
                       NeighborDispatch<D> {};

template <typename Fn>
auto dispatch_device(const Tensor& anchor, Fn&& fn) {
#ifdef WITH_CUDA
  if (anchor.is_cuda()) return fn(TorchDispatch<Device::CUDA>{});
#endif
  TORCH_CHECK(
      anchor.device().is_cpu(), "torch_bridge op requires CPU or CUDA tensor");
  return fn(TorchDispatch<Device::CPU>{});
}

template <typename Fn>
auto dispatch_with_mps(const Tensor& anchor, Fn&& fn) {
#ifdef WITH_MPS
  if (anchor.is_mps()) return fn(MpsDispatch{});
#endif
  return dispatch_device(anchor, fn);
}

using tmol::native::autograd::AutogradContext;
using tmol::native::autograd::tensor_list;

inline tensor_list pack_saved(
    std::initializer_list<Tensor> head,
    const std::vector<Tensor>& mid,
    std::initializer_list<Tensor> tail = {}) {
  tensor_list out;
  out.reserve(head.size() + mid.size() + tail.size());
  out.insert(out.end(), head.begin(), head.end());
  out.insert(out.end(), mid.begin(), mid.end());
  out.insert(out.end(), tail.begin(), tail.end());
  return out;
}

// ---------------------------------------------------------------------------
// Unified Autograd Functions
// ---------------------------------------------------------------------------
class ExactPoseScoreAutograd
    : public tmol::native::autograd::Function<ExactPoseScoreAutograd> {
 public:
  static constexpr bool capture_pose_gradient = true;
  static std::vector<Tensor> forward(
      AutogradContext* ctx,
      Tensor rot_coords,
      std::vector<Tensor> args,
      int64_t op_id,
      bool output_block_pair) {
    auto res = dispatch_device(rot_coords, [&](auto d) {
      return d.pose_fwd(
          op_id,
          rot_coords,
          args,
          output_block_pair,
          rot_coords.requires_grad());
    });
    Tensor score = std::move(res[0]);
    Tensor dscore = std::move(res[1]);
    if (output_block_pair) {
      ctx->save_for_backward(pack_saved({rot_coords}, args));
      ctx->saved_data["op_id"] = op_id;
    } else {
      score = score.reshape({score.size(0), score.size(1)});
      ctx->save_for_backward({dscore});
    }
    ctx->mark_non_differentiable({dscore});
    ctx->set_materialize_grads(false);
    return {score, dscore};
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    tensor_list grads(4);
    if (!grad_outputs[0].defined()) return grads;
    auto saved = ctx->get_saved_variables();
    if (saved.size() == 1) {
      grads[0] = score::common::accumulate_whole_pose_gradients(
          saved[0], grad_outputs[0]);
    } else {
      int64_t op_id = ctx->saved_data["op_id"].toInt();
      Tensor rot_coords = saved[0];
      std::vector<Tensor> args(saved.begin() + 1, saved.end());
      grads[0] = dispatch_device(rot_coords, [&](auto d) {
        return d.pose_bwd(op_id, rot_coords, args, grad_outputs[0]);
      });
    }
    return grads;
  }
};

// args[1] maps each atom to its pose for both rotamer score families.
Tensor rotamer_gradient(const tensor_list& saved, const Tensor& grad) {
  auto weights = grad.index_select(1, saved[1]);
  while (weights.dim() < saved[0].dim()) weights = weights.unsqueeze(-1);
  return saved[0] * weights;
}

class ExactRotamerScoreAutograd
    : public tmol::native::autograd::Function<ExactRotamerScoreAutograd> {
 public:
  static std::vector<Tensor> forward(
      AutogradContext* ctx,
      Tensor rot_coords,
      std::vector<Tensor> args,
      int64_t op_id,
      bool output_block_pair,
      bool topology_only) {
    auto res = dispatch_device(rot_coords, [&](auto d) {
      return d.rot_fwd(
          op_id,
          rot_coords,
          args,
          output_block_pair,
          rot_coords.requires_grad(),
          topology_only);
    });
    Tensor score = std::move(res[0]);
    Tensor dscore = std::move(res[1]);
    Tensor disp = std::move(res[2]);
    if (topology_only) {
      ctx->mark_non_differentiable({score, disp});
      return {score, disp};
    }
    if (output_block_pair) {
      auto saved = pack_saved({rot_coords}, args, {disp});
      saved.insert(saved.end(), res.begin() + 3, res.end());
      ctx->save_for_backward(std::move(saved));
      ctx->saved_data["op_id"] = op_id;
      ctx->saved_data["n_args"] = int64_t(args.size());
    } else {
      ctx->save_for_backward({dscore, args[1]});
    }
    ctx->mark_non_differentiable({disp});
    ctx->set_materialize_grads(false);
    return {score, disp};
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    tensor_list grads(5);
    if (!grad_outputs[0].defined()) return grads;
    auto saved = ctx->get_saved_variables();
    if (saved.size() == 2) {
      grads[0] = rotamer_gradient(saved, grad_outputs[0]);
    } else {
      int64_t op_id = ctx->saved_data["op_id"].toInt();
      int64_t n_args = ctx->saved_data["n_args"].toInt();
      Tensor rot_coords = saved[0];
      std::vector<Tensor> args(saved.begin() + 1, saved.begin() + 1 + n_args);
      std::vector<Tensor> aux(saved.begin() + 1 + n_args, saved.end());
      grads[0] = dispatch_device(rot_coords, [&](auto d) {
        return d.rot_bwd(op_id, rot_coords, args, aux, grad_outputs[0]);
      });
    }
    return grads;
  }
};

class NaTorsionPoseAutograd
    : public tmol::native::autograd::Function<NaTorsionPoseAutograd> {
 public:
  static constexpr bool capture_pose_gradient = true;
  static std::vector<Tensor> forward(
      AutogradContext* ctx,
      Tensor coords,
      std::vector<Tensor> args,
      double pucker_temperature,
      double bin_blend_sdev) {
    auto res = dispatch_device(coords, [&](auto d) {
      return d.na_score(
          coords,
          args,
          pucker_temperature,
          bin_blend_sdev,
          coords.requires_grad(),
          Tensor());
    });
    ctx->save_for_backward({res[1]});
    ctx->mark_non_differentiable({res[1]});
    return {res[0], res[1]};
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    tensor_list grads(4);
    if (!grad_outputs[0].defined()) return grads;
    auto saved = ctx->get_saved_variables();
    grads[0] = dispatch_device(
        saved[0], [&](auto d) { return d.na_bwd(saved[0], grad_outputs[0]); });
    return grads;
  }
};

class GetTorsionAngleAutograd
    : public tmol::native::autograd::Function<GetTorsionAngleAutograd> {
 public:
  static Tensor forward(AutogradContext* ctx, Tensor coords) {
    auto res = dispatch_device(
        coords, [&](auto d) { return d.torsion_angle(coords); });
    ctx->save_for_backward({res[1]});
    return res[0];
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    auto saved = ctx->get_saved_variables();
    auto ingrad = grad_outputs[0];
    while (ingrad.dim() < saved[0].dim()) ingrad = ingrad.unsqueeze(-1);
    return {saved[0] * ingrad};
  }
};

class LeafAtomsAutograd
    : public tmol::native::autograd::Function<LeafAtomsAutograd> {
 public:
  static Tensor forward(
      AutogradContext* ctx, Tensor orig_coords, std::vector<Tensor> args) {
    auto all = pack_saved({orig_coords}, args);
    Tensor new_coords = dispatch_device(
        orig_coords, [&](auto d) { return d.leaf_atoms(false, all); });
    ctx->save_for_backward(std::move(all));
    return new_coords;
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    auto saved = ctx->get_saved_variables();
    std::vector<Tensor> all;
    all.reserve(saved.size() + 1);
    all.insert(all.end(), saved.begin(), saved.end());
    all.push_back(grad_outputs[0].contiguous());
    Tensor d_orig = dispatch_device(
        saved[0], [&](auto d) { return d.leaf_atoms(true, all); });
    return {d_orig, Tensor()};
  }
};

class KinematicAutograd
    : public tmol::native::autograd::Function<KinematicAutograd> {
 public:
  static Tensor forward(
      AutogradContext* ctx,
      Tensor dofs,
      Tensor nodes_f,
      Tensor scans_f,
      Tensor gens_f,
      Tensor nodes_b,
      Tensor scans_b,
      Tensor gens_b,
      Tensor kintree) {
    auto res = dispatch_device(dofs, [&](auto d) {
      return d.kin_fwd(dofs, nodes_f, scans_f, gens_f, kintree);
    });
    ctx->save_for_backward({res[1], dofs, nodes_b, scans_b, gens_b, kintree});
    return res[0];
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    auto s = ctx->get_saved_variables();
    Tensor ddof = dispatch_device(s[0], [&](auto d) {
      return d.kin_deriv(grad_outputs[0], s[0], s[1], s[2], s[3], s[4], s[5]);
    });
    return {
        ddof,
        Tensor(),
        Tensor(),
        Tensor(),
        Tensor(),
        Tensor(),
        Tensor(),
        Tensor()};
  }
};

class NonbondedPoseAutograd
    : public tmol::native::autograd::Function<NonbondedPoseAutograd> {
 public:
  static constexpr bool capture_pose_gradient = true;
  static std::vector<Tensor> forward(
      AutogradContext* ctx,
      Tensor rot_coords,
      std::vector<Tensor> args,
      int64_t op_id,
      double max_dis,
      bool output_block_pair,
      bool allow_split_pairs) {
    auto res = dispatch_with_mps(rot_coords, [&](auto d) {
      return d.nb_pose_fwd(
          op_id,
          rot_coords,
          args,
          max_dis,
          output_block_pair,
          rot_coords.requires_grad(),
          allow_split_pairs);
    });
    Tensor score = std::move(res[0]), dscore = std::move(res[1]),
           nb = std::move(res[2]);
    if (output_block_pair) {
      ctx->save_for_backward(pack_saved({rot_coords}, args, {nb}));
      ctx->saved_data["op_id"] = op_id;
    } else {
      score = score.reshape({score.size(0), score.size(1)});
      ctx->save_for_backward({dscore});
    }
    ctx->set_materialize_grads(false);
    return {score, nb};
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    tensor_list grads(6);
    if (!grad_outputs[0].defined()) return grads;
    auto saved = ctx->get_saved_variables();
    if (saved.size() == 1) {
      grads[0] = score::common::accumulate_whole_pose_gradients(
          saved[0], grad_outputs[0]);
    } else {
      int64_t op_id = ctx->saved_data["op_id"].toInt();
      Tensor rot_coords = saved[0], nb = saved.back();
      std::vector<Tensor> args(saved.begin() + 1, saved.end() - 1);
      grads[0] = dispatch_with_mps(rot_coords, [&](auto d) {
        return d.nb_pose_bwd(op_id, rot_coords, args, nb, grad_outputs[0]);
      });
    }
    return grads;
  }
};

class NonbondedRotamerAutograd
    : public tmol::native::autograd::Function<NonbondedRotamerAutograd> {
 public:
  static std::vector<Tensor> forward(
      AutogradContext* ctx,
      Tensor rot_coords,
      std::vector<Tensor> args,
      int64_t op_id,
      double max_dis,
      bool output_block_pair) {
    auto res = dispatch_with_mps(rot_coords, [&](auto d) {
      return d.nb_rot_fwd(
          op_id,
          rot_coords,
          args,
          max_dis,
          output_block_pair,
          rot_coords.requires_grad());
    });
    Tensor score = std::move(res[0]), dscore = std::move(res[1]),
           disp = std::move(res[2]);
    if (output_block_pair) {
      ctx->save_for_backward(pack_saved({rot_coords}, args, {disp}));
      ctx->saved_data["op_id"] = op_id;
    } else {
      ctx->save_for_backward({dscore, args[1]});
    }
    return {score, disp};
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    tensor_list grads(5);
    if (!grad_outputs[0].defined()) return grads;
    auto saved = ctx->get_saved_variables();
    if (saved.size() == 2) {
      grads[0] = rotamer_gradient(saved, grad_outputs[0]);
    } else {
      int64_t op_id = ctx->saved_data["op_id"].toInt();
      Tensor rot_coords = saved[0];
      Tensor disp = saved.back();
      std::vector<Tensor> args(saved.begin() + 1, saved.end() - 1);
      grads[0] = dispatch_device(rot_coords, [&](auto d) {
        return d.nb_rot_bwd(op_id, rot_coords, args, disp, grad_outputs[0]);
      });
    }
    return grads;
  }
};

class LJLKElecPoseAutograd
    : public tmol::native::autograd::Function<LJLKElecPoseAutograd> {
 public:
  static constexpr bool capture_pose_gradient = true;
  static std::vector<Tensor> forward(
      AutogradContext* ctx,
      Tensor rot_coords,
      std::vector<Tensor> args,
      Tensor score_weights,
      bool weighted,
      int64_t n_valid_rots) {
    TORCH_CHECK(
        args.size() > 25 && args[25].numel() != 0,
        "fused LJ/LK + electrostatics requires compact block neighbors");
    TORCH_CHECK(
        n_valid_rots >= -1 && n_valid_rots <= args[0].numel(),
        "valid rotamer count must be -1 or within the rotamer storage size");
    if (weighted) {
      TORCH_CHECK(
          score_weights.dim() == 1 && score_weights.size(0) == 4,
          "weighted fused LJ/LK + electrostatics requires four score weights");
      TORCH_CHECK(
          score_weights.device() == rot_coords.device()
              && score_weights.scalar_type() == rot_coords.scalar_type(),
          "fused score weights must match coordinate dtype and device");
    }
    auto res = dispatch_device(rot_coords, [&](auto d) {
      return d.ljlk_elec_pose_fwd(
          rot_coords,
          args,
          score_weights,
          weighted,
          rot_coords.requires_grad(),
          n_valid_rots);
    });
    ctx->save_for_backward({res[1]});
    return {res[0]};
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    tensor_list grads(5);
    if (!grad_outputs[0].defined()) return grads;
    grads[0] = score::common::accumulate_whole_pose_gradients(
        ctx->get_saved_variables()[0], grad_outputs[0]);
    return grads;
  }
};

class WeightedFusedSumAutograd
    : public tmol::native::autograd::Function<WeightedFusedSumAutograd> {
 public:
  static std::vector<Tensor> forward(
      AutogradContext* ctx,
      Tensor score_lanes,
      Tensor score_weights,
      int64_t f_begin,
      int64_t f_width) {
    TORCH_CHECK(
        score_lanes.dim() == 2 && score_weights.dim() == 2
            && score_weights.size(1) == 1,
        "weighted score reduction expects [lane, pose] scores and [lane, 1] "
        "weights");
    TORCH_CHECK(
        score_lanes.device() == score_weights.device()
            && score_lanes.scalar_type() == score_weights.scalar_type(),
        "score lanes and weights must have the same dtype and device");
    TORCH_CHECK(
        f_begin >= 0 && f_width > 0 && f_begin < score_lanes.size(0)
            && score_lanes.size(0) == score_weights.size(0) - f_width + 1,
        "invalid fused score-lane mapping");
    Tensor out = dispatch_device(score_lanes, [&](auto d) {
      return d.weighted_fused_sum_fwd(
          score_lanes, score_weights, f_begin, f_width);
    });
    ctx->save_for_backward({score_weights});
    ctx->saved_data["n_lanes"] = score_lanes.size(0);
    ctx->saved_data["f_begin"] = f_begin;
    ctx->saved_data["f_width"] = f_width;
    return {out};
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    tensor_list grads(4);
    if (!grad_outputs[0].defined()) return grads;
    Tensor weights = ctx->get_saved_variables()[0];
    int64_t nl = ctx->saved_data["n_lanes"].toInt();
    int64_t fb = ctx->saved_data["f_begin"].toInt();
    int64_t fw = ctx->saved_data["f_width"].toInt();
    grads[0] = dispatch_device(grad_outputs[0], [&](auto d) {
      return d.weighted_fused_sum_bwd(grad_outputs[0], weights, nl, fb, fw);
    });
    return grads;
  }
};

class WaterGenAutograd
    : public tmol::native::autograd::Function<WaterGenAutograd> {
 public:
  static Tensor forward(
      AutogradContext* ctx, Tensor rot_coords, std::vector<Tensor> args) {
    Tensor waters = dispatch_with_mps(
        rot_coords, [&](auto d) { return d.water_gen_fwd(rot_coords, args); });
    ctx->save_for_backward(pack_saved({rot_coords}, args));
    return waters;
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    tensor_list grads(2);
    if (!grad_outputs[0].defined()) return grads;
    auto saved = ctx->get_saved_variables();
    Tensor rot_coords = saved[0];
    std::vector<Tensor> args(saved.begin() + 1, saved.end());
    grads[0] = dispatch_with_mps(rot_coords, [&](auto d) {
      return d.water_gen_bwd(grad_outputs[0], rot_coords, args);
    });
    return grads;
  }
};

struct WaterMetaBox {
  tensor_list tensors;
};

template <WaterScore Op>
class LKBallPoseAutograd
    : public tmol::native::autograd::Function<LKBallPoseAutograd<Op>> {
 public:
  static std::vector<Tensor> forward(
      AutogradContext* ctx,
      Tensor rot_coords,
      Tensor water_coords,
      std::vector<Tensor> args,
      double max_dis,
      bool output_block_pair,
      bool allow_split_backward,
      WaterMetaBox water_meta) {
    auto res = dispatch_with_mps(rot_coords, [&](auto d) {
      return d.lk_ball_pose_fwd(
          Op, rot_coords, water_coords, args, max_dis, output_block_pair);
    });
    Tensor score = std::move(res[0]), nb = std::move(res[1]);
    if (!output_block_pair)
      score = score.reshape({score.size(0), score.size(1)});
    auto saved = pack_saved({rot_coords, water_coords}, args, {nb});
    saved.insert(
        saved.end(), water_meta.tensors.begin(), water_meta.tensors.end());
    ctx->save_for_backward(std::move(saved));
    ctx->saved_data["n_args"] = int64_t(args.size());
    ctx->saved_data["bp"] = output_block_pair;
    ctx->saved_data["split"] = allow_split_backward;
    ctx->set_materialize_grads(false);
    return {score, nb};
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    tensor_list grads(7);
    if (!grad_outputs[0].defined()) return grads;
    auto saved = ctx->get_saved_variables();
    int64_t n_args = ctx->saved_data["n_args"].toInt();
    bool bp = ctx->saved_data["bp"].toBool();
    bool split = ctx->saved_data["split"].toBool();
    Tensor rot_coords = saved[0], water_coords = saved[1],
           nb = saved[2 + n_args];
    std::vector<Tensor> args(saved.begin() + 2, saved.begin() + 2 + n_args);
    std::vector<Tensor> wmeta(saved.begin() + 3 + n_args, saved.end());
    Tensor dTdV =
        bp ? grad_outputs[0] : grad_outputs[0].unsqueeze(-1).unsqueeze(-1);
    auto res = dispatch_with_mps(rot_coords, [&](auto d) {
      return d.lk_ball_pose_bwd(
          Op, rot_coords, water_coords, args, nb, dTdV, bp, split, wmeta);
    });
    grads[0] = std::move(res[0]);
    grads[1] = std::move(res[1]);
    return grads;
  }
};

template <WaterScore Op>
class LKBallRotamerAutograd
    : public tmol::native::autograd::Function<LKBallRotamerAutograd<Op>> {
 public:
  static std::vector<Tensor> forward(
      AutogradContext* ctx,
      Tensor rot_coords,
      Tensor water_coords,
      std::vector<Tensor> args,
      double max_dis,
      bool output_block_pair) {
    auto res = dispatch_with_mps(rot_coords, [&](auto d) {
      return d.lk_ball_rot_fwd(
          Op, rot_coords, water_coords, args, max_dis, output_block_pair);
    });
    ctx->save_for_backward(
        pack_saved({rot_coords, water_coords}, args, {res[1]}));
    return res;
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    tensor_list grads(5);
    if (!grad_outputs[0].defined()) return grads;
    auto saved = ctx->get_saved_variables();
    Tensor rot_coords = saved[0], water_coords = saved[1], disp = saved.back();
    std::vector<Tensor> args(saved.begin() + 2, saved.end() - 1);
    auto res = dispatch_device(rot_coords, [&](auto d) {
      return d.lk_ball_rot_bwd(
          Op, rot_coords, water_coords, args, disp, grad_outputs[0]);
    });
    grads[0] = std::move(res[0]);
    grads[1] = std::move(res[1]);
    return grads;
  }
};

// ---------------------------------------------------------------------------
// Operator entry points
// ---------------------------------------------------------------------------
using exact_pose_binding = native::AutogradOperator<ExactPoseScoreAutograd>;
using exact_rot_binding = native::AutogradOperator<ExactRotamerScoreAutograd>;
using na_pose_binding = native::AutogradOperator<NaTorsionPoseAutograd>;
using torsion_angle_binding = native::AutogradOperator<GetTorsionAngleAutograd>;
using leaf_atoms_binding = native::AutogradOperator<LeafAtomsAutograd>;
using kin_op_binding = native::AutogradOperator<KinematicAutograd>;
using nb_pose_binding = native::AutogradOperator<NonbondedPoseAutograd>;
using nb_rot_binding = native::AutogradOperator<NonbondedRotamerAutograd>;
using ljlk_elec_pose_binding = native::AutogradOperator<LJLKElecPoseAutograd>;
using weighted_fused_sum_binding =
    native::AutogradOperator<WeightedFusedSumAutograd>;
using water_gen_binding = native::AutogradOperator<WaterGenAutograd>;
template <WaterScore Op>
using lk_ball_rot_binding = native::AutogradOperator<LKBallRotamerAutograd<Op>>;

std::vector<Tensor> build_compact_block_neighbors_op(
    Tensor rot_coords, std::vector<Tensor> args, double reach) {
  TORCH_CHECK(
      args.size() >= 7, "build_compact_block_neighbors expects >= 7 args");
  const Tensor& first_bt = args[1];
  const Tensor& movable = args[6];
  TORCH_CHECK(
      movable.dim() == 2,
      "movable_blocks must have shape [n_poses, max_n_blocks], or [0, 0] to "
      "treat every block as movable");
  TORCH_CHECK(
      first_bt.dim() == 2,
      "first_rot_block_type must have shape [n_poses, max_n_blocks]");
  int64_t n_poses = first_bt.size(0), max_b = first_bt.size(1);
  int64_t constexpr max_i = std::numeric_limits<int32_t>::max();
  TORCH_CHECK(
      n_poses <= max_i, "compact block-neighbor indexing exceeds int32");
  TORCH_CHECK(
      max_b <= 65535,
      "compact block-neighbor indexing supports at most 65,535 blocks");
  int64_t pairs = max_b * (max_b + 1) / 2;
  TORCH_CHECK(
      pairs == 0 || n_poses <= (max_i - 1) / pairs,
      "compact block-neighbor indexing exceeds int32 capacity");
  return {dispatch_with_mps(rot_coords, [&](auto d) {
    return d.build_compact_block_neighbors(rot_coords, args, reach);
  })};
}

std::vector<Tensor> rotamer_spheres_op(
    Tensor rot_coords, std::vector<Tensor> args) {
  TORCH_CHECK(args.size() == 6, "rotamer_spheres expects 6 input tensors");
  return dispatch_with_mps(
      rot_coords, [&](auto d) { return d.rotamer_spheres(rot_coords, args); });
}

Tensor rotamer_dispatch_page_op(
    Tensor block_spheres,
    std::vector<Tensor> args,
    double reach,
    int64_t cand_begin,
    int64_t cand_end) {
  TORCH_CHECK(
      args.size() == 5, "rotamer_dispatch_page expects 5 input tensors");
  TORCH_CHECK(
      cand_begin >= 0 && cand_end >= cand_begin
          && cand_end <= std::numeric_limits<int32_t>::max(),
      "invalid rotamer dispatch candidate range");
  return dispatch_with_mps(block_spheres, [&](auto d) {
    return d.rotamer_dispatch_page(
        block_spheres, args, reach, cand_begin, cand_end);
  });
}

Tensor ljlk_elec_rotamer_dispatch_op(
    Tensor rot_coords,
    std::vector<Tensor> args,
    double max_dis,
    int64_t cand_begin,
    int64_t cand_count) {
  TORCH_CHECK(
      args.size() == 7, "ljlk_elec_rotamer_dispatch expects 7 input tensors");
  return dispatch_with_mps(rot_coords, [&](auto d) {
    return d.ljlk_elec_rotamer_dispatch(
        rot_coords, args, max_dis, cand_begin, cand_count);
  });
}

std::vector<Tensor> ljlk_elec_weighted_rotamer_scores_op(
    Tensor rot_coords,
    std::vector<Tensor> args,
    double max_dis,
    Tensor score_weights,
    Tensor output_gradients,
    Tensor shared_dispatch_indices) {
  TORCH_CHECK(
      !tmol::native::GradMode::is_enabled()
          || (!rot_coords.requires_grad() && !score_weights.requires_grad()),
      "weighted fused rotamer scoring requires the autograd module wrapper");
  TORCH_CHECK(
      score_weights.dim() == 1 && score_weights.size(0) == 4,
      "weighted fused rotamer scoring requires four score weights");
  TORCH_CHECK(
      score_weights.scalar_type() == rot_coords.scalar_type()
          && score_weights.device() == rot_coords.device(),
      "fused rotamer weights must match coordinate dtype and device");
  TORCH_CHECK(
      output_gradients.numel() == 0
          || (output_gradients.dim() == 1
              && output_gradients.scalar_type() == rot_coords.scalar_type()
              && output_gradients.device() == rot_coords.device()),
      "fused rotamer output gradients must be an empty or matching vector");
  TORCH_CHECK(
      shared_dispatch_indices.dim() == 2
          && (shared_dispatch_indices.size(0) == 3
              || (shared_dispatch_indices.size(0) == 0
                  && shared_dispatch_indices.size(1) == 0)),
      "shared rotamer dispatch indices must have shape [3, nnz] or [0, 0]");
  TORCH_CHECK(
      shared_dispatch_indices.scalar_type() == tmol::native::kInt32,
      "shared rotamer dispatch indices must have dtype int32");
  TORCH_CHECK(
      shared_dispatch_indices.device() == rot_coords.device(),
      "shared rotamer dispatch indices must be on the coordinate device");
  TORCH_CHECK(
      (shared_dispatch_indices.size(0) == 0 && output_gradients.numel() == 0)
          || (shared_dispatch_indices.size(0) == 3
              && (output_gradients.numel() == 0
                  || output_gradients.numel()
                         == shared_dispatch_indices.size(1))),
      "fused rotamer output gradients require the matching forward dispatch");
  auto out = dispatch_with_mps(rot_coords, [&](auto d) {
    return d.ljlk_elec_weighted_rot(
        rot_coords,
        args,
        max_dis,
        score_weights,
        output_gradients,
        shared_dispatch_indices);
  });
  TORCH_CHECK(
      output_gradients.numel() == 0 || out[0].numel() == 0,
      "fused rotamer backward must not produce a score table");
  return out;
}

std::vector<Tensor> hbond_bases_op(
    bool compute_coords, std::vector<Tensor> args) {
  TORCH_CHECK(args.size() == 20, "Invalid hydrogen-bond base inputs");
  return dispatch_with_mps(
      args[0], [&](auto d) { return d.hbond_bases(compute_coords, args); });
}

Tensor gather_hbond_bases_op(Tensor coords, Tensor indices) {
  return dispatch_device(
      coords, [&](auto d) { return d.gather_hbond_bases(coords, indices); });
}

std::vector<Tensor> lk_ball_pose_score_op(
    Tensor rot_coords,
    Tensor water_coords,
    std::vector<Tensor> args,
    double max_dis,
    bool output_block_pair,
    bool allow_split_backward) {
  return LKBallPoseAutograd<WaterScore::lk_ball>::apply(
      rot_coords,
      water_coords,
      std::move(args),
      max_dis,
      output_block_pair,
      allow_split_backward,
      WaterMetaBox{});
}

template <WaterScore Op, bool RequireMetadata = false>
std::vector<Tensor> water_pair_pose_score(
    Tensor rot_coords,
    Tensor water_coords,
    std::vector<Tensor> args,
    std::vector<Tensor> water_meta,
    double max_dis,
    bool output_block_pair,
    bool allow_split_backward) {
  if (RequireMetadata || !water_meta.empty()) {
    TORCH_CHECK(
        rot_coords.is_cuda()
            && rot_coords.scalar_type() == tmol::native::kFloat32,
        "Joint LK-ball water derivatives require CUDA float32");
    TORCH_CHECK(
        args.size() == 24 && water_meta.size() == 33,
        "Invalid LK-ball score/water metadata");
  }
  return LKBallPoseAutograd<Op>::apply(
      rot_coords,
      water_coords,
      std::move(args),
      max_dis,
      output_block_pair,
      allow_split_backward,
      WaterMetaBox{std::move(water_meta)});
}

void check_pack_inputs(
    std::vector<Tensor> const& args, size_t count, int64_t chunk_size) {
  TORCH_CHECK(args.size() == count, "packing requires ", count, " tensors");
  TORCH_CHECK(
      chunk_size >= 1 && chunk_size <= INT32_MAX,
      "packing chunk size must be a positive int32");
  auto const device = args.back().device();
  for (auto const& tensor : args)
    TORCH_CHECK(
        tensor.device() == device, "packing tensors must share a device");
}

std::vector<Tensor> pack_build_ig_op(
    int64_t bump_check,
    int64_t chunk_size,
    std::vector<Tensor> args,
    int64_t n_unique_entries) {
  check_pack_inputs(args, 8, chunk_size);
  return dispatch_device(args.back(), [&](auto d) {
    return d.pack_build_ig(bump_check, chunk_size, n_unique_entries, args);
  });
}

std::vector<Tensor> pack_stream_ig_op(
    int64_t op, int64_t chunk_size, std::vector<Tensor> args) {
  constexpr std::array<size_t, 6> counts{3, 5, 3, 10, 7, 15};
  TORCH_CHECK(
      op >= 0 && op < int64_t(counts.size()), "invalid pack_stream_ig op");
  // The first two stages only record blocks and have no chunk width.
  check_pack_inputs(args, counts[op], op < 2 ? 1 : chunk_size);
  return dispatch_with_mps(args.back(), [&](auto d) {
    return d.pack_stream_ig(op, chunk_size, args);
  });
}

std::vector<Tensor> pack_anneal_op(
    int64_t max_n_rots_per_pose,
    int64_t chunk_size,
    int64_t n_hitemp_traj,
    std::vector<Tensor> args) {
  // Tensor plans supply their own seeds instead of advancing the global RNG.
  bool const seeded = args.size() == 13;
  check_pack_inputs(args, seeded ? 13 : 12, chunk_size);
  if (seeded)
    TORCH_CHECK(
        args[12].device().is_cpu() || args[12].is_cuda(),
        "explicit annealer seeds require CPU or CUDA");
  TORCH_CHECK(
      max_n_rots_per_pose >= 0 && max_n_rots_per_pose <= INT32_MAX,
      "annealer rotamer count exceeds int32");
  if (n_hitemp_traj < 4 || n_hitemp_traj > INT32_MAX)
    throw std::invalid_argument(
        "annealer trajectory count is outside int32 capacity");
  pack::compiled::AnnealerTrajectoryCounts checked(int(n_hitemp_traj), true);
  (void)checked;
  return dispatch_with_mps(args[10], [&](auto d) {
    return d.pack_anneal(max_n_rots_per_pose, chunk_size, n_hitemp_traj, args);
  });
}

Tensor pack_validate_energies_op(int64_t chunk_size, std::vector<Tensor> a) {
  check_pack_inputs(a, 9, chunk_size);
  TORCH_CHECK(
      a.back().device().is_cpu(),
      "pack_validate_energies requires CPU tensors");
  pack::compiled::CpuInteractionGraph graph{};
  graph.n_rotamers_for_res = TCAST(a[0]);
  graph.oneb_offsets = TCAST(a[1]);
  graph.neighbor_row_offsets = TCAST(a[2]);
  graph.neighbor_blocks = TCAST(a[3]);
  graph.neighbor_chunk_offset_offsets = TCAST(a[4]);
  graph.chunk_offsets = TCAST(a[5]);
  graph.energy1b = TCAST(a[6]);
  graph.energy2b = TCAST(a[7]);
  graph.chunk_size = int(chunk_size);
  TView<int, 3, Device::CPU> assign = TCAST(a[8]);
  int n_poses = int(assign.size(0)), n_traj = int(assign.size(1));
  auto sc = TPack<float, 2, Device::CPU>::zeros({n_poses, n_traj});
  for (int p = 0; p < n_poses; ++p)
    for (int i = 0; i < n_traj; ++i)
      sc.view[p][i] =
          graph.total(p, graph.n_rotamers_for_res.size(1), assign[p][i]);
  return sc.tensor;
}

std::vector<Tensor> na_torsion_native_op(
    Tensor coords,
    std::vector<Tensor> args,
    double pucker_temperature,
    double bin_blend_sdev,
    Tensor entry_weights,
    bool compute_derivs) {
  return dispatch_device(coords, [&](auto d) {
    return d.na_score(
        coords,
        args,
        pucker_temperature,
        bin_blend_sdev,
        compute_derivs,
        compute_derivs ? entry_weights : Tensor());
  });
}

std::vector<Tensor> connected_rotamer_dispatch_op(std::vector<Tensor> args) {
  TORCH_CHECK(
      args.size() == 13, "connected rotamers require 13 topology tensors");
  return dispatch_device(args[0], [&](auto d) { return d.bonded_topo(args); });
}

std::vector<Tensor> na_rotamer_topology_op(std::vector<Tensor> args) {
  TORCH_CHECK(!args.empty(), "kin_stencil requires at least one tensor");
  return dispatch_device(args[0], [&](auto d) { return d.na_topo(args); });
}

std::tuple<Tensor, Tensor, Tensor> expand_constraint_op(
    std::vector<Tensor> args, bool expanded) {
  TORCH_CHECK(
      args.size() == 6 || (expanded && args.size() == 7),
      "expected constraint topology and optional rotamer groups");
  auto res = dispatch_device(
      args[0], [&](auto d) { return d.expand_constraint(args, expanded); });
  return {res[0], res[1], res[2]};
}

std::vector<Tensor> armijo_op(
    int64_t op, std::vector<Tensor> args, double f0, double f1) {
  return dispatch_device(
      args[1], [&](auto d) { return d.armijo(op, args, f0, f1); });
}

void lbfgs_op(int64_t op, std::vector<Tensor> args, int64_t i0, int64_t i1) {
  dispatch_device(args[0], [&](auto d) { d.lbfgs_op(op, args, i0, i1); });
}

std::vector<Tensor> io_op(
    int64_t op, std::vector<Tensor> args, double f0, int64_t i0) {
  const Tensor& anchor = (op == 2) ? args[1] : args[0];
  return dispatch_device(
      anchor, [&](auto d) { return d.io_op(op, args, f0, i0); });
}

void conformer_inplace_op(
    int64_t op,
    Tensor target,
    std::vector<Tensor> args,
    int64_t i0,
    int64_t i1) {
  dispatch_device(target, [&](auto d) {
    d.conformer_inplace(op, target, args, i0, i1);
    return 0;
  });
}

std::vector<Tensor> conformer_op(
    int64_t op, std::vector<Tensor> args, int64_t i0, int64_t i1, bool flag) {
  const Tensor& anchor = (op == 3) ? args[8] : (op == 5 ? args[1] : args[0]);
  return dispatch_device(
      anchor, [&](auto d) { return d.conformer_op(op, args, i0, i1, flag); });
}

std::vector<Tensor> dun_sample_chi_op(
    std::vector<Tensor> args, int64_t max_samples) {
  TORCH_CHECK(!args.empty(), "kin_stencil requires at least one tensor");
  return dispatch_device(
      args[0], [&](auto d) { return d.dun_sample_chi(args, max_samples); });
}

Tensor kin_forward_only_op(
    Tensor dofs, Tensor nodes, Tensor scans, Tensor gens, Tensor kintree) {
  return dispatch_device(dofs, [&](auto d) {
    return d.kin_fwd(dofs, nodes, scans, gens, kintree)[0];
  });
}

std::tuple<Tensor, Tensor> kin_forward_with_ht_op(
    Tensor dofs, Tensor nodes, Tensor scans, Tensor gens, Tensor kintree) {
  auto r = dispatch_device(dofs, [&](auto d) {
    return d.kin_fwd(dofs, nodes, scans, gens, kintree);
  });
  return {r[0], r[1]};
}

Tensor kin_deriv_op(
    Tensor dVdx,
    Tensor hts,
    Tensor dofs,
    Tensor nodes,
    Tensor scans,
    Tensor gens,
    Tensor kintree) {
  return dispatch_device(hts, [&](auto d) {
    return d.kin_deriv(dVdx, hts, dofs, nodes, scans, gens, kintree);
  });
}

Tensor kin_inverse_op(
    Tensor coords, Tensor parent, Tensor fx, Tensor fy, Tensor fz, Tensor dt) {
  return dispatch_device(coords, [&](auto d) {
    return d.kin_inv(coords, parent, fx, fy, fz, dt);
  });
}

std::vector<Tensor> kin_stencil_op(
    int64_t op, std::vector<Tensor> args, int64_t i0, int64_t i1) {
  TORCH_CHECK(!args.empty(), "kin_stencil requires at least one tensor");
  return dispatch_device(
      args[0], [&](auto d) { return d.kin_stencil(op, args, i0, i1); });
}

// Keep exact tmol_constraint namespace (tested directly by test_cpp_lib.py).
TMOL_LIBRARY(tmol_constraint, m) {
  m.def("expand_constraint_candidates", TMOL_FN(&expand_constraint_op));
  m.def("get_torsion_angle", TMOL_FN(&torsion_angle_binding::call));
}

template <int64_t Id>
std::vector<Tensor> pose_score(
    Tensor xyz, std::vector<Tensor> args, bool pairs) {
  return exact_pose_binding::call(std::move(xyz), std::move(args), Id, pairs);
}

template <int64_t Id>
std::vector<Tensor> rotamer_score(
    Tensor xyz, std::vector<Tensor> args, bool pairs, bool topology_only) {
  return exact_rot_binding::call(
      std::move(xyz), std::move(args), Id, pairs, topology_only);
}

template <int64_t Id>
std::vector<Tensor> pair_pose_score(
    Tensor xyz,
    std::vector<Tensor> args,
    double reach,
    bool pairs,
    bool split) {
  return nb_pose_binding::call(
      std::move(xyz), std::move(args), Id, reach, pairs, split);
}

template <int64_t Id>
std::vector<Tensor> pair_rotamer_score(
    Tensor xyz, std::vector<Tensor> args, double reach, bool pairs) {
  return nb_rot_binding::call(
      std::move(xyz), std::move(args), Id, reach, pairs);
}

TMOL_LIBRARY(tmol_bridge, m) {
#define TMOL_REGISTER_PAIR(name, type, id)             \
  m.def("pose_" #name, TMOL_FN(&pair_pose_score<id>)); \
  m.def("rotamer_" #name, TMOL_FN(&pair_rotamer_score<id>));
  TMOL_ATOM_PAIR_SCORES(TMOL_REGISTER_PAIR)
  TMOL_CHARGE_PAIR_SCORES(TMOL_REGISTER_PAIR)
  TMOL_HBOND_SCORES(TMOL_REGISTER_PAIR)
#undef TMOL_REGISTER_PAIR
#define TMOL_REGISTER_SCORE(name, type, id, ...)  \
  m.def("pose_" #name, TMOL_FN(&pose_score<id>)); \
  m.def("rotamer_" #name, TMOL_FN(&rotamer_score<id>));
  TMOL_EXACT_SCORES(TMOL_REGISTER_SCORE)
#undef TMOL_REGISTER_SCORE
  // Keep the numeric entry points for existing graphs.
  m.def("exact_pose_score", TMOL_FN(&exact_pose_binding::call));
  m.def("exact_rotamer_score", TMOL_FN(&exact_rot_binding::call));
  m.def("connected_rotamer_dispatch", TMOL_FN(&connected_rotamer_dispatch_op));
  m.def("na_torsion_pose", TMOL_FN(&na_pose_binding::call));
  m.def("na_torsion_native", TMOL_FN(&na_torsion_native_op));
  m.def("na_rotamer_topology", TMOL_FN(&na_rotamer_topology_op));
  m.def("armijo", TMOL_FN(&armijo_op));
  m.def(
      "lbfgs_op(int op, Tensor(a!)[] args, int i0, int i1) -> ()",
      TMOL_FN(&lbfgs_op));
  m.def("leaf_atoms", TMOL_FN(&leaf_atoms_binding::call));
  m.def("io_op", TMOL_FN(&io_op));
  m.def(
      "conformer_inplace(int op, Tensor(a!) target, Tensor[] args, int i0, int "
      "i1) -> ()",
      TMOL_FN(&conformer_inplace_op));
  m.def("conformer_op", TMOL_FN(&conformer_op));
  m.def("dun_sample_chi", TMOL_FN(&dun_sample_chi_op));
  m.def("kin_forward", TMOL_FN(&kin_op_binding::call));
  m.def("kin_forward_only", TMOL_FN(&kin_forward_only_op));
  m.def("kin_forward_with_ht", TMOL_FN(&kin_forward_with_ht_op));
  m.def("kin_deriv", TMOL_FN(&kin_deriv_op));
  m.def("kin_inverse", TMOL_FN(&kin_inverse_op));
  m.def("kin_stencil", TMOL_FN(&kin_stencil_op));
  m.def("nb_pose_score", TMOL_FN(&nb_pose_binding::call));
  m.def("nb_rotamer_score", TMOL_FN(&nb_rot_binding::call));
  m.def("ljlk_elec_pose_score", TMOL_FN(&ljlk_elec_pose_binding::call));
  m.def("weighted_fused_score_sum", TMOL_FN(&weighted_fused_sum_binding::call));
  m.def(
      "build_compact_block_neighbors",
      TMOL_FN(&build_compact_block_neighbors_op));
  m.def("rotamer_spheres", TMOL_FN(&rotamer_spheres_op));
  m.def("rotamer_dispatch_page", TMOL_FN(&rotamer_dispatch_page_op));
  m.def("ljlk_elec_rotamer_dispatch", TMOL_FN(&ljlk_elec_rotamer_dispatch_op));
  m.def(
      "ljlk_elec_weighted_rotamer_scores",
      TMOL_FN(&ljlk_elec_weighted_rotamer_scores_op));
  m.def(
      "hbond_neighbor_reach",
      TMOL_FN(&score::hbond::potentials::hbond_neighbor_reach));
  m.def("hbond_bases", TMOL_FN(&hbond_bases_op));
  m.def("gather_hbond_bases", TMOL_FN(&gather_hbond_bases_op));
  m.def("water_gen", TMOL_FN(&water_gen_binding::call));
#define TMOL_REGISTER_WATER_PAIR(name, type)                               \
  m.def("pose_" #name, TMOL_FN(&water_pair_pose_score<WaterScore::name>)); \
  m.def(                                                                   \
      "rotamer_" #name,                                                    \
      TMOL_FN(&lk_ball_rot_binding<WaterScore::name>::call));
  TMOL_WATER_PAIR_SCORES(TMOL_REGISTER_WATER_PAIR)
#undef TMOL_REGISTER_WATER_PAIR
  // Existing Torch graphs use the original operator names.
  m.def("lk_ball_pose_score", TMOL_FN(&lk_ball_pose_score_op));
  m.def(
      "lk_ball_pose_score_water",
      TMOL_FN(&water_pair_pose_score<WaterScore::lk_ball, true>));
  m.def(
      "lk_ball_rotamer_score",
      TMOL_FN(&lk_ball_rot_binding<WaterScore::lk_ball>::call));
  m.def("pack_build_ig", TMOL_FN(&pack_build_ig_op));
  m.def("pack_stream_ig", TMOL_FN(&pack_stream_ig_op));
  m.def("pack_anneal", TMOL_FN(&pack_anneal_op));
  m.def("pack_validate_energies", TMOL_FN(&pack_validate_energies_op));
}

}  // namespace tmol::torch_bridge

// Folded WholePosePlan PyTorch entry point (called directly from
// tmol/native.cpp).
namespace tmol::kernels {
#ifdef WITH_CUDA
void execute_whole_pose_plan_cuda_entry(
    void* stream_ptr,
    TensorSpan a,
    TensorRef energy_out,
    const TensorRef* grad_out,
    TensorRef workspace_ref,
    uint64_t term_mask,
    uint64_t flags,
    double shared_reach,
    bool precise);
#endif

std::vector<tmol::native::Tensor> torch_whole_pose_plan_forward(
    std::vector<tmol::native::Tensor> inputs,
    int64_t term_mask_i,
    int64_t flags_i,
    double shared_reach,
    bool compute_grad,
    bool precise) {
  TORCH_CHECK(inputs.size() >= 11, "WholePosePlan requires >= 11 inputs");
  for (auto& t : inputs) t = tmol::torch_bridge::ensure_contig(t);
  auto const& coords = inputs[0];
  auto const& block_type = inputs[4];
  TORCH_CHECK(coords.dim() == 3, "WholePosePlan coords must be 3D");
  TORCH_CHECK(block_type.dim() == 2, "WholePosePlan block_type must be 2D");
  auto st = coords.scalar_type();
  TORCH_CHECK(
      st == tmol::native::ScalarType::Float
          || st == tmol::native::ScalarType::Double,
      "WholePosePlan requires float32 or float64 coordinates");
  for (size_t i = 1; i < inputs.size(); ++i) {
    TORCH_CHECK(
        inputs[i].device() == coords.device(),
        "WholePosePlan operands must all live on the same device");
  }
  int64_t const poses = coords.size(0);
  int64_t const atoms = coords.size(1);
  int64_t const blocks = block_type.size(1);
  uint64_t const term_mask = uint64_t(term_mask_i);
  uint64_t const flags = uint64_t(flags_i);
  bool const is_cuda = coords.is_cuda();
  TORCH_CHECK(
      is_cuda || coords.device().is_cpu(),
      "WholePosePlan supports CPU and CUDA tensors only");
  int const bits = st == tmol::native::ScalarType::Double ? 64 : 32;

  std::array<TensorRef, 160> refs{};
  TORCH_CHECK(inputs.size() <= refs.size(), "WholePosePlan operand overflow");
  for (size_t i = 0; i < inputs.size(); ++i)
    refs[i] = tmol::torch_bridge::to_ref(inputs[i]);
  TensorSpan span{refs.data(), inputs.size()};

  uint64_t ws_bytes = whole_pose_plan_workspace_bytes(
      term_mask,
      poses,
      blocks,
      atoms,
      plan_layout(span, term_mask, flags).dun_dihedrals,
      bits,
      compute_grad,
      precise);

  auto opts = coords.options();
  auto energy = tmol::native::empty({poses}, opts);
  tmol::native::Tensor workspace;
  TensorRef ws_ref{nullptr, {int64_t(ws_bytes)}, 1, DType::U8};
  if (is_cuda) {
    workspace = tmol::native::empty(
        {int64_t(ws_bytes)}, opts.dtype(tmol::native::ScalarType::Byte));
    ws_ref.data = workspace.data_ptr();
  } else {
    // Reuse caller-thread scratch across score evaluations.
    thread_local std::vector<uint8_t> host_ws;
    if (host_ws.size() < ws_bytes) host_ws.resize(ws_bytes);
    ws_ref.data = host_ws.data();
  }

  tmol::native::Tensor grad;
  TensorRef grad_ref{};
  const TensorRef* grad_ptr = nullptr;
  if (compute_grad) {
    grad = tmol::native::empty({poses, atoms, 3}, opts);
    grad_ref = tmol::torch_bridge::to_ref(grad);
    grad_ptr = &grad_ref;
  }
  TensorRef energy_ref = tmol::torch_bridge::to_ref(energy);

  if (is_cuda) {
#ifdef WITH_CUDA
    tmol::native::CUDAGuard guard(coords.device());
    cudaStream_t stream = tmol::native::current_cuda_stream();
    execute_whole_pose_plan_cuda_entry(
        stream,
        span,
        energy_ref,
        grad_ptr,
        ws_ref,
        term_mask,
        flags,
        shared_reach,
        precise);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
    TORCH_CHECK(false, "WholePosePlan CUDA requested on CPU-only build");
#endif
  } else {
    tmol::torch_bridge::TorchParallelScope scope;
    execute_whole_pose_plan<Device::CPU>(
        nullptr,
        span,
        energy_ref,
        grad_ptr,
        ws_ref,
        term_mask,
        flags,
        shared_reach,
        precise);
  }

  if (compute_grad) return {energy, grad};
  return {energy};
}
}  // namespace tmol::kernels
