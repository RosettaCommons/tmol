// Unified PyTorch Stable ABI bridge (autograd, operator registry,
// WholePosePlan).
#include <array>
#include <cstdint>
#include <tuple>
#include <vector>

#include <tmol/backends/torch/torch_exact_kernels.hh>
#include <tmol/backends/torch/torch_nonbonded_kernels.hh>
#include <tmol/pack/compiled/simulated_annealing.hh>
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
#endif

template <typename Fn>
auto dispatch_exact_dev(const Tensor& anchor, Fn&& fn) {
#ifdef WITH_CUDA
  if (anchor.is_cuda()) return fn(ExactDispatch<Device::CUDA>{});
#endif
  TORCH_CHECK(anchor.device().is_cpu(), "exact op requires CPU or CUDA tensor");
  return fn(ExactDispatch<Device::CPU>{});
}

template <typename Fn>
auto dispatch_nb_dev(const Tensor& anchor, Fn&& fn) {
#ifdef WITH_CUDA
  if (anchor.is_cuda()) return fn(NonbondedDispatch<Device::CUDA>{});
#endif
  TORCH_CHECK(
      anchor.device().is_cpu(), "nonbonded op requires CPU or CUDA tensor");
  return fn(NonbondedDispatch<Device::CPU>{});
}

using tmol::native::autograd::AutogradContext;
using tmol::native::autograd::tensor_list;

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
    auto res = dispatch_exact_dev(rot_coords, [&](auto d) {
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
      tensor_list saved;
      saved.reserve(1 + args.size());
      saved.push_back(rot_coords);
      saved.insert(saved.end(), args.begin(), args.end());
      ctx->save_for_backward(std::move(saved));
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
      grads[0] = dispatch_exact_dev(rot_coords, [&](auto d) {
        return d.pose_bwd(op_id, rot_coords, args, grad_outputs[0]);
      });
    }
    return grads;
  }
};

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
    auto res = dispatch_exact_dev(rot_coords, [&](auto d) {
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
      tensor_list saved;
      saved.reserve(1 + args.size() + (res.size() - 2));
      saved.push_back(rot_coords);
      saved.insert(saved.end(), args.begin(), args.end());
      saved.push_back(disp);
      for (size_t i = 3; i < res.size(); ++i) saved.push_back(res[i]);
      ctx->save_for_backward(std::move(saved));
      ctx->saved_data["op_id"] = op_id;
      ctx->saved_data["n_args"] = int64_t(args.size());
    } else {
      // args[1] is pose_ind_for_atom across all 6 terms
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
      auto saved_grad = saved[0];
      auto pose_ind_for_atom = saved[1];
      auto atom_ingrads = grad_outputs[0].index_select(1, pose_ind_for_atom);
      while (atom_ingrads.dim() < saved_grad.dim())
        atom_ingrads = atom_ingrads.unsqueeze(-1);
      grads[0] = saved_grad * atom_ingrads;
    } else {
      int64_t op_id = ctx->saved_data["op_id"].toInt();
      int64_t n_args = ctx->saved_data["n_args"].toInt();
      Tensor rot_coords = saved[0];
      std::vector<Tensor> args(saved.begin() + 1, saved.begin() + 1 + n_args);
      std::vector<Tensor> aux(saved.begin() + 1 + n_args, saved.end());
      grads[0] = dispatch_exact_dev(rot_coords, [&](auto d) {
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
    auto res = dispatch_exact_dev(coords, [&](auto d) {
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
    grads[0] = dispatch_exact_dev(
        saved[0], [&](auto d) { return d.na_bwd(saved[0], grad_outputs[0]); });
    return grads;
  }
};

class GetTorsionAngleAutograd
    : public tmol::native::autograd::Function<GetTorsionAngleAutograd> {
 public:
  static Tensor forward(AutogradContext* ctx, Tensor coords) {
    auto res = dispatch_exact_dev(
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
    std::vector<Tensor> all;
    all.reserve(1 + args.size());
    all.push_back(orig_coords);
    all.insert(all.end(), args.begin(), args.end());
    Tensor new_coords = dispatch_exact_dev(
        orig_coords, [&](auto d) { return d.leaf_atoms(false, all); });
    tensor_list saved;
    saved.reserve(1 + args.size());
    saved.push_back(orig_coords);
    saved.insert(saved.end(), args.begin(), args.end());
    ctx->save_for_backward(std::move(saved));
    return new_coords;
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    auto saved = ctx->get_saved_variables();
    std::vector<Tensor> all;
    all.reserve(saved.size() + 1);
    all.insert(all.end(), saved.begin(), saved.end());
    all.push_back(grad_outputs[0].contiguous());
    Tensor d_orig = dispatch_exact_dev(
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
    auto res = dispatch_exact_dev(dofs, [&](auto d) {
      return d.kin_fwd(dofs, nodes_f, scans_f, gens_f, kintree);
    });
    ctx->save_for_backward({res[1], dofs, nodes_b, scans_b, gens_b, kintree});
    return res[0];
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    auto s = ctx->get_saved_variables();
    Tensor ddof = dispatch_exact_dev(s[0], [&](auto d) {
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
    std::vector<Tensor> res;
#ifdef WITH_MPS
    if (rot_coords.is_mps()) {
      res = MpsDispatch::nb_pose_fwd(
          op_id,
          rot_coords,
          args,
          max_dis,
          output_block_pair,
          rot_coords.requires_grad());
    } else
#endif
    {
      res = dispatch_nb_dev(rot_coords, [&](auto d) {
        return d.nb_pose_fwd(
            op_id,
            rot_coords,
            args,
            max_dis,
            output_block_pair,
            rot_coords.requires_grad(),
            allow_split_pairs);
      });
    }
    Tensor score = std::move(res[0]);
    Tensor dscore = std::move(res[1]);
    Tensor nb = std::move(res[2]);
    if (output_block_pair) {
      tensor_list saved;
      saved.reserve(2 + args.size());
      saved.push_back(rot_coords);
      saved.insert(saved.end(), args.begin(), args.end());
      saved.push_back(nb);
      ctx->save_for_backward(std::move(saved));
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
      Tensor rot_coords = saved[0];
      Tensor nb = saved.back();
      std::vector<Tensor> args(saved.begin() + 1, saved.end() - 1);
#ifdef WITH_MPS
      if (rot_coords.is_mps()) {
        grads[0] = MpsDispatch::nb_pose_bwd(
            op_id, rot_coords, args, nb, grad_outputs[0]);
      } else
#endif
      {
        grads[0] = dispatch_nb_dev(rot_coords, [&](auto d) {
          return d.nb_pose_bwd(op_id, rot_coords, args, nb, grad_outputs[0]);
        });
      }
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
    std::vector<Tensor> res;
#ifdef WITH_MPS
    if (rot_coords.is_mps()) {
      res = MpsDispatch::nb_rot_fwd(
          op_id,
          rot_coords,
          args,
          max_dis,
          output_block_pair,
          rot_coords.requires_grad());
    } else
#endif
    {
      res = dispatch_nb_dev(rot_coords, [&](auto d) {
        return d.nb_rot_fwd(
            op_id,
            rot_coords,
            args,
            max_dis,
            output_block_pair,
            rot_coords.requires_grad());
      });
    }
    Tensor score = std::move(res[0]);
    Tensor dscore = std::move(res[1]);
    Tensor disp = std::move(res[2]);
    if (output_block_pair) {
      tensor_list saved;
      saved.reserve(2 + args.size());
      saved.push_back(rot_coords);
      saved.insert(saved.end(), args.begin(), args.end());
      saved.push_back(disp);
      ctx->save_for_backward(std::move(saved));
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
      auto sg = saved[0];
      auto ing = grad_outputs[0].index_select(1, saved[1]);
      while (ing.dim() < sg.dim()) ing = ing.unsqueeze(-1);
      grads[0] = sg * ing;
    } else {
      int64_t op_id = ctx->saved_data["op_id"].toInt();
      Tensor rot_coords = saved[0];
      Tensor disp = saved.back();
      std::vector<Tensor> args(saved.begin() + 1, saved.end() - 1);
      grads[0] = dispatch_nb_dev(rot_coords, [&](auto d) {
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
        args[25].numel() != 0,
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
    auto res = dispatch_nb_dev(rot_coords, [&](auto d) {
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
    Tensor out = dispatch_nb_dev(score_lanes, [&](auto d) {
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
    grads[0] = dispatch_nb_dev(grad_outputs[0], [&](auto d) {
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
    Tensor waters;
#ifdef WITH_MPS
    if (rot_coords.is_mps()) {
      waters = MpsDispatch::water_gen_fwd(rot_coords, args);
    } else
#endif
    {
      waters = dispatch_exact_dev(rot_coords, [&](auto d) {
        return d.water_gen_fwd(rot_coords, args);
      });
    }
    tensor_list saved;
    saved.reserve(1 + args.size());
    saved.push_back(rot_coords);
    saved.insert(saved.end(), args.begin(), args.end());
    ctx->save_for_backward(std::move(saved));
    return waters;
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    tensor_list grads(2);
    if (!grad_outputs[0].defined()) return grads;
    auto saved = ctx->get_saved_variables();
    Tensor rot_coords = saved[0];
    std::vector<Tensor> args(saved.begin() + 1, saved.end());
#ifdef WITH_MPS
    if (rot_coords.is_mps()) {
      grads[0] = MpsDispatch::water_gen_bwd(grad_outputs[0], rot_coords, args);
    } else
#endif
    {
      grads[0] = dispatch_exact_dev(rot_coords, [&](auto d) {
        return d.water_gen_bwd(grad_outputs[0], rot_coords, args);
      });
    }
    return grads;
  }
};

struct WaterMetaBox {
  tensor_list tensors;
};

class LKBallPoseAutograd
    : public tmol::native::autograd::Function<LKBallPoseAutograd> {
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
    std::vector<Tensor> res;
#ifdef WITH_MPS
    if (rot_coords.is_mps()) {
      res = MpsDispatch::lk_ball_pose_fwd(
          rot_coords, water_coords, args, max_dis, output_block_pair);
    } else
#endif
    {
      res = dispatch_nb_dev(rot_coords, [&](auto d) {
        return d.lk_ball_pose_fwd(
            rot_coords, water_coords, args, max_dis, output_block_pair);
      });
    }
    Tensor score = std::move(res[0]);
    Tensor nb = std::move(res[1]);
    if (!output_block_pair)
      score = score.reshape({score.size(0), score.size(1)});
    tensor_list saved;
    saved.reserve(3 + args.size() + water_meta.tensors.size());
    saved.push_back(rot_coords);
    saved.push_back(water_coords);
    saved.insert(saved.end(), args.begin(), args.end());
    saved.push_back(nb);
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
    Tensor rot_coords = saved[0], water_coords = saved[1];
    std::vector<Tensor> args(saved.begin() + 2, saved.begin() + 2 + n_args);
    Tensor nb = saved[2 + n_args];
    std::vector<Tensor> wmeta(saved.begin() + 3 + n_args, saved.end());
    Tensor dTdV = grad_outputs[0];
    if (!bp) dTdV = dTdV.unsqueeze(-1).unsqueeze(-1);
    std::vector<Tensor> res;
#ifdef WITH_MPS
    if (rot_coords.is_mps()) {
      res = MpsDispatch::lk_ball_pose_bwd(
          rot_coords, water_coords, args, nb, dTdV, bp);
    } else
#endif
    {
      res = dispatch_nb_dev(rot_coords, [&](auto d) {
        return d.lk_ball_pose_bwd(
            rot_coords, water_coords, args, nb, dTdV, bp, split, wmeta);
      });
    }
    grads[0] = std::move(res[0]);
    grads[1] = std::move(res[1]);
    return grads;
  }
};

class LKBallRotamerAutograd
    : public tmol::native::autograd::Function<LKBallRotamerAutograd> {
 public:
  static std::vector<Tensor> forward(
      AutogradContext* ctx,
      Tensor rot_coords,
      Tensor water_coords,
      std::vector<Tensor> args,
      double max_dis,
      bool output_block_pair) {
    std::vector<Tensor> res;
#ifdef WITH_MPS
    if (rot_coords.is_mps()) {
      res = MpsDispatch::lk_ball_rot_fwd(
          rot_coords, water_coords, args, max_dis, output_block_pair);
    } else
#endif
    {
      res = dispatch_nb_dev(rot_coords, [&](auto d) {
        return d.lk_ball_rot_fwd(
            rot_coords, water_coords, args, max_dis, output_block_pair);
      });
    }
    tensor_list saved;
    saved.reserve(3 + args.size());
    saved.push_back(rot_coords);
    saved.push_back(water_coords);
    saved.insert(saved.end(), args.begin(), args.end());
    saved.push_back(res[1]);
    ctx->save_for_backward(std::move(saved));
    return res;
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    tensor_list grads(5);
    if (!grad_outputs[0].defined()) return grads;
    auto saved = ctx->get_saved_variables();
    Tensor rot_coords = saved[0], water_coords = saved[1], disp = saved.back();
    std::vector<Tensor> args(saved.begin() + 2, saved.end() - 1);
    auto res = dispatch_nb_dev(rot_coords, [&](auto d) {
      return d.lk_ball_rot_bwd(
          rot_coords, water_coords, args, disp, grad_outputs[0]);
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
using lk_ball_rot_binding = native::AutogradOperator<LKBallRotamerAutograd>;

std::vector<Tensor> build_compact_block_neighbors_op(
    Tensor rot_coords, std::vector<Tensor> args, double reach) {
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
#ifdef WITH_MPS
  if (rot_coords.is_mps())
    return {
        MpsDispatch::build_compact_block_neighbors(rot_coords, args, reach)};
#endif
  return {dispatch_nb_dev(rot_coords, [&](auto d) {
    return d.build_compact_block_neighbors(rot_coords, args, reach);
  })};
}

std::vector<Tensor> rotamer_spheres_op(
    Tensor rot_coords, std::vector<Tensor> args) {
#ifdef WITH_MPS
  if (rot_coords.is_mps())
    return MpsDispatch::rotamer_spheres(rot_coords, args);
#endif
  return dispatch_nb_dev(
      rot_coords, [&](auto d) { return d.rotamer_spheres(rot_coords, args); });
}

Tensor rotamer_dispatch_page_op(
    Tensor block_spheres,
    std::vector<Tensor> args,
    double reach,
    int64_t cand_begin,
    int64_t cand_end) {
  TORCH_CHECK(
      cand_begin >= 0 && cand_end >= cand_begin
          && cand_end <= std::numeric_limits<int32_t>::max(),
      "invalid hydrogen-bond rotamer dispatch candidate range");
#ifdef WITH_MPS
  if (block_spheres.is_mps())
    return MpsDispatch::rotamer_dispatch_page(
        block_spheres, args, reach, cand_begin, cand_end);
#endif
  return dispatch_nb_dev(block_spheres, [&](auto d) {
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
#ifdef WITH_MPS
  if (rot_coords.is_mps())
    return MpsDispatch::ljlk_elec_rotamer_dispatch(
        rot_coords, args, max_dis, cand_begin, cand_count);
#endif
  return dispatch_nb_dev(rot_coords, [&](auto d) {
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
  std::vector<Tensor> out;
#ifdef WITH_MPS
  if (rot_coords.is_mps()) {
    out = MpsDispatch::ljlk_elec_weighted_rot(
        rot_coords,
        args,
        max_dis,
        score_weights,
        output_gradients,
        shared_dispatch_indices);
  } else
#endif
  {
    out = dispatch_nb_dev(rot_coords, [&](auto d) {
      return d.ljlk_elec_weighted_rot(
          rot_coords,
          args,
          max_dis,
          score_weights,
          output_gradients,
          shared_dispatch_indices);
    });
  }
  TORCH_CHECK(
      output_gradients.numel() == 0 || out[0].numel() == 0,
      "fused rotamer backward must not produce a score table");
  return out;
}

std::vector<Tensor> hbond_bases_op(
    bool compute_coords, std::vector<Tensor> args) {
#ifdef WITH_MPS
  if (args[0].is_mps()) return MpsDispatch::hbond_bases(args);
#endif
  return dispatch_exact_dev(
      args[0], [&](auto d) { return d.hbond_bases(compute_coords, args); });
}

Tensor gather_hbond_bases_op(Tensor coords, Tensor indices) {
  return dispatch_exact_dev(
      coords, [&](auto d) { return d.gather_hbond_bases(coords, indices); });
}

std::vector<Tensor> lk_ball_pose_score_op(
    Tensor rot_coords,
    Tensor water_coords,
    std::vector<Tensor> args,
    double max_dis,
    bool output_block_pair,
    bool allow_split_backward) {
  return LKBallPoseAutograd::apply(
      rot_coords,
      water_coords,
      std::move(args),
      max_dis,
      output_block_pair,
      allow_split_backward,
      WaterMetaBox{});
}

std::vector<Tensor> lk_ball_pose_score_water_op(
    Tensor rot_coords,
    Tensor water_coords,
    std::vector<Tensor> args,
    std::vector<Tensor> water_meta,
    double max_dis,
    bool output_block_pair,
    bool allow_split_backward) {
  TORCH_CHECK(
      rot_coords.is_cuda()
          && rot_coords.scalar_type() == tmol::native::kFloat32,
      "Joint LK-ball water derivatives require CUDA float32");
  TORCH_CHECK(
      args.size() == 24 && water_meta.size() == 33,
      "Invalid LK-ball score/water metadata");
  water_meta.push_back(water_coords);
  return LKBallPoseAutograd::apply(
      rot_coords,
      water_coords,
      std::move(args),
      max_dis,
      output_block_pair,
      allow_split_backward,
      WaterMetaBox{std::move(water_meta)});
}

std::vector<Tensor> pack_build_ig_op(
    int64_t bump_check,
    int64_t chunk_size,
    int64_t n_unique_entries,
    std::vector<Tensor> args) {
  return dispatch_exact_dev(args[8], [&](auto d) {
    return d.pack_build_ig(bump_check, chunk_size, n_unique_entries, args);
  });
}

std::vector<Tensor> pack_stream_ig_op(
    int64_t op, int64_t chunk_size, std::vector<Tensor> args) {
#ifdef WITH_MPS
  if (args.back().is_mps())
    return MpsDispatch::pack_stream_ig(op, chunk_size, args);
#endif
  return dispatch_exact_dev(args.back(), [&](auto d) {
    return d.pack_stream_ig(op, chunk_size, args);
  });
}

std::vector<Tensor> pack_anneal_op(
    int64_t max_n_rots_per_pose,
    int64_t chunk_size,
    int64_t n_hitemp_traj,
    std::vector<Tensor> args) {
  if (n_hitemp_traj < 4 || n_hitemp_traj > INT32_MAX)
    throw std::invalid_argument(
        "annealer trajectory count is outside int32 capacity");
  pack::compiled::AnnealerTrajectoryCounts checked(int(n_hitemp_traj), true);
  (void)checked;
#ifdef WITH_MPS
  if (args[10].is_mps())
    return MpsDispatch::pack_anneal(
        max_n_rots_per_pose, chunk_size, n_hitemp_traj, args);
#endif
  return dispatch_exact_dev(args[10], [&](auto d) {
    return d.pack_anneal(max_n_rots_per_pose, chunk_size, n_hitemp_traj, args);
  });
}

Tensor pack_validate_energies_op(int64_t chunk_size, std::vector<Tensor> a) {
  TView<int, 2, Device::CPU> n_rots = TCAST(a[0]);
  TView<int, 2, Device::CPU> oneb = TCAST(a[1]);
  TView<int64_t, 1, Device::CPU> nb_row = TCAST(a[2]);
  TView<int32_t, 1, Device::CPU> nb_blk = TCAST(a[3]);
  TView<int64_t, 1, Device::CPU> nb_ch = TCAST(a[4]);
  TView<int64_t, 1, Device::CPU> ch_off = TCAST(a[5]);
  TView<float, 1, Device::CPU> e1 = TCAST(a[6]);
  TView<float, 1, Device::CPU> e2 = TCAST(a[7]);
  TView<int, 3, Device::CPU> assign = TCAST(a[8]);
  int n_poses = int(assign.size(0)), n_traj = int(assign.size(1));
  auto sc = TPack<float, 2, Device::CPU>::zeros({n_poses, n_traj});
  for (int p = 0; p < n_poses; ++p)
    for (int i = 0; i < n_traj; ++i)
      sc.view[p][i] = pack::compiled::total_energy_for_assignment(
          n_rots[p],
          oneb[p],
          int32_t(chunk_size),
          p,
          int(n_rots.size(1)),
          nb_row,
          nb_blk,
          nb_ch,
          ch_off,
          e1,
          e2,
          assign[p][i]);
  return sc.tensor;
}

std::vector<Tensor> na_torsion_native_op(
    Tensor coords,
    std::vector<Tensor> args,
    double pucker_temperature,
    double bin_blend_sdev,
    Tensor entry_weights,
    bool compute_derivs) {
  return dispatch_exact_dev(coords, [&](auto d) {
    return d.na_score(
        coords,
        args,
        pucker_temperature,
        bin_blend_sdev,
        compute_derivs,
        compute_derivs ? entry_weights : Tensor());
  });
}

std::vector<Tensor> na_rotamer_topology_op(std::vector<Tensor> args) {
  return dispatch_exact_dev(args[0], [&](auto d) { return d.na_topo(args); });
}

std::tuple<Tensor, Tensor, Tensor> expand_constraint_op(
    Tensor atoms,
    Tensor n_unique,
    Tensor unique_blocks,
    Tensor coord_offsets,
    Tensor n_conformers,
    Tensor first_conformer,
    bool expanded) {
  std::vector<Tensor> args = {
      atoms,
      n_unique,
      unique_blocks,
      coord_offsets,
      n_conformers,
      first_conformer};
  auto res = dispatch_exact_dev(
      atoms, [&](auto d) { return d.expand_constraint(args, expanded); });
  return {res[0], res[1], res[2]};
}

std::vector<Tensor> armijo_op(
    int64_t op, std::vector<Tensor> args, double f0, double f1) {
  return dispatch_exact_dev(
      args[1], [&](auto d) { return d.armijo(op, args, f0, f1); });
}

std::vector<Tensor> io_op(
    int64_t op, std::vector<Tensor> args, double f0, int64_t i0) {
  const Tensor& anchor = (op == 2) ? args[1] : args[0];
  return dispatch_exact_dev(
      anchor, [&](auto d) { return d.io_op(op, args, f0, i0); });
}

void conformer_inplace_op(
    int64_t op,
    Tensor target,
    std::vector<Tensor> args,
    int64_t i0,
    int64_t i1) {
  dispatch_exact_dev(target, [&](auto d) {
    d.conformer_inplace(op, target, args, i0, i1);
    return 0;
  });
}

std::vector<Tensor> conformer_op(
    int64_t op, std::vector<Tensor> args, int64_t i0, int64_t i1, bool flag) {
  const Tensor& anchor = (op == 3) ? args[8] : (op == 5 ? args[1] : args[0]);
  return dispatch_exact_dev(
      anchor, [&](auto d) { return d.conformer_op(op, args, i0, i1, flag); });
}

std::vector<Tensor> dun_sample_chi_op(
    std::vector<Tensor> args, int64_t max_samples) {
  return dispatch_exact_dev(
      args[0], [&](auto d) { return d.dun_sample_chi(args, max_samples); });
}

Tensor kin_forward_only_op(
    Tensor dofs, Tensor nodes, Tensor scans, Tensor gens, Tensor kintree) {
  return dispatch_exact_dev(dofs, [&](auto d) {
    return d.kin_fwd(dofs, nodes, scans, gens, kintree)[0];
  });
}

std::tuple<Tensor, Tensor> kin_forward_with_ht_op(
    Tensor dofs, Tensor nodes, Tensor scans, Tensor gens, Tensor kintree) {
  auto r = dispatch_exact_dev(dofs, [&](auto d) {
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
  return dispatch_exact_dev(hts, [&](auto d) {
    return d.kin_deriv(dVdx, hts, dofs, nodes, scans, gens, kintree);
  });
}

Tensor kin_inverse_op(
    Tensor coords, Tensor parent, Tensor fx, Tensor fy, Tensor fz, Tensor dt) {
  return dispatch_exact_dev(coords, [&](auto d) {
    return d.kin_inv(coords, parent, fx, fy, fz, dt);
  });
}

std::vector<Tensor> kin_stencil_op(
    int64_t op, std::vector<Tensor> args, int64_t i0, int64_t i1) {
  return dispatch_exact_dev(
      args[0], [&](auto d) { return d.kin_stencil(op, args, i0, i1); });
}

// Keep exact tmol_constraint namespace (tested directly by test_cpp_lib.py).
TMOL_LIBRARY(tmol_constraint, m) {
  m.def("expand_constraint_candidates", TMOL_FN(&expand_constraint_op));
  m.def("get_torsion_angle", TMOL_FN(&torsion_angle_binding::call));
}

TMOL_LIBRARY(tmol_bridge, m) {
  m.def("exact_pose_score", TMOL_FN(&exact_pose_binding::call));
  m.def("exact_rotamer_score", TMOL_FN(&exact_rot_binding::call));
  m.def("na_torsion_pose", TMOL_FN(&na_pose_binding::call));
  m.def("na_torsion_native", TMOL_FN(&na_torsion_native_op));
  m.def("na_rotamer_topology", TMOL_FN(&na_rotamer_topology_op));
  m.def("armijo", TMOL_FN(&armijo_op));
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
  m.def("hbond_bases", TMOL_FN(&hbond_bases_op));
  m.def("gather_hbond_bases", TMOL_FN(&gather_hbond_bases_op));
  m.def("water_gen", TMOL_FN(&water_gen_binding::call));
  m.def("lk_ball_pose_score", TMOL_FN(&lk_ball_pose_score_op));
  m.def("lk_ball_pose_score_water", TMOL_FN(&lk_ball_pose_score_water_op));
  m.def("lk_ball_rotamer_score", TMOL_FN(&lk_ball_rot_binding::call));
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
  int const bits = st == tmol::native::ScalarType::Double ? 64 : 32;

  std::array<TensorRef, 160> refs{};
  TORCH_CHECK(inputs.size() <= refs.size(), "WholePosePlan operand overflow");
  for (size_t i = 0; i < inputs.size(); ++i)
    refs[i] = tmol::torch_bridge::to_ref(inputs[i]);
  TensorSpan span{refs.data(), inputs.size()};

  int64_t dun_dih = 0;
  if (term_mask & PLAN_DUNBRACK) {
    size_t cur = 11;
    if (flags & PLAN_HAS_MOVABLE) ++cur;
    if (flags & PLAN_HAS_REF) ++cur;
    if (flags & PLAN_HAS_OFFSET) ++cur;
    if (flags & PLAN_HAS_ATOM_PATHS) ++cur;
    if (flags & PLAN_HAS_DOWNSTREAM) ++cur;
    if (term_mask & PLAN_LJLK_ELEC) cur += 11;
    if (term_mask & PLAN_LK_BALL) cur += 24;
    if (term_mask & PLAN_HBOND) cur += 18;
    if (term_mask & PLAN_CARTBONDED) cur += 15;
    TORCH_CHECK(
        cur + 19 < inputs.size(), "WholePosePlan Dunbrack out of range");
    TORCH_CHECK(
        inputs[cur + 19].dim() >= 2, "WholePosePlan Dunbrack table rank");
    dun_dih = inputs[cur + 19].size(1);
  }

  uint64_t ws_bytes = whole_pose_plan_workspace_bytes(
      term_mask,
      poses,
      blocks,
      atoms,
      dun_dih,
      bits,
      compute_grad,
      precise && bits == 32);
  TORCH_CHECK(ws_bytes != UINT64_MAX, "WholePosePlan workspace size overflow");

  auto opts = coords.options();
  auto energy = tmol::native::empty({poses}, opts);
  auto ws_opts = opts.dtype(tmol::native::ScalarType::Byte);
  auto workspace = tmol::native::empty({int64_t(ws_bytes + 64)}, ws_opts);
  uintptr_t raw_ws = reinterpret_cast<uintptr_t>(workspace.data_ptr());
  void* aligned_ws = reinterpret_cast<void*>((raw_ws + 63) & ~uintptr_t(63));
  TensorRef ws_ref{aligned_ws, {int64_t(ws_bytes)}, 1, DType::U8};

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
        precise && bits == 32);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
    TORCH_CHECK(false, "WholePosePlan CUDA requested on CPU-only build");
#endif
  } else {
    execute_whole_pose_plan<Device::CPU>(
        nullptr,
        span,
        energy_ref,
        grad_ptr,
        ws_ref,
        term_mask,
        flags,
        shared_reach,
        precise && bits == 32);
  }

  if (compute_grad) return {energy, grad};
  return {energy};
}
}  // namespace tmol::kernels
