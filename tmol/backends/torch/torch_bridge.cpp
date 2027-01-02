// Unified PyTorch Stable ABI bridge (autograd, operator registry,
// WholePosePlan).
#include <array>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

#include <tmol/backends/torch/torch_dispatch_decls.hh>
#include <tmol/pack/compiled/annealer_policy.hh>
#include <tmol/score/common/whole_pose_scoring.hh>
#include <tmol/utility/tensor/autograd_operator.hh>
#include <tmol/utility/tensor/native_library.hh>
#ifdef WITH_MPS
#include <tmol/backends/metal/mps_dispatch.hh>
#endif

namespace tmol::torch_bridge {

extern template struct ExactDispatch<Device::CPU>;
extern template struct NonbondedDispatch<Device::CPU>;
extern template struct NeighborDispatch<Device::CPU>;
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

// Keep the anchor and MPS support explicit at each call site. The generic
// lambda delays member lookup until the backend has been selected.
#define TMOL_DEVICE(anchor, ...) \
  dispatch_device(anchor, [&](auto backend) { return backend.__VA_ARGS__; })
#define TMOL_WITH_MPS(anchor, ...) \
  dispatch_with_mps(anchor, [&](auto backend) { return backend.__VA_ARGS__; })

using tmol::native::autograd::AutogradContext;
using tmol::native::autograd::Function;
using tmol::native::autograd::tensor_list;

inline tensor_list pack_saved(
    std::initializer_list<Tensor> head,
    const tensor_list& mid,
    std::initializer_list<Tensor> tail = {}) {
  tensor_list out;
  out.reserve(head.size() + mid.size() + tail.size());
  out.insert(out.end(), head.begin(), head.end());
  out.insert(out.end(), mid.begin(), mid.end());
  out.insert(out.end(), tail.begin(), tail.end());
  return out;
}

template <size_t N, class Fn>
tensor_list single_grad(const tensor_list& grad_outputs, Fn&& fn) {
  tensor_list grads(N);
  if (grad_outputs[0].defined()) grads[0] = fn(grad_outputs[0]);
  return grads;
}

inline bool same_tensor_type(const Tensor& a, const Tensor& b) {
  return a.device() == b.device() && a.scalar_type() == b.scalar_type();
}

inline void check_fused_weights(const Tensor& w, const Tensor& coords) {
  TORCH_CHECK(w.dim() == 1 && w.size(0) == 4, "fused score requires 4 weights");
  TORCH_CHECK(
      same_tensor_type(w, coords),
      "fused score weights must match coordinate dtype and device");
}

inline const Tensor& arg_anchor(const tensor_list& args, const char* msg) {
  TORCH_CHECK(!args.empty(), msg);
  return args[0];
}

// ---------------------------------------------------------------------------
// Unified Autograd Functions
// ---------------------------------------------------------------------------

// args[1] maps each atom to its pose for both rotamer score families.
Tensor rotamer_gradient(const tensor_list& saved, const Tensor& grad) {
  auto weights = grad.index_select(1, saved[1]);
  while (weights.dim() < saved[0].dim()) weights = weights.unsqueeze(-1);
  return saved[0] * weights;
}

enum class ScoreFamily { Exact, Nonbonded };
enum class ScoreLayout { Pose, Rotamer };

// Capturable detects the presence of this member, even if its value is false.
template <ScoreLayout Layout>
struct ScoreCapture {};
template <>
struct ScoreCapture<ScoreLayout::Pose> {
  static constexpr bool capture_pose_gradient = true;
};

template <ScoreFamily Family, ScoreLayout Layout, class... Extra>
struct ScoreAutograd : Function<ScoreAutograd<Family, Layout, Extra...>>,
                       ScoreCapture<Layout> {
  static constexpr bool exact = Family == ScoreFamily::Exact;
  static constexpr bool rotamer = Layout == ScoreLayout::Rotamer;

  static tensor_list forward(
      AutogradContext* ctx,
      Tensor coords,
      const tensor_list& args,
      int64_t op,
      Extra... extra) {
    auto opts = std::tuple<Extra...>(extra...);
    bool const pair = std::get<exact ? 0 : 1>(opts);
    bool const req = coords.requires_grad();
    tensor_list res;
    if constexpr (exact) {
      res = dispatch_device(coords, [&](auto d) {
        if constexpr (!rotamer)
          return d.pose_fwd(op, coords, args, pair, req);
        else
          return d.rot_fwd(op, coords, args, pair, req, std::get<1>(opts));
      });
      if constexpr (rotamer) {
        if (std::get<1>(opts)) {
          // Keep the empty score, indices and any per-entry identities.
          res.erase(res.begin() + 1);
          ctx->mark_non_differentiable(res);
          return res;
        }
      }
    } else {
      double const reach = std::get<0>(opts);
      res = dispatch_with_mps(coords, [&](auto d) {
        if constexpr (rotamer)
          return d.nb_rot_fwd(op, coords, args, reach, pair, req);
        else
          return d.nb_pose_fwd(
              op, coords, args, reach, pair, req, std::get<2>(opts));
      });
    }
    Tensor score = std::move(res[0]), deriv = std::move(res[1]);
    // Exact pose returns its derivative. Other families return dispatch data.
    const Tensor& second = exact && !rotamer ? deriv : res[2];
    if (pair) {
      tensor_list saved;
      if constexpr (exact && rotamer) {
        saved.reserve(1 + args.size() + (res.size() > 2 ? res.size() - 2 : 0));
        saved.push_back(coords);
        saved.insert(saved.end(), args.begin(), args.end());
        saved.insert(saved.end(), res.begin() + 2, res.end());
        ctx->saved_data["n_args"] = int64_t(args.size());
      } else if constexpr (!exact || rotamer) {
        saved = pack_saved({coords}, args, {second});
      } else {
        saved = pack_saved({coords}, args);
      }
      ctx->save_for_backward(std::move(saved));
      ctx->saved_data["op_id"] = op;
    } else if constexpr (rotamer) {
      ctx->save_for_backward({deriv, args[1]});
    } else {
      score = score.reshape({score.size(0), score.size(1)});
      ctx->save_for_backward({deriv});
    }
    if constexpr (exact) ctx->mark_non_differentiable({second});
    if constexpr (exact || !rotamer) ctx->set_materialize_grads(false);
    return {score, second};
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    return single_grad<3 + sizeof...(Extra)>(
        grad_outputs, [&](const Tensor& g) {
          auto saved = ctx->get_saved_variables();
          if (saved.size() == (rotamer ? 2 : 1)) {
            if constexpr (rotamer) return rotamer_gradient(saved, g);
            return score::common::accumulate_whole_pose_gradients(saved[0], g);
          }
          int64_t op = ctx->saved_data["op_id"].toInt();
          const auto& c = saved[0];
          auto end = exact && rotamer
                         ? saved.begin() + 1 + ctx->saved_data["n_args"].toInt()
                         : saved.end() - (!exact);
          tensor_list args(saved.begin() + 1, end);
          if constexpr (exact && rotamer)
            return TMOL_DEVICE(c, rot_bwd(op, c, args, {end, saved.end()}, g));
          else if constexpr (exact)
            return TMOL_DEVICE(c, pose_bwd(op, c, args, g));
          else if constexpr (rotamer)
            return TMOL_DEVICE(c, nb_rot_bwd(op, c, args, *end, g));
          else
            return TMOL_WITH_MPS(c, nb_pose_bwd(op, c, args, *end, g));
        });
  }
};

struct NaTorsionPoseAutograd : Function<NaTorsionPoseAutograd> {
  static constexpr bool capture_pose_gradient = true;
  static tensor_list forward(
      AutogradContext* ctx,
      Tensor c,
      const tensor_list& a,
      double pt,
      double bbs) {
    auto r = TMOL_DEVICE(c, na_score(c, a, pt, bbs, c.requires_grad(), {}));
    ctx->save_for_backward({r[1]});
    ctx->mark_non_differentiable({r[1]});
    return {r[0], r[1]};
  }
  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    return single_grad<4>(grad_outputs, [&](const Tensor& g) {
      auto d = ctx->get_saved_variables()[0];
      return TMOL_DEVICE(d, na_bwd(d, g));
    });
  }
};

template <bool Weighted>
struct GetTorsionAngleAutograd : Function<GetTorsionAngleAutograd<Weighted>> {
  static Tensor forward(AutogradContext* ctx, Tensor coords) {
    auto r = TMOL_DEVICE(coords, torsion_angle(coords));
    if constexpr (!Weighted) {
      ctx->save_for_backward({r[1].select(0, 0)});
      return r[0].select(0, 0);
    }
    ctx->save_for_backward({r[1]});
    return r[0];
  }
  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    auto saved = ctx->get_saved_variables()[0], g = grad_outputs[0];
    while (g.dim() < saved.dim()) g = g.unsqueeze(-1);
    if constexpr (Weighted) return {(saved * g).sum(0)};
    return {saved * g};
  }
};

struct LeafAtomsAutograd : Function<LeafAtomsAutograd> {
  static Tensor forward(AutogradContext* ctx, Tensor c, const tensor_list& a) {
    auto all = pack_saved({c}, a);
    Tensor out = TMOL_DEVICE(c, leaf_atoms(false, all));
    ctx->save_for_backward(std::move(all));
    return out;
  }
  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    auto s = ctx->get_saved_variables();
    s.push_back(grad_outputs[0].contiguous());
    return {TMOL_DEVICE(s[0], leaf_atoms(true, s)), Tensor()};
  }
};

struct KinematicAutograd : Function<KinematicAutograd> {
  static Tensor forward(
      AutogradContext* ctx,
      Tensor dofs,
      Tensor nf,
      Tensor sf,
      Tensor gf,
      Tensor nb,
      Tensor sb,
      Tensor gb,
      Tensor kt) {
    auto r = TMOL_DEVICE(dofs, kin_fwd(dofs, nf, sf, gf, kt));
    ctx->save_for_backward({r[1], dofs, nb, sb, gb, kt});
    return r[0];
  }
  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    return single_grad<8>(grad_outputs, [&](const Tensor& g) {
      auto s = ctx->get_saved_variables();
      return TMOL_DEVICE(
          s[0], kin_deriv(g, s[0], s[1], s[2], s[3], s[4], s[5]));
    });
  }
};

struct LJLKElecPoseAutograd : Function<LJLKElecPoseAutograd> {
  static constexpr bool capture_pose_gradient = true;
  static tensor_list forward(
      AutogradContext* ctx,
      Tensor c,
      const tensor_list& a,
      Tensor w,
      bool weighted,
      int64_t n_valid) {
    TORCH_CHECK(
        a.size() > 25 && a[25].numel() != 0,
        "fused LJ/LK + electrostatics requires compact block neighbors");
    TORCH_CHECK(
        n_valid >= -1 && n_valid <= a[0].numel(),
        "valid rotamer count must be -1 or within rotamer storage size");
    if (weighted) check_fused_weights(w, c);
    bool req = c.requires_grad();
    auto r =
        TMOL_DEVICE(c, ljlk_elec_pose_fwd(c, a, w, weighted, req, n_valid));
    ctx->save_for_backward({r[1]});
    return {r[0]};
  }
  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    return single_grad<5>(grad_outputs, [&](const Tensor& g) {
      return score::common::accumulate_whole_pose_gradients(
          ctx->get_saved_variables()[0], g);
    });
  }
};

struct WeightedFusedSumAutograd : Function<WeightedFusedSumAutograd> {
  static tensor_list forward(
      AutogradContext* ctx, Tensor lanes, Tensor w, int64_t fb, int64_t fw) {
    TORCH_CHECK(
        lanes.dim() == 2 && w.dim() == 2 && w.size(1) == 1,
        "weighted score reduction expects [lane, pose] scores and [lane, 1] "
        "weights");
    TORCH_CHECK(
        same_tensor_type(lanes, w),
        "score lanes and weights must have the same dtype and device");
    TORCH_CHECK(
        fb >= 0 && fw > 0 && fb < lanes.size(0)
            && lanes.size(0) == w.size(0) - fw + 1,
        "invalid fused score-lane mapping");
    Tensor out = TMOL_DEVICE(lanes, weighted_fused_sum_fwd(lanes, w, fb, fw));
    ctx->save_for_backward({w});
    ctx->saved_data["n_lanes"] = lanes.size(0);
    ctx->saved_data["f_begin"] = fb;
    ctx->saved_data["f_width"] = fw;
    return {out};
  }
  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    return single_grad<4>(grad_outputs, [&](const Tensor& g) {
      auto& d = ctx->saved_data;
      auto w = ctx->get_saved_variables()[0];
      int64_t nl = d["n_lanes"].toInt(), fb = d["f_begin"].toInt(),
              fw = d["f_width"].toInt();
      return TMOL_DEVICE(g, weighted_fused_sum_bwd(g, w, nl, fb, fw));
    });
  }
};

struct WaterGenAutograd : Function<WaterGenAutograd> {
  static Tensor forward(AutogradContext* ctx, Tensor c, const tensor_list& a) {
    Tensor waters = TMOL_WITH_MPS(c, water_gen_fwd(c, a));
    ctx->save_for_backward(pack_saved({c}, a));
    return waters;
  }
  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    return single_grad<2>(grad_outputs, [&](const Tensor& g) {
      auto s = ctx->get_saved_variables();
      return TMOL_WITH_MPS(
          s[0], water_gen_bwd(g, s[0], {s.begin() + 1, s.end()}));
    });
  }
};

template <WaterScore Op, bool Pose, class... Extra>
struct LKBallAutograd : Function<LKBallAutograd<Op, Pose, Extra...>> {
  static tensor_list forward(
      AutogradContext* ctx,
      Tensor c,
      Tensor w,
      const tensor_list& a,
      Extra... extra) {
    std::tuple<Extra...> opts(extra...);
    double max_dis = std::get<Pose ? 1 : 0>(opts);
    bool bp = std::get<Pose ? 2 : 1>(opts);
    if constexpr (Pose) {
      const auto& meta = std::get<0>(opts);
      if (!meta.empty()) {
        TORCH_CHECK(
            c.is_cuda() && c.scalar_type() == tmol::native::kFloat32,
            "Joint LK-ball water derivatives require CUDA float32");
        TORCH_CHECK(
            a.size() == 24 && meta.size() == detail::water_input_count,
            "Invalid LK-ball score/water metadata");
      }
    }
    auto r = dispatch_with_mps(c, [&](auto d) {
      if constexpr (Pose)
        return d.lk_ball_pose_fwd(Op, c, w, a, max_dis, bp);
      else
        return d.lk_ball_rot_fwd(Op, c, w, a, max_dis, bp);
    });
    auto saved = pack_saved({c, w}, a, {r[1]});
    if constexpr (Pose) {
      if (!bp) r[0] = r[0].reshape({r[0].size(0), r[0].size(1)});
      const auto& meta = std::get<0>(opts);
      saved.insert(saved.end(), meta.begin(), meta.end());
      ctx->saved_data["n_args"] = int64_t(a.size());
      ctx->saved_data["bp"] = bp;
      ctx->saved_data["split"] = std::get<3>(opts);
      ctx->set_materialize_grads(false);
    }
    ctx->save_for_backward(std::move(saved));
    return r;
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list grad_outputs) {
    tensor_list grads(3 + sizeof...(Extra));
    const auto& g = grad_outputs[0];
    if (!g.defined()) return grads;
    auto s = ctx->get_saved_variables();
    auto end =
        Pose ? s.begin() + 2 + ctx->saved_data["n_args"].toInt() : s.end() - 1;
    tensor_list a(s.begin() + 2, end);
    auto& c = s[0];
    tensor_list r;
    if constexpr (Pose) {
      bool bp = ctx->saved_data["bp"].toBool(),
           sp = ctx->saved_data["split"].toBool();
      Tensor up = bp ? g : g.unsqueeze(-1).unsqueeze(-1);
      r = TMOL_WITH_MPS(
          c,
          lk_ball_pose_bwd(
              Op, c, s[1], a, *end, up, bp, sp, {end + 1, s.end()}));
    } else {
      r = TMOL_DEVICE(c, lk_ball_rot_bwd(Op, c, s[1], a, *end, g));
    }
    grads[0] = std::move(r[0]);
    grads[1] = std::move(r[1]);
    return grads;
  }
};

// ---------------------------------------------------------------------------
// Operator entry points
// ---------------------------------------------------------------------------

tensor_list build_compact_block_neighbors_op(
    Tensor rot_coords, tensor_list args, double reach) {
  TORCH_CHECK(
      args.size() >= 7, "build_compact_block_neighbors expects >= 7 args");
  const Tensor& first_bt = args[1];
  const Tensor& movable = args[6];
  TORCH_CHECK(
      rot_coords.dim() == 2 && rot_coords.size(1) == 3,
      "rot_coords must have shape [n_atoms, 3]");
  TORCH_CHECK(
      first_bt.dim() == 2,
      "first_rot_block_type must have shape [n_poses, max_n_blocks]");
  int64_t np = first_bt.size(0), mb = first_bt.size(1);
  TORCH_CHECK(
      movable.dim() == 2
          && ((movable.size(0) == 0 && movable.size(1) == 0)
              || (movable.size(0) == np && movable.size(1) == mb)),
      "movable_blocks must have shape [n_poses, max_n_blocks], or [0, 0] to "
      "treat every block as movable");
  int64_t nr = args[0].dim() == 1 ? args[0].size(0) : -1;
  for (int i : {0, 2, 3, 4, 5})
    TORCH_CHECK(
        args[i].dim() == 1 && (i == 5 || args[i].size(0) == nr),
        "build_compact_block_neighbors rotamer metadata shapes must match");
  int64_t constexpr max_i = std::numeric_limits<int32_t>::max();
  TORCH_CHECK(np <= max_i, "compact block-neighbor indexing exceeds int32");
  TORCH_CHECK(
      mb <= 65535,
      "compact block-neighbor indexing supports at most 65,535 blocks");
  int64_t pairs = mb * (mb + 1) / 2;
  TORCH_CHECK(
      pairs == 0 || np <= (max_i - 1) / pairs,
      "compact block-neighbor indexing exceeds int32 capacity");
  return {TMOL_WITH_MPS(
      rot_coords, build_compact_block_neighbors(rot_coords, args, reach))};
}

tensor_list rotamer_spheres_op(Tensor coords, tensor_list args) {
  TORCH_CHECK(args.size() == 6, "rotamer_spheres expects 6 input tensors");
  return TMOL_WITH_MPS(coords, rotamer_spheres(coords, args));
}

Tensor rotamer_dispatch_page_op(
    Tensor spheres, tensor_list args, double reach, int64_t b, int64_t e) {
  TORCH_CHECK(args.size() == 5, "rotamer_dispatch_page expects 5 inputs");
  TORCH_CHECK(b >= 0 && e >= b, "invalid rotamer_dispatch_page range");
  return TMOL_WITH_MPS(
      spheres, rotamer_dispatch_page(spheres, args, reach, b, e));
}

tensor_list ljlk_elec_weighted_rotamer_scores_op(
    Tensor c, tensor_list a, double md, Tensor w, Tensor og, Tensor disp) {
  TORCH_CHECK(
      a.size() == 26,
      "ljlk_elec_weighted_rotamer_scores expects 26 input tensors");
  TORCH_CHECK(
      !tmol::native::GradMode::is_enabled()
          || (!c.requires_grad() && !w.requires_grad()),
      "weighted fused rotamer scoring requires the autograd module wrapper");
  check_fused_weights(w, c);
  bool hg = og.numel() != 0;
  TORCH_CHECK(
      !hg
          || (og.dim() == 1 && same_tensor_type(og, c) && disp.dim() == 2
              && disp.size(0) == 3 && og.numel() == disp.size(1)),
      "invalid fused rotamer output gradients or forward dispatch");
  auto out = TMOL_WITH_MPS(c, ljlk_elec_weighted_rot(c, a, md, w, og, disp));
  TORCH_CHECK(
      !hg || out[0].numel() == 0,
      "fused rotamer backward must not produce a score table");
  return out;
}

Tensor hbond_base_indices_op(int64_t n_atoms, tensor_list args) {
  TORCH_CHECK(
      args.size() == 19 && n_atoms >= 0 && n_atoms <= INT32_MAX / 3,
      "Invalid hydrogen-bond base inputs");
  return TMOL_WITH_MPS(
      args[0], hbond_base_indices(n_atoms, detail::exact_args(args[0], args)));
}

void check_pack_inputs(const tensor_list& args, size_t n, int64_t chunk) {
  TORCH_CHECK(args.size() == n, "packing requires ", n, " tensors");
  TORCH_CHECK(
      chunk >= 1 && chunk <= INT32_MAX,
      "packing chunk size must be a positive int32");
  auto const dev = args.back().device();
  for (auto const& t : args)
    TORCH_CHECK(t.device() == dev, "packing tensors must share a device");
}

tensor_list pack_build_ig_op(
    int64_t bump, int64_t chunk, tensor_list args, int64_t n_unique) {
  check_pack_inputs(args, 8, chunk);
  return TMOL_DEVICE(args.back(), pack_build_ig(bump, chunk, n_unique, args));
}

tensor_list pack_stream_ig_op(int64_t op, int64_t chunk, tensor_list args) {
  constexpr std::array<size_t, 6> counts{3, 5, 3, 10, 7, 15};
  TORCH_CHECK(op >= 0 && op < 6, "invalid pack_stream_ig op");
  // The first two stages only record blocks and have no chunk width.
  check_pack_inputs(args, counts[op], op < 2 ? 1 : chunk);
  return TMOL_WITH_MPS(args.back(), pack_stream_ig(op, chunk, args));
}

tensor_list pack_anneal_op(
    int64_t max_rots,
    int64_t chunk,
    int64_t n_traj,
    tensor_list args,
    bool allow_metal) {
  // Tensor plans supply their own seeds instead of advancing the global RNG.
  bool const seeded = args.size() == 13;
  check_pack_inputs(args, seeded ? 13 : 12, chunk);
  TORCH_CHECK(
      !seeded || args[12].device().is_cpu() || args[12].is_cuda(),
      "explicit annealer seeds require CPU or CUDA");
  TORCH_CHECK(
      max_rots >= 0 && max_rots <= INT32_MAX,
      "annealer rotamer count exceeds int32");
  if (n_traj < 4 || n_traj > INT32_MAX)
    throw std::invalid_argument(
        "annealer trajectory count is outside int32 capacity");
  (void)pack::compiled::AnnealerTrajectoryCounts(int(n_traj), true);
  if (allow_metal) {
    TORCH_CHECK(
        args[10].device().is_cpu(), "Metal offload requires CPU graph buffers");
    return ExactDispatch<Device::CPU>::pack_anneal(
        max_rots, chunk, n_traj, args, true);
  }
  return TMOL_WITH_MPS(args[10], pack_anneal(max_rots, chunk, n_traj, args));
}

tensor_list na_torsion_native_op(
    Tensor c, tensor_list a, double pt, double bbs, Tensor ew, bool derivs) {
  return TMOL_DEVICE(
      c, na_score(c, a, pt, bbs, derivs, derivs ? ew : Tensor()));
}

tensor_list na_rotamer_topology_op(tensor_list a) {
  TORCH_CHECK(a.size() == 12, "na_rotamer_topology expects 12 input tensors");
  return TMOL_DEVICE(a[0], na_topo(a));
}

std::tuple<Tensor, Tensor, Tensor> expand_constraint_op(
    tensor_list a, bool exp) {
  TORCH_CHECK(
      a.size() == 6 || (exp && a.size() == 7),
      "expected constraint topology and optional rotamer groups");
  auto r = TMOL_DEVICE(a[0], expand_constraint(a, exp));
  return {r[0], r[1], r[2]};
}

tensor_list armijo_op(int64_t op, tensor_list a, double f0, double f1) {
  TORCH_CHECK(a.size() >= 2, "armijo requires tensor inputs");
  return TMOL_DEVICE(a[1], armijo(op, a, f0, f1));
}

void lbfgs_op(int64_t op, tensor_list a, int64_t i0, int64_t i1) {
  TMOL_DEVICE(
      arg_anchor(a, "lbfgs_op requires tensor operands"),
      lbfgs_op(op, a, i0, i1));
}

tensor_list io_op(int64_t op, tensor_list a, double f0, int64_t i0) {
  return TMOL_DEVICE(
      arg_anchor(a, "io_op requires tensor inputs"), io_op(op, a, f0, i0));
}

void conformer_inplace_op(
    int64_t op, Tensor target, tensor_list a, int64_t i0, int64_t i1) {
  TMOL_DEVICE(target, conformer_inplace(op, target, a, i0, i1));
}

tensor_list conformer_op(
    int64_t op, tensor_list a, int64_t i0, int64_t i1, bool flag) {
  return TMOL_DEVICE(
      a[op == 3 ? 8 : (op == 5 ? 1 : 0)], conformer_op(op, a, i0, i1, flag));
}

tensor_list dun_sample_chi_op(tensor_list a, int64_t max_samples) {
  return TMOL_DEVICE(
      arg_anchor(a, "dun_sample_chi requires tensor inputs"),
      dun_sample_chi(a, max_samples));
}

// Batched scans append (n_poses, atoms_per_pose) to the ordinary scan inputs.
template <class... Dims>
std::tuple<Tensor, Tensor> kin_fwd_op(
    Tensor dofs, Tensor n, Tensor s, Tensor g, Tensor kt, Dims... dims) {
  auto r = dispatch_device(dofs, [&](auto d) {
    if constexpr (sizeof...(dims))
      return d.kin_fwd_batched(dofs, n, s, g, kt, dims...);
    else
      return d.kin_fwd(dofs, n, s, g, kt);
  });
  return {r[0], r[1]};
}

template <class... Dims>
Tensor kin_deriv_op(
    Tensor dx,
    Tensor hts,
    Tensor dofs,
    Tensor n,
    Tensor s,
    Tensor g,
    Tensor kt,
    Dims... dims) {
  return dispatch_device(hts, [&](auto d) {
    if constexpr (sizeof...(dims))
      return d.kin_deriv_batched(dx, hts, dofs, n, s, g, kt, dims...);
    else
      return d.kin_deriv(dx, hts, dofs, n, s, g, kt);
  });
}

Tensor kin_inverse_op(
    Tensor c, Tensor p, Tensor fx, Tensor fy, Tensor fz, Tensor dt) {
  return TMOL_DEVICE(c, kin_inv(c, p, fx, fy, fz, dt));
}

tensor_list kin_stencil_op(int64_t op, tensor_list a, int64_t i0, int64_t i1) {
  return TMOL_DEVICE(
      arg_anchor(a, "kin_stencil requires at least one tensor"),
      kin_stencil(op, a, i0, i1));
}

#undef TMOL_DEVICE
#undef TMOL_WITH_MPS

#define TMOL_AUTOGRAD(...) TMOL_FN(&native::AutogradOperator<__VA_ARGS__>::call)
#define TMOL_REG_AG(name, ...) m.def(#name, TMOL_AUTOGRAD(__VA_ARGS__))
#define TMOL_REGISTER(name) m.def(#name, TMOL_FN(&name##_op))

// Keep exact tmol_constraint namespace (tested directly by test_cpp_lib.py).
TMOL_LIBRARY(tmol_constraint, m) {
  m.def("expand_constraint_candidates", TMOL_FN(&expand_constraint_op));
  TMOL_REG_AG(weighted_torsion, GetTorsionAngleAutograd<true>);
  TMOL_REG_AG(get_torsion_angle, GetTorsionAngleAutograd<false>);
}

template <ScoreFamily F, ScoreLayout L, int64_t Id, class... Opts>
tensor_list score(Tensor xyz, tensor_list args, Opts... opts) {
  return ScoreAutograd<F, L, Opts...>::apply(xyz, args, Id, opts...);
}

template <WaterScore Op>
using LKBallPose =
    LKBallAutograd<Op, true, const tensor_list&, double, bool, bool>;
template <WaterScore Op>
using LKBallRot = LKBallAutograd<Op, false, double, bool>;

TMOL_LIBRARY(tmol_bridge, m) {
  constexpr auto NB = ScoreFamily::Nonbonded, EX = ScoreFamily::Exact;
  constexpr auto PO = ScoreLayout::Pose, RO = ScoreLayout::Rotamer;
#define TMOL_REG_PAIR(name, type, id, ...)                               \
  m.def("pose_" #name, TMOL_FN(&score<NB, PO, id, double, bool, bool>)); \
  m.def("rotamer_" #name, TMOL_FN(&score<NB, RO, id, double, bool>));
  TMOL_PAIR_SCORES(TMOL_REG_PAIR)
  TMOL_HBOND_SCORES(TMOL_REG_PAIR)
#undef TMOL_REG_PAIR
#define TMOL_REG_EXACT(name, id)                           \
  m.def("pose_" #name, TMOL_FN(&score<EX, PO, id, bool>)); \
  m.def("rotamer_" #name, TMOL_FN(&score<EX, RO, id, bool, bool>));
  TMOL_EXACT_SCORES(TMOL_REG_EXACT)
#undef TMOL_REG_EXACT
  TMOL_REG_AG(na_torsion_pose, NaTorsionPoseAutograd);
  TMOL_REGISTER(na_torsion_native);
  TMOL_REGISTER(na_rotamer_topology);
  TMOL_REGISTER(armijo);
  m.def(
      "lbfgs_op(int op, Tensor(a!)[] args, int i0, int i1) -> ()",
      TMOL_FN(&lbfgs_op));
  TMOL_REG_AG(leaf_atoms, LeafAtomsAutograd);
  m.def("io_op", TMOL_FN(&io_op));
  m.def(
      "conformer_inplace(int op, Tensor(a!) target, Tensor[] args, int i0, int "
      "i1) -> ()",
      TMOL_FN(&conformer_inplace_op));
  m.def("conformer_op", TMOL_FN(&conformer_op));
  TMOL_REGISTER(dun_sample_chi);
  TMOL_REG_AG(kin_forward, KinematicAutograd);
  m.def("kin_forward_with_ht", TMOL_FN(&kin_fwd_op<>));
  m.def("kin_forward_with_ht_batched", TMOL_FN(&kin_fwd_op<int64_t, int64_t>));
  m.def("kin_deriv", TMOL_FN(&kin_deriv_op<>));
  m.def("kin_deriv_batched", TMOL_FN(&kin_deriv_op<int64_t, int64_t>));
  TMOL_REGISTER(kin_inverse);
  TMOL_REGISTER(kin_stencil);
  TMOL_REG_AG(ljlk_elec_pose_score, LJLKElecPoseAutograd);
  TMOL_REG_AG(weighted_fused_score_sum, WeightedFusedSumAutograd);
  TMOL_REGISTER(build_compact_block_neighbors);
  TMOL_REGISTER(rotamer_spheres);
  TMOL_REGISTER(rotamer_dispatch_page);
  TMOL_REGISTER(ljlk_elec_weighted_rotamer_scores);
  TMOL_REGISTER(hbond_neighbor_reach);
  TMOL_REGISTER(hbond_base_indices);
  TMOL_REG_AG(water_gen, WaterGenAutograd);
#define TMOL_REG_WATER(name, type)                        \
  TMOL_REG_AG(pose_##name, LKBallPose<WaterScore::name>); \
  TMOL_REG_AG(rotamer_##name, LKBallRot<WaterScore::name>);
  TMOL_WATER_PAIR_SCORES(TMOL_REG_WATER)
#undef TMOL_REG_WATER
  TMOL_REGISTER(pack_build_ig);
  m.def(
      "pack_stream_ig(int op, int chunk_size, Tensor(a!)[] args) -> "
      "Tensor(a!)[]",
      TMOL_FN(&pack_stream_ig_op));
  m.def(
      "pack_anneal(int max_rots, int chunk, int n_traj, Tensor[] args, bool "
      "allow_metal=False) -> Tensor[]",
      TMOL_FN(&pack_anneal_op));
}

#undef TMOL_AUTOGRAD
#undef TMOL_REG_AG
#undef TMOL_REGISTER
}  // namespace tmol::torch_bridge
