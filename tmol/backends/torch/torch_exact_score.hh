// Exact-math Torch score dispatch (bonded, backbone, Dunbrack, disulfide,
// NA torsion, torsion angle, and constraint expansion).
#pragma once

#include <tmol/native_scores.hh>

#include <algorithm>
#include <array>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <vector>

#include <tmol/backends/torch/torch_exact_common.hh>
#include <tmol/kernels/rotamer_candidates.hh>
#include <tmol/kernels/score_bonded.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/pose_energy_accumulation.hh>

namespace tmol::torch_bridge {

namespace detail {
template <Device D, typename Int>
void fill_dunbrack_topology(
    ContextManager& mgr,
    TView<Int, 1, D> pose_ind_for_rot,
    TView<Int, 1, D> block_type_ind_for_rot,
    TView<Int, 2, D> disp) {
  int const n_rots = score::common::checked_dispatch_size(
      pose_ind_for_rot.size(0), "fill_dunbrack_topology");
  TORCH_CHECK(
      block_type_ind_for_rot.size(0) == n_rots && disp.size(0) == 3
          && disp.size(1) == n_rots,
      "dunbrack topology tensor lengths must match n_rots");
  LAUNCH_BOX_128;
  KernelOps<D>::template forall<launch_t>(
      mgr, n_rots, [=] TMOL_DEVICE_FUNC(int r) {
        if (block_type_ind_for_rot[r] < 0) return;
        disp[0][r] = pose_ind_for_rot[r];
        disp[1][r] = r;
        disp[2][r] = r;
      });
}

// The Torch argument prefix differs between pose and sparse calls. Borrow
// the contiguous table payload and use the same shape checks as JAX and
// fused scoring. Only descriptors live on the stack, never tensor storage.
template <Device D, size_t Count, typename Bind>
auto term_views(const std::vector<Tensor>& args, size_t start, Bind bind) {
  TORCH_CHECK(args.size() >= start + Count, "missing score term tables");
  std::array<TensorRef, Count> refs;
  for (size_t i = 0; i < Count; ++i) refs[i] = to_ref(args[start + i]);
  kernels::Views<D> in{{refs.data(), Count}};
  auto conns = in.template v<Vec<int32_t, 2>, 3>(0, {-1, -1, -1});
  return std::tuple_cat(
      std::make_tuple(conns), bind(in.tail(1), conns.size(2)));
}

template <Device D, typename Real>
auto bb_views(const std::vector<Tensor>& a, size_t start) {
  return term_views<D, 12>(a, start, [](auto in, auto ports) {
    auto down = kernels::detail::atom_downstream(in, ports);
    return std::make_tuple(
        kernels::bind_backbone_tables<D, Real>(in.tail(1), down));
  });
}

template <class Term, Device D, typename Real>
auto exact_views(const std::vector<Tensor>& a, size_t start) {
  return term_views<D, Term::tables + 1>(a, start, [](auto in, auto ports) {
    return std::make_tuple(Term::template bind<D, Real>(in, ports));
  });
}

template <Device D, typename Real>
auto dunbrack_views(const std::vector<Tensor>& a) {
  return term_views<D, 32>(a, 11, [](auto in, auto ports) {
    auto down = kernels::detail::atom_downstream(in, ports);
    return kernels::bind_dunbrack_tables<D, Real, int64_t>(in.tail(1), down);
  });
}

// Keep one allocation alive for the shared pose and rotamer scratch layout.
template <Device D, typename Real>
struct DunbrackBuffer {
  using Work = kernels::DunbrackWorkspace<Real>;
  Tensor storage;
  Work work;

  DunbrackBuffer(int64_t rots, int64_t dihedrals, bool deriv)
      : storage(
            TPack<uint8_t, 1, D>::empty(
                {int64_t(Work(rots, dihedrals, deriv).storage.size_bytes())})
                .tensor),
        work(rots, dihedrals, deriv, storage.data_ptr()) {}
};

template <class Backbone, class Bonded, class Dunbrack, class Connection>
auto dispatch_exact(
    int64_t id,
    Backbone backbone_torsion,
    Bonded bonded,
    Dunbrack dunbrack,
    Connection connection) {
  switch (id) {
#define TMOL_TORSION(name, type, id, family, ...) \
  case id:                                        \
    return family();
    TMOL_TORSION_SCORES(TMOL_TORSION)
#undef TMOL_TORSION
#define TMOL_BONDED(name, type, id) \
  case id:                          \
    return bonded(kernels::type{});
    TMOL_BONDED_SCORES(TMOL_BONDED)
#undef TMOL_BONDED
#define TMOL_CONNECTION(name, type, id, pose) \
  case id:                                    \
    return connection(kernels::type{});
    TMOL_CONNECTION_SCORES(TMOL_CONNECTION)
#undef TMOL_CONNECTION
    default:
      TORCH_CHECK(false, "unknown exact score op_id");
  }
}

template <Device D>
auto bonded_dispatch(ContextManager& mgr, const std::vector<Tensor>& a) {
  // Select the topology in the same order as the DLPack adapter.
  TORCH_CHECK(a.size() >= 13, "missing bonded rotamer topology");
  const TensorRef fields[] = {
      to_ref(a[4]),
      to_ref(a[5]),
      to_ref(a[6]),
      to_ref(a[9]),
      to_ref(a[11]),
      to_ref(a[12]),
      to_ref(a[2])};
  return kernels::connected_rotamer_dispatch<D, TorchPack>(mgr, {{fields, 7}});
}
}  // namespace detail

template <bool Backward, Device D, typename Real, typename EnergyReal = Real>
auto exact_pose_typed(
    int64_t op_id,
    const Tensor& coords_in,
    const std::vector<Tensor>& args_in,
    bool output_block_pair,
    bool compute_derivs,
    const Tensor& dTdV_in = {}) {
  using I = int32_t;
  constexpr bool cuda_f32 = D == Device::CUDA && std::is_same_v<Real, float>;
  using GradReal = std::conditional_t<cuda_f32, double, Real>;

  Tensor coords = ensure_contig(coords_in);
  auto a = detail::exact_args(coords_in, args_in);
  auto rot_coords = tv<Vec<Real, 3>, 1, D>(coords);
  auto rot_coord_offset = tv<I, 1, D>(a[0]);
  auto first_rot_for_block = tv<I, 2, D>(a[2]);
  auto first_rot_block_type = tv<I, 2, D>(a[3]);
  int64_t const n_atoms = rot_coords.size(0), n_rots = rot_coord_offset.size(0);
  int64_t const n_poses = first_rot_for_block.size(0);
  int64_t const n_V = output_block_pair ? first_rot_for_block.size(1) : 1;
  bool const accum_derivs = Backward || (compute_derivs && !output_block_pair);
  ContextManager mgr;

  auto run = [&](int channels,
                 auto energy_type,
                 auto grad_type,
                 const auto& views,
                 auto kernel,
                 bool full = false) {
    using G = Vec<decltype(grad_type), 3>;
    auto apply = [&](auto energy, auto grad) {
      std::apply(
          [&](const auto&... params) {
            kernel(
                energy,
                grad,
                mgr,
                rot_coords,
                rot_coord_offset,
                first_rot_for_block,
                first_rot_block_type,
                params...);
          },
          views);
    };
    if constexpr (Backward) {
      Tensor weights = ensure_contig(dTdV_in);
      auto dV = TPack<G, 2, D>::zeros({channels, n_atoms});
      apply(tv<Real, 4, D>(weights), dV.view);
      return cast_to_real<Real>(dV.tensor);
    } else {
      auto V = TPack<decltype(energy_type), 4, D>::zeros(
          {channels, n_poses, n_V, n_V});
      auto dV = make_buf<G, 2, D>(
          {channels, full || accum_derivs ? n_atoms : 0},
          full ? compute_derivs : accum_derivs);
      apply(V.view, dV.view);
      return std::vector<Tensor>{
          cast_to_real<Real>(V.tensor), cast_to_real<Real>(dV.tensor)};
    }
  };

  auto backbone = [&]() {
    using namespace score::backbone_torsion::potentials;
    auto views = std::tuple_cat(
        detail::bb_views<D, Real>(a, 12),
        std::make_tuple(tv<I, 2, D>(a.at(24))));
    return run(
        2,
        EnergyReal{},
        GradReal{},
        views,
        [&](auto energy, auto grad, auto&... p) {
          backbone_torsion_pose<Backward, KernelOps>(
              p..., output_block_pair, compute_derivs, energy, grad);
        });
  };
  auto bonded = [&](auto spec) {
    using Term = decltype(spec);
    using Accum = std::conditional_t<Term::wide, GradReal, EnergyReal>;
    auto views = std::tuple_cat(
        detail::exact_views<Term, D, Real>(a, 11),
        std::make_tuple(tv<I, 2, D>(a.at(12 + Term::tables))));
    return run(
        Term::channels,
        Accum{},
        Accum{},
        views,
        [&](auto energy, auto grad, auto&... p) {
          score::common::bonded_pose<Backward, KernelOps>(
              p..., output_block_pair, compute_derivs, energy, grad);
        });
  };
  auto dunbrack = [&]() {
    using namespace score::dunbrack::potentials;
    detail::DunbrackBuffer<D, Real> scratch(
        n_rots, a.at(32).size(1), accum_derivs);
    auto views = std::tuple_cat(
        detail::dunbrack_views<D, Real>(a),
        std::make_tuple(tv<I, 2, D>(a.at(43))));
    return run(
        3,
        EnergyReal{},
        GradReal{},
        views,
        [&](auto energy, auto grad, auto&... p) {
          dunbrack_pose<Backward, KernelOps, D, Real, I>(
              p...,
              output_block_pair,
              compute_derivs,
              energy,
              grad,
              scratch.work);
        });
  };
  auto connection = [&](auto spec) {
    using Term = decltype(spec);
    auto views = detail::exact_views<Term, D, Real>(a, 11);
    TView<I, 2, D> movable{};
    if constexpr (Term::movable) movable = tv<I, 2, D>(a.at(12 + Term::tables));
    return run(
        1,
        Real{},
        Real{},
        views,
        [&](auto e,
            auto g,
            auto& ctx,
            auto xyz,
            auto off,
            auto blocks,
            auto types,
            auto conns,
            const auto& tables) {
          kernels::WholePoseViews<D, Real> p{
              n_poses,
              n_poses ? n_atoms / n_poses : 0,
              blocks.size(1),
              conns.size(2),
              xyz,
              off,
              blocks,
              types,
              movable,
              conns};
          std::apply(
              [&](auto... t) {
                Term::template pose<Backward, KernelOps>(
                    p, ctx, output_block_pair, compute_derivs, e, g, t...);
              },
              tables);
        },
        true);
  };
  return detail::dispatch_exact(op_id, backbone, bonded, dunbrack, connection);
}

template <bool Backward, Device D, typename Real>
auto exact_rotamer_typed(
    int64_t op_id,
    const Tensor& coords_in,
    const std::vector<Tensor>& args_in,
    bool output_block_pair,
    bool compute_derivs,
    bool topology_only,
    const std::vector<Tensor>& aux = {},
    const Tensor& weights = {}) {
  using I = int32_t;
  using R3 = Vec<Real, 3>;
  constexpr bool cuda_f32 = (D == Device::CUDA && std::is_same_v<Real, float>);
  using GradReal = std::conditional_t<cuda_f32, double, Real>;

  Tensor coords_c = ensure_contig(coords_in);
  auto a = detail::exact_args(coords_in, args_in);
  auto rot_coords = tv<R3, 1, D>(coords_c);
  auto rot_coord_offset = tv<I, 1, D>(a[0]);
  auto first_rot_for_block = tv<I, 2, D>(a[2]);
  auto first_rot_block_type = tv<I, 2, D>(a[3]);
  auto block_ind_for_rot = tv<I, 1, D>(a[4]);
  auto pose_ind_for_rot = tv<I, 1, D>(a[5]);
  auto block_type_ind_for_rot = tv<I, 1, D>(a[6]);
  auto n_rots_for_block = tv<I, 2, D>(a[9]);
  int64_t const n_atoms = rot_coords.size(0), n_rots = rot_coord_offset.size(0);
  int64_t const n_poses = first_rot_for_block.size(0);
  TORCH_CHECK(
      a[1].dim() == 1
          && ((topology_only && n_atoms == 0) || a[1].size(0) == n_atoms),
      "pose_ind_for_atom must match rot_coords atom count");
  TORCH_CHECK(
      block_ind_for_rot.size(0) == n_rots && pose_ind_for_rot.size(0) == n_rots
          && block_type_ind_for_rot.size(0) == n_rots,
      "rotamer metadata arrays must match rot_coord_offset length");
  ContextManager mgr;

  // The backward pass reuses the dispatch saved by the forward pass.
  TPack<Real, 2, D> dTdV;
  if constexpr (Backward) dTdV = ensure_contig(weights);
  bool const acc = Backward || (compute_derivs && !output_block_pair);
  auto energies =
      [&](int channels, int64_t entries, bool indices_only = false) {
        if constexpr (Backward) return TPack<Real, 2, D>{};
        int64_t n = indices_only ? 0 : (output_block_pair ? entries : n_poses);
        return make_buf<Real, 2, D>({channels, n}, !indices_only);
      };
  auto result = [&](auto& V, auto& dV, auto&... indices) {
    if constexpr (Backward)
      return cast_to_real<Real>(dV.tensor);
    else
      return std::vector<Tensor>{
          V.tensor, cast_to_real<Real>(dV.tensor), indices.tensor...};
  };

  auto backbone = [&]() {
    using namespace score::backbone_torsion::potentials;
    auto views = detail::bb_views<D, Real>(a, 13);
    auto lockstep = tv<I, 2, D>(a[11]);
    TPack<I, 2, D> disp;
    if constexpr (Backward)
      disp = ensure_contig(aux.at(0));
    else
      std::tie(std::ignore, disp) =
          kernels::backbone_rotamer_dispatch<D, TorchPack>(
              mgr,
              n_rots_for_block,
              tv<I, 2, D>(a[12]),
              std::get<0>(views),
              std::get<1>(views).upper,
              first_rot_for_block,
              lockstep);
    auto V = energies(2, disp.view.size(1), topology_only);
    auto dV = make_buf<Vec<GradReal, 3>, 2, D>(
        {2, acc && !topology_only ? n_atoms : 0}, acc);
    if (!topology_only) {
      std::apply(
          [&](auto&&... p) {
            backbone_rotamer_score_native<Backward, KernelOps, D, Real, I>(
                mgr,
                rot_coords,
                rot_coord_offset,
                first_rot_for_block,
                first_rot_block_type,
                block_ind_for_rot,
                block_type_ind_for_rot,
                p...,
                disp.view,
                V.view,
                dV.view,
                dTdV.view,
                output_block_pair,
                acc,
                lockstep);
          },
          views);
    }
    return result(V, dV, disp);
  };
  // Bound plans append the same index and identity tables that backward
  // already saves. Live calls enumerate them from the current topology.
  auto prepared = [&](size_t base, auto& disp, auto& ids) {
    if constexpr (Backward) {
      disp = ensure_contig(aux.at(0));
      ids = ensure_contig(aux.at(1));
    } else {
      if (a.size() == base) return false;
      TORCH_CHECK(a.size() == base + 2, "expected indices and identities");
      disp = a[base];
      ids = a[base + 1];
      TORCH_CHECK(
          disp.view.size(0) == 3
              && disp.view.size(1) == ids.view.size(ids.view.dim() - 1),
          "rotamer indices and identities must have matching lengths");
    }
    return true;
  };
  auto bonded = [&](auto spec) {
    using Term = decltype(spec);
    TPack<I, 1, D> rotconn;
    TPack<I, 2, D> disp;
    if (!prepared(13 + Term::tables, disp, rotconn))
      std::tie(rotconn, disp) = detail::bonded_dispatch<D>(mgr, a);
    int total = score::common::checked_dispatch_size(
        disp.view.size(1), "bonded rotamer output dispatch");
    constexpr int ch = Term::channels;
    auto V = energies(ch, total, topology_only);
    auto dV =
        make_buf<R3, 2, D>({ch, acc && !topology_only ? n_atoms : 0}, acc);
    if (!topology_only) {
      auto [connections, tables] = detail::exact_views<Term, D, Real>(a, 12);
      score::common::bonded_rotamer<Backward, KernelOps>(
          mgr,
          rot_coords,
          rot_coord_offset,
          block_ind_for_rot,
          pose_ind_for_rot,
          block_type_ind_for_rot,
          connections,
          tables,
          rotconn.view,
          disp.view,
          Backward ? dTdV.view : V.view,
          dV.view,
          output_block_pair,
          acc);
    }
    return result(V, dV, disp, rotconn);
  };
  auto dunbrack = [&]() {
    score::common::checked_dispatch_size(n_rots, "dunbrack_pose");
    auto V = energies(3, n_rots, topology_only);
    TPack<I, 2, D> disp;
    if constexpr (!Backward) {
      int64_t const disp_n = output_block_pair ? n_rots : n_poses;
      disp = TPack<I, 2, D>::zeros({3, disp_n});
    }
    auto dV = make_buf<Vec<GradReal, 3>, 2, D>(
        {3, acc && !topology_only ? n_atoms : 0}, acc);
    if (!topology_only) {
      detail::DunbrackBuffer<D, Real> scratch(n_rots, a.at(32).size(1), acc);
      std::apply(
          [&](auto&&... p) {
            score::dunbrack::potentials::
                dunbrack_pose<Backward, KernelOps, D, Real, I, int64_t, 2>(
                    mgr,
                    rot_coords,
                    rot_coord_offset,
                    first_rot_for_block,
                    first_rot_block_type,
                    p...,
                    {},
                    output_block_pair,
                    compute_derivs,
                    Backward ? dTdV.view : V.view,
                    dV.view,
                    scratch.work,
                    pose_ind_for_rot,
                    block_ind_for_rot,
                    block_type_ind_for_rot,
                    disp.view);
          },
          detail::dunbrack_views<D, Real>(a));
    } else if constexpr (!Backward) {
      if (output_block_pair) {
        detail::fill_dunbrack_topology<D>(
            mgr, pose_ind_for_rot, block_type_ind_for_rot, disp.view);
      }
    }
    return result(V, dV, disp);
  };
  auto connection = [&](auto spec) {
    using Term = decltype(spec);
    auto [conns, tables] = detail::exact_views<Term, D, Real>(a, 11);
    kernels::ConnPrefix<D, Real> c{
        rot_coords,
        rot_coord_offset,
        block_ind_for_rot,
        pose_ind_for_rot,
        block_type_ind_for_rot,
        first_rot_for_block,
        first_rot_block_type,
        n_rots_for_block,
        conns};
    TPack<I, 2, D> disp, meta;
    if (!prepared(12 + Term::tables, disp, meta)) {
      auto counts = TPack<int64_t, 1, D>::zeros({n_rots});
      Term::template topology<false, KernelOps>(mgr, c, tables, counts.view);
      int const max_e = n_rots ? score::common::checked_dispatch_size(
                                     KernelOps<D>::reduce(
                                         mgr,
                                         counts.view.data(),
                                         int(n_rots),
                                         portable::maximum_t<int64_t>()),
                                     "connection per-rot")
                               : 0;
      int const cand = score::common::checked_dispatch_product(
          n_rots, max_e, "connection candidates");
      auto offsets = TPack<int64_t, 1, D>::zeros({n_rots});
      // A zero maximum proves every count is zero. No offsets are read.
      int const total = max_e ? kernels::scan_counts(
                                    mgr,
                                    counts.view,
                                    offsets.view,
                                    int(n_rots),
                                    "connection output")
                              : 0;
      disp = TPack<I, 2, D>::zeros({3, total});
      meta = TPack<I, 2, D>::zeros({Term::identities, total});
      Term::template topology<true, KernelOps>(
          mgr,
          c,
          tables,
          counts.view,
          offsets.view,
          disp.view,
          meta.view,
          max_e,
          cand);
    }
    TORCH_CHECK(
        meta.view.size(0) == Term::identities, "invalid connection identities");
    int const total = score::common::checked_dispatch_size(
        disp.view.size(1), "connection rotamer output dispatch");
    auto V = energies(1, total, topology_only);
    auto dV = make_buf<R3, 2, D>(
        {1, topology_only ? 0 : n_atoms},
        Term::always_gradient || compute_derivs);
    if (!topology_only)
      Term::template rotamer<Backward, KernelOps>(
          mgr,
          c,
          tables,
          disp.view,
          meta.view,
          compute_derivs,
          output_block_pair,
          V.view,
          dV.view,
          dTdV.view);
    return result(V, dV, disp, meta);
  };
  return detail::dispatch_exact(op_id, backbone, bonded, dunbrack, connection);
}

template <Device D, typename Real>
std::vector<Tensor> na_torsion_score_typed(
    const Tensor& coords_in,
    const std::vector<Tensor>& args_in,
    double pucker_temperature,
    double bin_blend_sdev,
    bool compute_derivs,
    const Tensor& entry_weights_in) {
  using namespace score::na_torsion::potentials;
  Tensor coords = ensure_contig(coords_in);
  auto a = contig_vec(args_in);
  std::array<TensorRef, 23> refs;
  auto in = stage_refs(a, refs, coords);
  TORCH_CHECK(in.size() == refs.size(), "NA kernel expects 23 operands");
  kernels::require_shape(in[0], kernels::ElemSpec<Real>::dtype, {-1, 3});
  auto poses = a[0].size(0);
  auto blocks = kernels::na_pose_blocks<int64_t>(in, poses);
  auto opts = coords.options();
  auto output = tmol::native::zeros({2, poses}, opts);
  bool const weighted =
      entry_weights_in.defined() && entry_weights_in.numel() > 0;
  TORCH_CHECK(!weighted || compute_derivs, "NA cotangents require derivatives");
  if (weighted) {
    TORCH_CHECK(
        entry_weights_in.dim() == 2 && entry_weights_in.size(0) == 2
            && entry_weights_in.size(1) == a[0].numel(),
        "NA cotangents must have shape [2, n_entries]");
  }
  auto derivatives =
      weighted
          ? tmol::native::zeros({coords.size(0), 3}, opts)
          : (compute_derivs ? tmol::native::zeros({2, coords.size(0), 3}, opts)
                            : tmol::native::empty({0}, opts));
  auto ctx = kernels::bind_na_context<Real, int64_t>(
      in,
      pucker_temperature,
      bin_blend_sdev,
      poses,
      blocks,
      coords.size(0),
      output.data_ptr<Real>(),
      compute_derivs ? derivatives.data_ptr<Real>() : nullptr);
  if (weighted) {
    TORCH_CHECK(
        entry_weights_in.device() == coords.device(),
        "NA cotangents must match coordinate device");
    ctx.entry_weights = entry_weights_in.const_data_ptr<Real>();
    ctx.weight_stride_score = entry_weights_in.stride(0);
    ctx.weight_stride_entry = entry_weights_in.stride(1);
  }
  ContextManager mgr;
  if (weighted)
    launch_na_torsion_native<true, true, KernelOps, D>(mgr, ctx);
  else if (compute_derivs)
    launch_na_torsion_native<true, false, KernelOps, D>(mgr, ctx);
  else
    launch_na_torsion_native<false, false, KernelOps, D>(mgr, ctx);
  return {output, derivatives};
}

template <Device D, typename Real>
Tensor na_torsion_backward_typed(
    const Tensor& derivs_in, const Tensor& grad_out) {
  Tensor derivs = ensure_contig(derivs_in);
  TORCH_CHECK(
      derivs.dim() == 3 && derivs.size(0) == 2 && grad_out.dim() == 2
      && grad_out.size(0) == 2);
  int n_poses = int(grad_out.size(1)), n_atoms = int(derivs.size(1));
  TORCH_CHECK(n_poses > 0, "na_torsion_backward requires n_poses > 0");
  TORCH_CHECK(n_atoms % n_poses == 0, "atoms must divide evenly among poses");
  auto grad_coords = tmol::native::empty({n_atoms, 3}, derivs.options());
  ContextManager mgr;
  score::na_torsion::potentials::
      launch_na_torsion_backward_native<KernelOps, D, Real>(
          mgr,
          derivs.const_data_ptr<Real>(),
          grad_out.const_data_ptr<Real>(),
          grad_out.stride(0),
          grad_out.stride(1),
          n_poses,
          n_atoms,
          grad_coords.data_ptr<Real>());
  return grad_coords;
}

template <Device D>
std::vector<Tensor> na_rotamer_topology_dev(
    const std::vector<Tensor>& args_in) {
  auto a = contig_vec(args_in);
  auto count = a[0].size(0), nt = a[9].size(1), nr = a[10].size(1);
  auto indices = a[0].options();
  auto mask = indices.dtype(tmol::native::ScalarType::Bool);
  std::vector<Tensor> out{
      tmol::native::empty({count}, indices),
      tmol::native::empty({count}, indices),
      tmol::native::empty({count}, mask),
      tmol::native::empty({count, nt, 4}, indices),
      tmol::native::empty({count, nt, 4}, mask),
      tmol::native::empty({count, nt}, mask),
      tmol::native::empty({count, nr}, indices),
      tmol::native::empty({count, nr}, mask)};
  std::array<TensorRef, 12> inputs;
  std::array<TensorRef, 8> outputs;
  kernels::NaRotamerTopologyStage::run<KernelOps, D, int64_t>(
      {stage_refs(a, inputs), stage_refs(out, outputs)});
  // Torch pose and rotamer topology both put the previous residue last.
  std::rotate(out.begin() + 1, out.begin() + 2, out.end());
  return out;
}

template <Device D, typename Real>
std::vector<Tensor> torsion_angle_typed(const Tensor& coords_in) {
  Tensor coords = ensure_contig(coords_in);
  TORCH_CHECK(
      coords.dim() == 3 && coords.size(1) == 4 && coords.size(2) == 3,
      "torsion coordinates must have shape (N, 4, 3)");
  int64_t const n = coords.size(0);
  bool const compute_derivs = coords_in.requires_grad();
  auto ang = TPack<Real, 2, D>::empty({2, n});
  auto dang = TPack<Vec<Real, 3>, 3, D>::empty({2, compute_derivs ? n : 0, 4});
  ContextManager mgr;
  score::constraint::potentials::
      launch_torsion_angle_native<KernelOps, D, Real>(
          mgr,
          tv<Vec<Real, 3>, 2, D>(coords),
          ang.view,
          dang.view,
          compute_derivs);
  return {ang.tensor, dang.tensor};
}

template <Device D, typename Int>
std::vector<Tensor> expand_constraint_typed(
    const std::vector<Tensor>& args_in, bool expanded) {
  using namespace score::constraint::potentials;
  auto a = contig_vec(args_in);
  std::array<TensorRef, 7> refs;
  for (size_t i = 0; i < a.size(); ++i) {
    TORCH_CHECK(
        a[i].device() == a[0].device()
            && a[i].scalar_type() == a[0].scalar_type(),
        "constraint indices must share a device and dtype");
    refs[i] = to_ref(a[i]);
  }
  auto ctx =
      kernels::bind_constraint_topology<Int, D>({{refs.data(), a.size()}});
  ContextManager mgr;
  if (expanded) {
    auto [owners, srcs, atoms, inds] =
        kernels::constraint_rotamer_dispatch<TorchPack, int64_t>(mgr, ctx);
    return {atoms.tensor, srcs.tensor, inds.tensor};
  }
  int const n = score::common::checked_dispatch_size(
      ctx.atoms.size(0), "constraint rows");
  auto atoms = TPack<Vec<Int, 4>, 1, D>::empty({n});
  auto srcs = TPack<Int, 1, D>::empty({n});
  auto inds = TPack<Vec<Int, 3>, 1, D>::empty({n});
  constraint_candidate_fill_native<KernelOps, D, Int, Int>(
      mgr, ctx, false, {}, {}, srcs.view, atoms.view, inds.view);
  return {atoms.tensor, srcs.tensor, inds.tensor};
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::pose_fwd(
    int64_t op,
    const Tensor& coords,
    const std::vector<Tensor>& args,
    bool bp,
    bool derivs) {
  return dispatch_float_ret<D>(coords, [&](auto r) {
    return score::common::with_pose_energy_accumulation<D, decltype(r)>(
        bp, [&](auto energy_type) {
          return exact_pose_typed<false, D, decltype(r), decltype(energy_type)>(
              op, coords, args, bp, derivs);
        });
  });
}

template <Device D>
Tensor ExactDispatch<D>::pose_bwd(
    int64_t op,
    const Tensor& coords,
    const std::vector<Tensor>& args,
    const Tensor& dTdV) {
  return dispatch_float_ret<D>(coords, [&](auto r) {
    return exact_pose_typed<true, D, decltype(r)>(
        op, coords, args, true, true, dTdV);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::rot_fwd(
    int64_t op,
    const Tensor& coords,
    const std::vector<Tensor>& args,
    bool bp,
    bool derivs,
    bool topo) {
  return dispatch_float_ret<D>(coords, [&](auto r) {
    return exact_rotamer_typed<false, D, decltype(r)>(
        op, coords, args, bp, derivs, topo);
  });
}

template <Device D>
Tensor ExactDispatch<D>::rot_bwd(
    int64_t op,
    const Tensor& coords,
    const std::vector<Tensor>& args,
    const std::vector<Tensor>& aux,
    const Tensor& dTdV) {
  return dispatch_float_ret<D>(coords, [&](auto r) {
    return exact_rotamer_typed<true, D, decltype(r)>(
        op, coords, args, true, true, false, aux, dTdV);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::na_score(
    const Tensor& coords,
    const std::vector<Tensor>& args,
    double pt,
    double bbs,
    bool derivs,
    const Tensor& ew) {
  return dispatch_float_ret<D>(coords, [&](auto r) {
    return na_torsion_score_typed<D, decltype(r)>(
        coords, args, pt, bbs, derivs, ew);
  });
}

template <Device D>
Tensor ExactDispatch<D>::na_bwd(const Tensor& derivs, const Tensor& grad_out) {
  return dispatch_float_ret<D>(derivs, [&](auto r) {
    return na_torsion_backward_typed<D, decltype(r)>(derivs, grad_out);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::na_topo(const std::vector<Tensor>& args) {
  return with_device_ret<D>(
      args[0], [&] { return na_rotamer_topology_dev<D>(args); });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::torsion_angle(const Tensor& coords) {
  return dispatch_float_ret<D>(coords, [&](auto r) {
    return torsion_angle_typed<D, decltype(r)>(coords);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::expand_constraint(
    const std::vector<Tensor>& args, bool expanded) {
  return with_device_ret<D>(args[0], [&] {
    auto st = args[0].scalar_type();
    if (st == tmol::native::ScalarType::Int)
      return expand_constraint_typed<D, int32_t>(args, expanded);
    if (st == tmol::native::ScalarType::Long)
      return expand_constraint_typed<D, int64_t>(args, expanded);
    TORCH_CHECK(false, "expand_constraint requires int32 or int64 indices");
    return std::vector<Tensor>{};
  });
}

}  // namespace tmol::torch_bridge
