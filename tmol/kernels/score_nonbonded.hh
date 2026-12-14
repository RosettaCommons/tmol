// Framework-free TensorRef runners for all nonbonded terms (LJLK, Elec, HBond,
// LKBall).
#pragma once

#include <tmol/kernels/plan_nonbonded.hh>
#include <tmol/kernels/registry.hh>
#include <tmol/score/ljlk/potentials/ljlk_pose_kernels.hh>

namespace tmol::kernels {

template <>
struct IsDualPoly<score::hbond::potentials::HBondPolynomials<double>>
    : std::true_type {};

// ---------------------------------------------------------------------------
// LJLK + Elec (fused & independent, whole-pose & sparse rotamer)
// ---------------------------------------------------------------------------
template <typename Real, int AccumChannels>
struct NonbondedWorkspace {
  PackedWorkspace storage;
  Real* spheres;
  int32_t* neighbors;
  double *accumulation, *gradient_accumulation;
  size_t neighbor_capacity;
  NonbondedWorkspace(
      size_t poses,
      size_t blocks,
      void* data = nullptr,
      size_t gradient_values = 0)
      : storage(data) {
    neighbor_capacity = blocks <= 1 ? 0 : pose_neighbor_capacity(poses, blocks);
    spheres = storage.take<Real>(blocks <= 1 ? 0 : poses * blocks * 4);
    neighbors = storage.take<int32_t>(neighbor_capacity);
    accumulation = storage.take<double>(AccumChannels * poses);
    gradient_accumulation = storage.take<double>(gradient_values);
  }
};

inline size_t nonbonded_gradient_values(
    bool precise, int64_t poses, int64_t atoms, int channels, bool derivative) {
  if (!precise || !derivative) return 0;
  auto rows = score::common::checked_dispatch_product(
      poses, atoms, "nonbonded gradient atoms");
  return score::common::checked_dispatch_product(
      rows, channels * 3, "nonbonded gradient values");
}

inline size_t rotamer_elec_gradient_bytes(size_t atoms) {
  PackedWorkspace storage;
  storage.take<double>(score::common::checked_dispatch_product(
      atoms, 3, "sparse electrostatic gradient values"));
  return storage.size_bytes();
}

template <Device D, typename Real>
struct NonbondedPrefix {
  using I = int32_t;
  int64_t poses, atoms, blocks, rots, ports, types;
  TView<Vec<Real, 3>, 1, D> xyz;
  TView<I, 1, D> coord_offset, block_ind, pose_ind, type_ind, type_n_atoms;
  TView<I, 2, D> rot_offset, first_type;
  TView<I, 4, D> near_blocks;
  TView<int8_t, 5, D> bondsep;
};

template <Device D, typename Real>
NonbondedPrefix<D, Real> bind_nonbonded_pose(
    const KernelCtx& k, size_t base_operands, int channels) {
  using I = int32_t;
  bool has_nb = k.a.size() == base_operands + 1;
  check(
      has_nb || k.a.size() == base_operands,
      "invalid native nonbonded operand count");
  Views<D> in{k.a};
  auto coords = in.template v<Vec<Real, 3>, 2>(0, {-1, -1});
  auto poses = coords.size(0), atoms = coords.size(1);
  auto first_type = in.template v<I, 2>(5, {poses, -1});
  auto blocks = first_type.size(1);
  auto rots = score::common::checked_dispatch_product(
      poses, blocks, "nonbonded blocks");
  auto natoms =
      score::common::checked_dispatch_product(poses, atoms, "nonbonded atoms");
  auto coord_off = in.template v<I, 1>(1, {rots});
  auto rot_off = in.template v<I, 2>(2, {poses, blocks});
  auto block_ind = in.template v<I, 1>(3, {rots});
  auto pose_ind = in.template v<I, 1>(4, {rots});
  auto near = in.template v<I, 4>(6, {poses, blocks, -1, 2});
  auto slots = near.size(2);
  auto bondsep = in.template v<int8_t, 5>(7, {poses, blocks, slots, -1, -1});
  auto ports = bondsep.size(3);
  check(
      slots > 0 && ports <= 12 && bondsep.size(4) == ports,
      "invalid native nonbonded connection layout");
  auto type_n = in.template v<I, 1>(8, {-1});
  auto dtype = ElemSpec<Real>::dtype;
  if (channels == 1) {
    require_shape(k.energy, dtype, {poses});
    if (k.gradient) require_shape(*k.gradient, dtype, {poses, atoms, 3});
  } else {
    require_shape(k.energy, dtype, {channels, poses});
    if (k.gradient)
      require_shape(*k.gradient, dtype, {channels, poses, atoms, 3});
  }
  if (has_nb) validate_pose_neighbors(k.a[k.a.size() - 1], poses, blocks);
  return {
      poses,
      atoms,
      blocks,
      rots,
      ports,
      type_n.size(0),
      contiguous_view<Vec<Real, 3>, 1, D>(k.a[0].data, {natoms}),
      coord_off,
      block_ind,
      pose_ind,
      contiguous_view<I, 1, D>(k.a[5].data, {rots}),
      type_n,
      rot_off,
      first_type,
      near,
      bondsep};
}

template <Device D, typename Real>
NonbondedPrefix<D, Real> bind_rotamer_nonbonded(
    const StageCtx& s,
    size_t entries_idx,
    int channels,
    bool precise,
    double reach,
    TView<int32_t, 2, D>& entries_out,
    TView<Real, 2, D>& dtdv_out) {
  using I = int32_t;
  check(
      (s.op == 0 || s.op == 1) && s.a.size() == entries_idx + 1 + size_t(s.op)
          && s.out.size() == 1 + size_t(precise) && std::isfinite(reach)
          && reach > 0,
      "invalid sparse nonbonded operands");
  Views<D> in{s.a};
  auto xyz = in.template v<Vec<Real, 3>, 1>(0, {-1});
  auto coord_off = in.template v<I, 1>(1, {-1});
  auto atoms = xyz.size(0), rots = coord_off.size(0);
  auto block_ind = in.template v<I, 1>(2, {rots});
  auto pose_ind = in.template v<I, 1>(3, {rots});
  auto type_ind = in.template v<I, 1>(4, {rots});
  auto first_type = in.template v<I, 2>(5, {-1, -1});
  auto poses = first_type.size(0), blocks = first_type.size(1);
  auto rot_off = in.template v<I, 2>(6, {poses, blocks});
  auto near = in.template v<I, 4>(7, {poses, blocks, -1, 2});
  auto slots = near.size(2);
  auto bondsep = in.template v<int8_t, 5>(8, {poses, blocks, slots, -1, -1});
  auto ports = bondsep.size(3);
  check(
      slots > 0 && ports <= 12 && bondsep.size(4) == ports,
      "invalid sparse connection layout");
  auto type_n = in.template v<I, 1>(9, {-1});
  entries_out = in.template v<I, 2>(entries_idx, {3, -1});
  auto n = entries_out.size(1);
  auto dtype = ElemSpec<Real>::dtype;
  if (s.op) {
    dtdv_out = in.template v<Real, 2>(entries_idx + 1, {channels, n});
    require_shape(s.out[0], dtype, {atoms, 3});
  } else {
    require_shape(s.out[0], dtype, {channels, n});
  }
  if (precise)
    require_workspace(
        s.out[1],
        s.op && std::is_same_v<Real, float> ? rotamer_elec_gradient_bytes(atoms)
                                            : 0);
  return {
      poses,
      atoms,
      blocks,
      rots,
      ports,
      type_n.size(0),
      xyz,
      coord_off,
      block_ind,
      pose_ind,
      type_ind,
      type_n,
      rot_off,
      first_type,
      near,
      bondsep};
}

template <Device D, typename Real>
auto bind_fused_tables(
    Views<D> in, const NonbondedPrefix<D, Real>& p, size_t t0) {
  using I = int32_t;
  using LJType = score::ljlk::potentials::LJLKTypeParams<Real>;
  using LJGlobal = score::ljlk::potentials::LJGlobalParams<Real>;
  using ElecGlobal = score::elec::potentials::ElecGlobalParams<Real>;
  auto atom_types = in.template v<I, 2>(t0, {p.types, -1});
  auto w = atom_types.size(1);
  return std::make_tuple(
      atom_types,
      in.template v<I, 1>(t0 + 1, {p.types}),
      in.template v<I, 2>(t0 + 2, {p.types, p.ports}),
      in.template v<I, 3>(t0 + 3, {p.types, w, w}),
      in.template v<I, 1>(t0 + 4, {p.types}),
      in.template v<LJType, 1>(t0 + 5, {-1}),
      in.template v<LJGlobal, 1>(t0 + 6, {1}),
      in.template v<Real, 2>(t0 + 7, {p.types, w}),
      in.template v<I, 3>(t0 + 8, {p.types, w, w}),
      in.template v<I, 3>(t0 + 9, {p.types, w, w}),
      in.template v<ElecGlobal, 1>(t0 + 10, {1}));
}

template <
    bool Sparse,
    bool Weighted,
    bool Derivative,
    template <Device> class Ops,
    Device D,
    typename Real,
    typename GradReal,
    typename Tables>
void launch_fused_nonbonded(
    ContextManager& ctx,
    const NonbondedPrefix<D, Real>& p,
    const Tables& tables,
    TView<int32_t, 1, D> neighbors,
    TView<int32_t, 2, D> dispatch_indices,
    TView<Real, 1, D> weights,
    TView<Real, 1, D> entry_weights,
    TView<Real, 4, D> energy,
    TView<Vec<GradReal, 3>, 2, D> grad,
    double* accum,
    bool allow_split_pairs = false) {
  using I = int32_t;
  std::apply(
      [&](auto... t) {
        score::ljlk::potentials::ljlk_elec_native_forward<
            Derivative,
            Weighted,
            Sparse,
            Ops,
            D,
            Real,
            I,
            GradReal>(
            ctx,
            p.xyz,
            p.coord_offset,
            p.rot_offset,
            p.block_ind,
            p.type_ind,
            p.rot_offset,
            p.near_blocks,
            p.bondsep,
            p.type_n_atoms,
            t...,
            neighbors,
            dispatch_indices,
            weights,
            entry_weights,
            I(p.rots),
            energy,
            grad,
            accum,
            allow_split_pairs);
      },
      tables);
}

template <bool Weighted = false, bool PreciseGradient = false>
struct NonbondedKernel : KernelBase {
  static constexpr bool has_workspace = true;
  static constexpr int channels = Weighted ? 1 : 4;
  static constexpr size_t base_operands = Weighted ? 21 : 20;
  static constexpr uint8_t zero_mask(Device, DType real) {
    return (PreciseGradient && real == DType::F32) ? 0 : 2;
  }

  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k, double reach) {
    check(
        std::isfinite(reach) && reach > 0,
        "nonbonded neighbor reach must be finite and positive");
    constexpr bool precise = PreciseGradient && std::is_same_v<Real, float>;
    using GradReal = std::conditional_t<precise, double, Real>;
    auto p = bind_nonbonded_pose<D, Real>(k, base_operands, channels);
    Views<D> in{k.a};
    auto tables = bind_fused_tables<D, Real>(in, p, 9);
    auto weights = Weighted ? in.template v<Real, 1>(20, {4})
                            : contiguous_view<Real, 1, D>(nullptr, {0});
    bool has_nb = k.a.size() > base_operands;
    bool deriv = k.gradient != nullptr;
    size_t grad_vals =
        nonbonded_gradient_values(precise, p.poses, p.atoms, channels, deriv);
    NonbondedWorkspace<Real, channels> sizing(
        p.poses, has_nb ? 0 : p.blocks, nullptr, grad_vals);
    k.prepare(sizing.storage.size_bytes());

    NonbondedWorkspace<Real, channels> work(
        p.poses, has_nb ? 0 : p.blocks, k.workspace->data, grad_vals);
    ContextManager ctx;
    zero_values<Ops, D>(
        ctx,
        work.accumulation,
        size_t(channels) * p.poses + (precise && deriv ? grad_vals : 0));
    auto neighbors = resolve_pose_neighbors<Ops, D, Real>(
        ctx,
        has_nb ? &k.a[k.a.size() - 1] : nullptr,
        p.xyz,
        p.coord_offset,
        p.block_ind,
        p.pose_ind,
        p.type_ind,
        p.type_n_atoms,
        p.first_type,
        work.spheres,
        work.neighbors,
        work.neighbor_capacity,
        Real(reach),
        true);
    auto energy_view =
        contiguous_view<Real, 4, D>(k.energy.data, {channels, p.poses, 1, 1});
    auto* grad_ptr = precise && deriv
                         ? static_cast<void*>(work.gradient_accumulation)
                         : (deriv ? k.gradient->data : nullptr);
    auto grad_view = contiguous_view<Vec<GradReal, 3>, 2, D>(
        grad_ptr, {channels, deriv ? p.poses * p.atoms : 0});
    auto empty_idx = contiguous_view<int32_t, 2, D>(nullptr, {0, 0});
    auto empty_ew = contiguous_view<Real, 1, D>(nullptr, {0});
    if (deriv)
      launch_fused_nonbonded<false, Weighted, true, Ops, D, Real, GradReal>(
          ctx,
          p,
          tables,
          neighbors,
          empty_idx,
          weights,
          empty_ew,
          energy_view,
          grad_view,
          work.accumulation,
          !has_nb);
    else
      launch_fused_nonbonded<false, Weighted, false, Ops, D, Real, GradReal>(
          ctx,
          p,
          tables,
          neighbors,
          empty_idx,
          weights,
          empty_ew,
          energy_view,
          grad_view,
          work.accumulation,
          !has_nb);
    if constexpr (precise)
      if (deriv)
        downcast_buffer<Ops, D, Real>(
            ctx,
            work.gradient_accumulation,
            static_cast<Real*>(k.gradient->data),
            grad_vals);
  }
};

template <bool Electrostatic, typename Ctx, Device D, typename Real>
void bind_independent_ctx(
    Ctx& c, const NonbondedPrefix<D, Real>& p, Views<D> in, size_t t0) {
  c.rot_coords = p.xyz;
  c.rot_coord_offset = p.coord_offset;
  c.rot_offset_for_block = p.rot_offset;
  c.block_ind_for_rot = p.block_ind;
  c.block_type_ind_for_rot = p.type_ind;
  c.pose_stack_near_blocks = p.near_blocks;
  c.pose_stack_inter_block_bondsep = p.bondsep;
  c.block_type_n_atoms = p.type_n_atoms;
  c.block_type_n_interblock_bonds = in(t0, {p.types});
  c.block_type_atoms_forming_chemical_bonds = in(t0 + 1, {p.types, p.ports});
  c.block_type_all_atoms_ligand_typed = in(t0 + 2, {p.types});
  c.max_n_blocks = p.blocks;
  if constexpr (Electrostatic) {
    c.block_type_partial_charge = in(t0 + 3, {p.types, -1});
    auto w = c.block_type_partial_charge.size(1);
    c.block_type_inter_repr_path_distance = in(t0 + 4, {p.types, w, w});
    c.block_type_intra_repr_path_distance = in(t0 + 5, {p.types, w, w});
    c.global_params = in(t0 + 6, {1});
  } else {
    c.pose_ind_for_rot = p.pose_ind;
    c.first_rot_block_type = p.first_type;
    c.block_type_atom_types = in(t0 + 3, {p.types, -1});
    auto w = c.block_type_atom_types.size(1);
    c.block_type_path_distance = in(t0 + 4, {p.types, w, w});
    c.type_params = in(t0 + 5, {-1});
    c.global_params = in(t0 + 6, {1});
  }
}

template <bool Electrostatic, bool PreciseGradient = false>
struct IndependentNonbondedKernel : KernelBase {
  static_assert(!Electrostatic || !PreciseGradient);
  static constexpr bool has_workspace = true;
  static constexpr int channels = Electrostatic ? 1 : 3;
  static constexpr int accum_channels = Electrostatic ? 0 : 3;
  static constexpr uint8_t zero_mask(Device, DType real) {
    return (PreciseGradient && real == DType::F32) ? 1 : 3;
  }

  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k, double reach) {
    using I = int32_t;
    check(
        std::isfinite(reach) && reach > 0,
        "neighbor reach must be finite and positive");
    constexpr bool precise = PreciseGradient && std::is_same_v<Real, float>;
    using GradReal = std::conditional_t<precise, double, Real>;
    auto p = bind_nonbonded_pose<D, Real>(k, 16, channels);
    using Ctx = std::conditional_t<
        Electrostatic,
        score::elec::potentials::ElecCtx<Real, I, D>,
        score::ljlk::potentials::LJLKCtx<Real, I, D, 4, GradReal>>;
    Ctx c{};
    bind_independent_ctx<Electrostatic>(c, p, Views<D>{k.a}, 9);
    bool has_nb = k.a.size() > 16;
    bool deriv = k.gradient != nullptr;
    size_t grad_vals =
        nonbonded_gradient_values(precise, p.poses, p.atoms, channels, deriv);
    NonbondedWorkspace<Real, accum_channels> sizing(
        p.poses, has_nb ? 0 : p.blocks, nullptr, grad_vals);
    k.prepare(sizing.storage.size_bytes());

    NonbondedWorkspace<Real, accum_channels> work(
        p.poses, has_nb ? 0 : p.blocks, k.workspace->data, grad_vals);
    ContextManager ctx;
    if constexpr (!Electrostatic && D == Device::CPU)
      zero_values<Ops, D>(ctx, work.accumulation, size_t(3) * p.poses);
    if constexpr (precise)
      if (deriv)
        zero_values<Ops, D>(ctx, work.gradient_accumulation, grad_vals);
    auto neighbors = resolve_pose_neighbors<Ops, D, Real>(
        ctx,
        has_nb ? &k.a[16] : nullptr,
        p.xyz,
        p.coord_offset,
        p.block_ind,
        p.pose_ind,
        p.type_ind,
        p.type_n_atoms,
        p.first_type,
        work.spheres,
        work.neighbors,
        work.neighbor_capacity,
        Real(reach),
        true);
    c.output =
        contiguous_view<Real, 4, D>(k.energy.data, {channels, p.poses, 1, 1});
    auto* grad_ptr = precise && deriv
                         ? static_cast<void*>(work.gradient_accumulation)
                         : (deriv ? k.gradient->data : nullptr);
    c.dV_dcoords = contiguous_view<Vec<GradReal, 3>, 2, D>(
        grad_ptr, {channels, deriv ? p.poses * p.atoms : 0});
    c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
        p.blocks, true, "nonbonded pairs");
    if constexpr (Electrostatic) {
      score::elec::potentials::elec_pose_forward_native<Ops, D, Real, I>(
          ctx, c, neighbors, p.poses, deriv);
    } else {
      c.shared_compact_block_neighbors = neighbors;
      c.require_gradient = deriv;
      c.max_dis = Real(reach);
      score::ljlk::potentials::ljlk_pose_forward_native<Ops, D, Real, I>(
          ctx, c, neighbors, p.poses, work.accumulation);
    }
    if constexpr (precise)
      if (deriv)
        downcast_buffer<Ops, D, Real>(
            ctx,
            work.gradient_accumulation,
            static_cast<Real*>(k.gradient->data),
            grad_vals);
  }
};

template <bool Electrostatic, bool PreciseGradient = false>
struct RotamerNonbondedStage : StageBase {
  static_assert(!PreciseGradient || Electrostatic);
  static constexpr int channels = Electrostatic ? 1 : 3;
  static int fill(int64_t op, size_t idx, bool cuda_f32) {
    return (idx == 0 && !(PreciseGradient && cuda_f32 && op == 1)) ? 0 : -1;
  }

  template <template <Device> class Ops, Device D, typename Real, bool Bwd>
  static void run_typed(const StageCtx& s, double reach) {
    using I = int32_t;
    using OptGrad = OptionalAccumulator<PreciseGradient && Bwd, Ops, D, Real>;
    using GradReal = typename OptGrad::Value;
    using Ctx = std::conditional_t<
        Electrostatic,
        score::elec::potentials::ElecCtx<Real, I, D, 2, GradReal>,
        score::ljlk::potentials::LJLKCtx<Real, I, D, 2>>;
    TView<I, 2, D> entries;
    TView<Real, 2, D> dtdv;
    auto p = bind_rotamer_nonbonded<D, Real>(
        s, 17, channels, PreciseGradient, reach, entries, dtdv);
    Ctx c{};
    bind_independent_ctx<Electrostatic>(c, p, Views<D>{s.a}, 10);
    c.dispatch_indices = entries;
    if constexpr (!Electrostatic) c.max_dis = Real(reach);
    s.clear();
    ContextManager ctx;
    if constexpr (Bwd) {
      c.dTdV = dtdv;
      OptGrad deriv;
      auto* gptr = deriv.bind(
          ctx,
          &s.out[0],
          PreciseGradient ? static_cast<double*>(s.out[1].data) : nullptr);
      c.dV_dcoords =
          contiguous_view<Vec<GradReal, 3>, 2, D>(gptr, {1, p.atoms});
      if constexpr (Electrostatic)
        score::elec::potentials::
            elec_rotamer_backward_native<Ops, D, Real, I, GradReal>(ctx, c);
      else
        score::ljlk::potentials::ljlk_backward_native<true, Ops, D, Real, I>(
            ctx, c, p.poses);
      deriv.finish(ctx);
    } else {
      c.output = ref_view<Real, 2, D>(s.out[0]);
      c.output_block_pair_energies = true;
      if constexpr (Electrostatic)
        score::elec::potentials::elec_rotamer_forward_native<Ops, D, Real, I>(
            ctx, c);
      else
        score::ljlk::potentials::ljlk_rotamer_forward_native<Ops, D, Real, I>(
            ctx, c);
    }
  }

  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double reach) {
    check(!s.a.empty(), "invalid sparse nonbonded operands");
    dispatch_real_bool(
        require_real(s.a[0]), s.op != 0, [&](auto real, auto backward) {
          run_typed<Ops, D, decltype(real), decltype(backward)::value>(
              s, reach);
        });
  }
};

template <bool PreciseGradient = false>
struct RotamerNonbondedWeightedStage : StageBase {
  static int fill(int64_t op, size_t idx, bool cuda_f32) {
    return (op != 0 && idx == 0 && !(PreciseGradient && cuda_f32)) ? 0 : -1;
  }

  template <template <Device> class Ops, Device D, typename Real, bool Bwd>
  static void run_typed(const StageCtx& s, double reach) {
    using I = int32_t;
    using OptGrad = OptionalAccumulator<PreciseGradient && Bwd, Ops, D, Real>;
    using GradReal = typename OptGrad::Value;
    TView<I, 2, D> entries;
    TView<Real, 2, D> dtdv;
    auto p = bind_rotamer_nonbonded<D, Real>(
        s, 22, 1, PreciseGradient, reach, entries, dtdv);
    Views<D> in{s.a};
    auto weights = in.template v<Real, 1>(21, {4});
    auto tables = bind_fused_tables<D, Real>(in, p, 10);
    s.clear();
    ContextManager ctx;
    OptGrad deriv;
    void* gptr = Bwd ? deriv.bind(
                           ctx,
                           &s.out[0],
                           PreciseGradient ? static_cast<double*>(s.out[1].data)
                                           : nullptr)
                     : nullptr;
    auto n = entries.size(1);
    launch_fused_nonbonded<true, true, Bwd, Ops, D, Real, GradReal>(
        ctx,
        p,
        tables,
        contiguous_view<I, 1, D>(nullptr, {0}),
        entries,
        weights,
        Bwd ? contiguous_view<Real, 1, D>(s.a[23].data, {n})
            : contiguous_view<Real, 1, D>(nullptr, {0}),
        Bwd ? contiguous_view<Real, 4, D>(nullptr, {1, 1, 1, 0})
            : contiguous_view<Real, 4, D>(s.out[0].data, {1, 1, 1, n}),
        contiguous_view<Vec<GradReal, 3>, 2, D>(gptr, {1, Bwd ? p.atoms : 0}),
        nullptr);
    if constexpr (Bwd) deriv.finish(ctx);
  }

  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double reach) {
    check(!s.a.empty(), "invalid fused sparse nonbonded operands");
    dispatch_real_bool(
        require_real(s.a[0]), s.op != 0, [&](auto real, auto backward) {
          run_typed<Ops, D, decltype(real), decltype(backward)::value>(
              s, reach);
        });
  }
};

// ---------------------------------------------------------------------------
// HBond (whole-pose, base indices, sparse rotamer)
// ---------------------------------------------------------------------------
template <typename Real, bool Sparse = false, bool Precise = false>
struct HBondWorkspace {
  PackedWorkspace storage;
  Real* spheres = nullptr;
  double *energy = nullptr, *gradient = nullptr;
  int32_t* neighbors = nullptr;
  size_t neighbor_capacity = 0;
  HBondWorkspace(
      size_t poses,
      size_t blocks,
      size_t atoms,
      void* data = nullptr,
      bool derivative = false)
      : storage(data) {
    auto count = score::common::checked_dispatch_product(
        Sparse ? 1 : poses, atoms, "HB atoms");
    check(count <= INT32_MAX / 9, "HBond flattened layout exceeds int32");
    if constexpr (!Sparse) {
      if (blocks > 0) {
        neighbor_capacity = pose_neighbor_capacity(poses, blocks);
        spheres = storage.take<Real>(poses * blocks * 4);
        neighbors = storage.take<int32_t>(neighbor_capacity);
      }
    }
    if constexpr (!Sparse && std::is_same_v<Real, float>) {
      energy = storage.take<double>(poses);
      if constexpr (Precise)
        if (derivative) gradient = storage.take<double>(count * 3);
    }
  }
};

struct HBondDims {
  int64_t poses, blocks, rots, ports, types, type_atoms, tiles;
};

template <Device D, typename Real>
HBondDims bind_hbond_bases(
    Views<D> in,
    score::hbond::potentials::
        HBondBasesCtxT<TViewBinder<D>::template View, Real, int32_t>& b,
    int i0,
    int i1,
    int i2,
    int i3,
    bool sparse,
    int sparse_type_idx,
    int64_t expected_poses = -1) {
  b.first_rot_for_block = in(i0 + 1, {expected_poses, -1});
  auto poses = b.first_rot_for_block.size(0);
  auto blocks = b.first_rot_for_block.size(1);
  b.first_rot_block_type = in(i0 + 2, {poses, blocks});
  b.rot_coord_offset = in(i0, {sparse ? -1 : poses * blocks});
  auto rots = b.rot_coord_offset.size(0);
  b.block_ind_for_rot = in(i0 + 3, {rots});
  b.pose_ind_for_rot = in(i0 + 4, {rots});
  b.block_type_ind_for_rot =
      sparse ? in.template v<int32_t, 1>(sparse_type_idx, {rots})
             : contiguous_view<int32_t, 1, D>(in[i0 + 2].data, {rots});
  b.pose_stack_inter_residue_connections = in(i0 + 5, {poses, blocks, -1});
  auto ports = b.pose_stack_inter_residue_connections.size(2);
  check(
      ports <= score::hbond::potentials::MAX_N_CONN,
      "HBond native connection capacity exceeded");
  b.block_type_n_atoms = in(i1, {-1});
  auto types = b.block_type_n_atoms.size(0);
  b.block_type_n_interblock_bonds = in(i1 + 1, {types});
  b.block_type_atoms_forming_chemical_bonds = in(i1 + 2, {types, ports});
  b.block_type_n_all_bonds = in(i1 + 3, {types});
  b.block_type_all_bonds = in(i1 + 4, {types, -1});
  b.block_type_atom_all_bond_ranges = in(i1 + 5, {types, -1});
  auto type_atoms = b.block_type_atom_all_bond_ranges.size(1);
  b.block_type_atom_is_hydrogen = in(i1 + 6, {types, type_atoms});
  b.block_type_tile_n_donH = in(i2, {types, -1});
  auto tiles = b.block_type_tile_n_donH.size(1);
  b.block_type_tile_n_acc = in(i2 + 1, {types, tiles});
  b.block_type_tile_donH_inds = in(i2 + 2, {types, tiles, 32});
  b.block_type_tile_acc_inds = in(i2 + 3, {types, tiles, 32});
  b.block_type_tile_hybridization = in(i3, {types, tiles, 32});
  return {poses, blocks, rots, ports, types, type_atoms, tiles};
}

template <bool Sparse = false, bool Weighted = false, bool Precise = false>
struct HBondKernelT : KernelBase {
  static constexpr bool has_workspace = true;
  static constexpr uint8_t zero_mask(Device d, DType real) {
    return (d == Device::CUDA && real == DType::F32) ? (Precise ? 0 : 2) : 3;
  }

  template <template <Device> class Ops, Device D, typename Real, typename Prep>
  static void run_impl(
      TensorSpan a,
      TensorRef energy,
      const TensorRef* gradient,
      TensorRef workspace,
      Prep&& prep) {
    using I = int32_t;
    using namespace score::hbond::potentials;
    bool has_nb = !Sparse && a.size() == 29;
    check(
        has_nb || a.size() == (Sparse ? 30 + size_t(gradient != nullptr) : 28),
        "invalid HBond operands");
    Views<D> in{a};
    int64_t expected_poses = -1, atoms = 0;
    if constexpr (Sparse) {
      atoms = in.template v<Vec<Real, 3>, 1>(0, {-1}).size(0);
    } else {
      auto c = in.template v<Vec<Real, 3>, 2>(0, {-1, -1});
      expected_poses = c.size(0);
      atoms = c.size(1);
    }
    HBondBasesCtxT<TViewBinder<D>::template View, Real, I> bases{};
    auto d = bind_hbond_bases<D, Real>(
        in, bases, 1, 9, 17, 23, Sparse, 28, expected_poses);
    auto count = Sparse ? atoms
                        : score::common::checked_dispatch_product(
                              d.poses, atoms, "HBond atoms");
    check(
        count <= INT32_MAX / 9 && d.rots <= INT32_MAX,
        "HBond flattened layout exceeds int32");
    auto xyz = contiguous_view<Vec<Real, 3>, 1, D>(a[0].data, {count});
    bases.rot_coords = xyz;
    bases.derived_atom_inds = in(27, {count, 3});

    using PairAccum = PrecisePairAccumulator<Precise, Ops, D, Real>;
    using EnergyReal =
        std::conditional_t<Sparse, Real, typename PairAccum::EnergyValue>;
    using GradReal =
        std::conditional_t<Sparse, Real, typename PairAccum::GradValue>;
    HBondCtx<
        Real,
        I,
        D,
        Sparse ? 2 : 4,
        Sparse ? 2 : 3,
        Weighted ? 1 : 2,
        EnergyReal,
        GradReal>
        score{};
    score.rot_coords = xyz;
    score.rot_coord_offset = bases.rot_coord_offset;
    score.block_ind_for_rot = bases.block_ind_for_rot;
    score.block_type_ind_for_rot = bases.block_type_ind_for_rot;
    score.rot_offset_for_block = bases.first_rot_for_block;
    score.pose_stack_near_blocks = in(7, {d.poses, d.blocks, -1, 2});
    auto slots = score.pose_stack_near_blocks.size(2);
    check(slots > 0, "HBond near-block sentinel is missing");
    score.pose_stack_inter_block_bondsep =
        in(8, {d.poses, d.blocks, slots, d.ports, d.ports});
    score.block_type_n_atoms = bases.block_type_n_atoms;
    score.block_type_n_interblock_bonds = bases.block_type_n_interblock_bonds;
    score.block_type_atoms_forming_chemical_bonds =
        bases.block_type_atoms_forming_chemical_bonds;
    score.block_type_path_distance =
        in(16, {d.types, d.type_atoms, d.type_atoms});
    score.block_type_tile_n_donH = bases.block_type_tile_n_donH;
    score.block_type_tile_n_acc = bases.block_type_tile_n_acc;
    score.block_type_tile_donH_inds = bases.block_type_tile_donH_inds;
    score.block_type_tile_acc_inds = bases.block_type_tile_acc_inds;
    score.block_type_tile_donor_type = in(21, {d.types, d.tiles, 32});
    score.block_type_tile_acceptor_type = in(22, {d.types, d.tiles, 32});
    score.block_type_tile_hybridization = bases.block_type_tile_hybridization;
    score.pair_params = in(24, {-1, -1});
    score.pair_polynomials =
        in(25, {score.pair_params.size(0), score.pair_params.size(1)});
    score.global_params = in(26, {1});
    score.derived_atom_inds = bases.derived_atom_inds;

    auto dtype = ElemSpec<Real>::dtype;
    if constexpr (Sparse) {
      score.dispatch_indices = in(29, {3, -1});
      auto entries = score.dispatch_indices.size(1);
      if (gradient) {
        score.dTdV = in(30, {1, entries});
        require_shape(*gradient, dtype, {count, 3});
      } else {
        require_shape(energy, dtype, {1, entries});
      }
    } else {
      require_shape(energy, dtype, {d.poses});
      if (gradient) require_shape(*gradient, dtype, {d.poses, atoms, 3});
      if (has_nb) validate_pose_neighbors(a[28], d.poses, d.blocks);
    }

    HBondWorkspace<Real, Sparse, Precise> sizing(
        d.poses, has_nb ? 0 : d.blocks, atoms, nullptr, gradient != nullptr);
    prep(sizing.storage.size_bytes());

    HBondWorkspace<Real, Sparse, Precise> work(
        d.poses,
        has_nb ? 0 : d.blocks,
        atoms,
        workspace.data,
        gradient != nullptr);
    score.derived_coords = TView<Vec<Real, 3>, 2, D>{};
    ContextManager ctx;
    TView<I, 1, D> neighbors{};
    if constexpr (!Sparse) {
      neighbors = resolve_pose_neighbors<Ops, D, Real>(
          ctx,
          has_nb ? &a[28] : nullptr,
          xyz,
          bases.rot_coord_offset,
          bases.block_ind_for_rot,
          bases.pose_ind_for_rot,
          bases.block_type_ind_for_rot,
          bases.block_type_n_atoms,
          bases.first_rot_block_type,
          work.spheres,
          work.neighbors,
          work.neighbor_capacity,
          Real(hbond_neighbor_reach()));
    }

    std::optional<PairAccum> accum;
    if constexpr (!Sparse)
      accum.emplace(ctx, energy, gradient, work.energy, work.gradient);
    if constexpr (Sparse) {
      score.output = contiguous_view<Real, 2, D>(
          gradient ? nullptr : energy.data,
          {1, gradient ? 0 : score.dispatch_indices.size(1)});
    } else {
      score.output = accum->template energy_view<4>({1, d.poses, 1, 1});
      score.dTdV = contiguous_view<Real, 4, D>(energy.data, {1, d.poses, 1, 1});
    }
    if (gradient) {
      if constexpr (Precise)
        score.dV_dcoords = contiguous_view<Vec<GradReal, 3>, 2, D>(
            accum->grad_ptr, {1, count});
      else if constexpr (Weighted)
        score.dV_dcoords = ref_view<Vec<Real, 3>, 1, D>(*gradient);
      else
        score.dV_dcoords =
            contiguous_view<Vec<Real, 3>, 2, D>(gradient->data, {1, count});
    }
    score.max_n_blocks = d.blocks;
    score.output_block_pair_energies = Sparse;
    score.accumulate_derivs = gradient != nullptr;
    if constexpr (Sparse) {
      launch_hbond_rotamer<Weighted, Ops, D, Real, I>(ctx, score);
    } else {
      LAUNCH_BOX_32;
      score.max_n_upper_triangle_inds =
          score::common::checked_triangular_size(d.blocks, true, "HB pairs");
      auto launch = [&](auto evaluate) {
        score::common::sphere_overlap::
            launch_precomputed_block_neighbors<Ops, D, launch_t, I>(
                ctx, neighbors, d.poses, d.blocks, evaluate);
      };
      launch_hbond_pose<Ops, D, Real, I>(
          score, d.poses, d.rots, neighbors.size(0), !has_nb, launch);
      accum->finish(ctx);
    }
  }

  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k) {
    run_impl<Ops, D, Real>(
        k.a, k.energy, k.gradient, *k.workspace, [&](size_t ws) {
          k.prepare(ws);
        });
  }
};
using HBondKernel = HBondKernelT<false>;
using HBondPreciseKernel = HBondKernelT<false, false, true>;

struct HBondBaseIndicesStage : StageBase {
  static int fill(int64_t, size_t, bool) { return 0xff; }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s) {
    using namespace score::hbond::potentials;
    check(
        (s.op == 0 || s.op == 1) && s.a.size() == (s.op ? 19 : 18)
            && s.out.size() == 1 && s.extent >= 0 && s.extent <= INT32_MAX / 3,
        "invalid HBond base-indices operands");
    HBondBasesCtxT<TViewBinder<D>::template View, float, int32_t> b{};
    bind_hbond_bases<D, float>(Views<D>{s.a}, b, 0, 6, 13, 17, s.op == 1, 18);
    b.derived_atom_inds = Views<D>{s.out}(0, {s.extent, 3});
    s.clear();
    ContextManager ctx;
    launch_hbond_bases<Ops, D, float, int32_t, false>(ctx, b);
  }
};

struct RotamerHBondStage : StageBase {
  static int fill(int64_t, size_t idx, bool) { return idx == 0 ? 0 : -1; }
  template <template <Device> class Ops, Device D, typename Real, bool Bwd>
  static void run_typed(const StageCtx& s) {
    HBondKernelT<true, Bwd>::template run_impl<Ops, D, Real>(
        s.a, s.out[0], Bwd ? &s.out[0] : nullptr, s.out[1], [&](size_t ws) {
          require_workspace(s.out[1], ws);
          s.clear();
        });
  }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double) {
    check(
        (s.op == 0 || s.op == 1) && !s.a.empty() && s.out.size() == 2,
        "invalid sparse HBond outputs");
    dispatch_real_bool(
        require_real(s.a[0]), s.op != 0, [&](auto real, auto backward) {
          run_typed<Ops, D, decltype(real), decltype(backward)::value>(s);
        });
  }
};

// ---------------------------------------------------------------------------
// LK-Ball (water gen + score + composed backward, whole-pose & sparse rotamer)
// ---------------------------------------------------------------------------
template <
    typename Real,
    bool Weighted = false,
    bool Sparse = false,
    bool Precise = false>
struct LKBallWorkspace {
  PackedWorkspace storage;
  using AccumReal = std::conditional_t<Precise, double, Real>;
  Real *spheres, *waters, *weights;
  AccumReal *water_gradient, *channel_energy, *coordinate_gradient;
  int32_t *neighbors, *lockstep;
  size_t neighbor_capacity;
  LKBallWorkspace(
      size_t poses,
      size_t blocks,
      size_t atoms,
      bool derivative,
      void* data = nullptr)
      : storage(data) {
    bool build_nb = !Sparse && blocks > 0;
    neighbor_capacity = build_nb ? pose_neighbor_capacity(poses, blocks) : 0;
    spheres = storage.take<Real>(build_nb ? poses * blocks * 4 : 0);
    neighbors = storage.take<int32_t>(neighbor_capacity);
    lockstep = storage.take<int32_t>(Sparse ? 0 : 1);
    auto count = Sparse ? atoms : poses * atoms;
    waters = storage.take<Real>(count * 4 * 3);
    water_gradient = storage.take<AccumReal>(derivative ? count * 4 * 3 : 0);
    coordinate_gradient =
        storage.take<AccumReal>(Precise && derivative ? count * 3 : 0);
    weights = storage.take<Real>(derivative && !Sparse ? poses * 4 : 0);
    channel_energy =
        storage.take<AccumReal>(Weighted || Precise ? poses * 4 : 0);
  }
};

template <bool Weighted = false, bool Sparse = false, bool Precise = false>
struct LKBallKernelT : KernelBase {
  static constexpr bool has_workspace = true;
  static constexpr size_t base_operands = Sparse ? 37 : (Weighted ? 35 : 34);
  static constexpr uint8_t zero_mask(Device, DType real) {
    bool f32 = real == DType::F32;
    return uint8_t(!Weighted && !(Precise && f32))
           | uint8_t((!(Precise && f32)) << 1);
  }

  template <template <Device> class Ops, Device D, typename Real>
  static void run_impl(
      TensorSpan a,
      TensorRef energy,
      const TensorRef* gradient,
      TensorRef workspace,
      double reach,
      const KernelCtx* kctx,
      const StageCtx* sctx) {
    using I = int32_t;
    constexpr bool precise = Precise && std::is_same_v<Real, float>;
    static_assert(!Precise || !Sparse);
    using AccumReal = std::conditional_t<precise, double, Real>;
    using namespace score::lk_ball::potentials;
    bool has_nb = !Sparse && a.size() == base_operands + 1;
    bool water_only = Sparse && sctx && sctx->op == 2;
    bool precomp_waters = Sparse && sctx && sctx->op == 3;
    check(
        (has_nb
         || a.size()
                == (Sparse ? ((gradient || precomp_waters) ? 38 : 37)
                           : base_operands))
            && std::isfinite(reach) && reach > 0,
        "invalid LK-ball operands");
    Views<D> in{a};
    int64_t expected_poses = -1, atoms = 0;
    if constexpr (Sparse) {
      atoms = in.template v<Vec<Real, 3>, 1>(0, {-1}).size(0);
    } else {
      auto c = in.template v<Vec<Real, 3>, 2>(0, {-1, -1});
      expected_poses = c.size(0);
      atoms = c.size(1);
    }
    WaterGenCtx<Real, I, D> water{};
    water.first_rot_block_type = in(4, {expected_poses, -1});
    auto poses = water.first_rot_block_type.size(0);
    auto blocks = water.first_rot_block_type.size(1);
    water.rot_coord_offset = in(1, {Sparse ? -1 : poses * blocks});
    auto rots = water.rot_coord_offset.size(0);
    auto count = Sparse ? atoms
                        : score::common::checked_dispatch_product(
                              poses, atoms, "LK-ball atoms");
    check(
        count <= INT32_MAX / 12 && rots <= INT32_MAX && poses <= INT32_MAX / 4,
        "LK-ball native flattened layout exceeds int32");
    auto xyz = contiguous_view<Vec<Real, 3>, 1, D>(a[0].data, {count});
    auto types = Sparse ? in.template v<I, 1>(34, {rots})
                        : contiguous_view<I, 1, D>(a[4].data, {rots});
    water.rot_coords = xyz;
    water.pose_ind_for_rot = in(2, {rots});
    water.block_ind_for_rot = in(3, {rots});
    water.block_type_ind_for_rot = types;
    water.first_rot_for_block = in(5, {poses, blocks});
    water.rot_offset_for_block = water.first_rot_for_block;
    water.pose_stack_inter_residue_connections = in(6, {poses, blocks, -1});
    auto ports = water.pose_stack_inter_residue_connections.size(2);
    check(
        ports <= lk_max_n_conn, "LK-ball native connection capacity exceeded");
    water.block_type_n_atoms = in(7, {-1});
    auto ntypes = water.block_type_n_atoms.size(0);
    water.block_type_n_interblock_bonds = in(8, {ntypes});
    water.block_type_atoms_forming_chemical_bonds = in(9, {ntypes, ports});
    water.block_type_n_all_bonds = in(10, {ntypes});
    water.block_type_all_bonds = in(11, {ntypes, -1});
    water.block_type_atom_all_bond_ranges = in(12, {ntypes, -1});
    auto ta = water.block_type_atom_all_bond_ranges.size(1);
    water.block_type_atom_is_hydrogen = in(13, {ntypes, ta});
    water.block_type_tile_n_donH = in(14, {ntypes, -1});
    auto tiles = water.block_type_tile_n_donH.size(1);
    water.block_type_tile_n_acc = in(15, {ntypes, tiles});
    water.block_type_tile_donH_inds = in(16, {ntypes, tiles, 32});
    water.block_type_tile_don_hvy_inds = in(17, {ntypes, tiles, 32});
    water.block_type_tile_which_donH_for_hvy = in(18, {ntypes, tiles, 32});
    water.block_type_tile_acc_inds = in(19, {ntypes, tiles, 32});
    water.block_type_tile_hybridization = in(20, {ntypes, tiles, 32});
    water.block_type_tile_acc_n_attached_H = in(21, {ntypes, tiles, 32});
    water.global_params = in(22, {1});
    water.sp2_water_tors = in(23, {-1});
    water.sp3_water_tors = in(24, {-1});
    water.ring_water_tors = in(25, {-1});
    water.n_rots_total = rots;

    LKBallCtx<Real, I, D, Sparse ? 2 : 4, AccumReal, AccumReal> score{};
    score.rot_coords = xyz;
    score.rot_coord_offset = water.rot_coord_offset;
    score.rot_offset_for_block = water.first_rot_for_block;
    score.block_type_ind_for_rot = types;
    score.block_ind_for_rot = water.block_ind_for_rot;
    score.pose_stack_inter_residue_connections =
        water.pose_stack_inter_residue_connections;
    score.pose_stack_near_blocks = in(26, {poses, blocks, -1, 2});
    auto slots = score.pose_stack_near_blocks.size(2);
    check(slots > 0, "LK-ball near-block sentinel is missing");
    score.pose_stack_inter_block_bondsep =
        in(27, {poses, blocks, slots, ports, ports});
    score.block_type_n_atoms = water.block_type_n_atoms;
    score.block_type_n_interblock_bonds = water.block_type_n_interblock_bonds;
    score.block_type_atoms_forming_chemical_bonds =
        water.block_type_atoms_forming_chemical_bonds;
    score.block_type_path_distance = in(28, {ntypes, ta, ta});
    score.block_type_tile_n_polar_atoms = in(29, {ntypes, tiles});
    score.block_type_tile_n_occluder_atoms = in(30, {ntypes, tiles});
    score.block_type_tile_pol_occ_inds = in(31, {ntypes, tiles, 32});
    score.block_type_tile_lk_ball_params = in(32, {ntypes, tiles, 32});
    score.global_params = in(33, {1});
    score.max_n_blocks = blocks;

    auto dtype = ElemSpec<Real>::dtype;
    TView<Real, 1, D> user_weights =
        Weighted ? in.template v<Real, 1>(34, {4})
                 : contiguous_view<Real, 1, D>(nullptr, {0});
    if constexpr (Sparse) {
      water.lockstep_group_for_block = in(35, {poses, blocks});
      score.dispatch_indices = in(36, {3, -1});
      auto entries = score.dispatch_indices.size(1);
      if (water_only) {
        require_shape(energy, dtype, {atoms, lk_max_n_water, 3});
        auto waters = contiguous_view<Vec<Real, 3>, 2, D>(
            energy.data, {count, lk_max_n_water});
        water.water_coords = waters;
        ContextManager ctx;
        LAUNCH_BOX_128;
        auto* water_data = static_cast<Real*>(energy.data);
        size_t n_waters = size_t(count) * lk_max_n_water * 3;
        Ops<D>::template forall_independent<launch_t>(
            ctx, n_waters, [=] TMOL_DEVICE_FUNC(int i) {
              water_data[i] = std::numeric_limits<Real>::quiet_NaN();
            });
        water_gen_forward<Ops, D, Real, I>(ctx, water);
        return;
      }
      if (precomp_waters) {
        require_shape(a[37], dtype, {atoms, lk_max_n_water, 3});
        require_shape(energy, dtype, {4, entries});
        sctx->clear();
        score.water_coords = contiguous_view<Vec<Real, 3>, 2, D>(
            a[37].data, {count, lk_max_n_water});
        score.output_block_pair_energies = true;
        score.n_block_pairs = entries;
        score.output = contiguous_view<Real, 2, D>(energy.data, {4, entries});
        ContextManager ctx;
        lk_ball_rotamer_native<false, Ops, D, Real, I>(ctx, score);
        return;
      }
      if (gradient) {
        in.template v<Real, 2>(37, {4, entries});
        require_shape(*gradient, dtype, {atoms, 3});
      } else {
        require_shape(energy, dtype, {4, entries});
      }
    } else if constexpr (Weighted) {
      require_shape(energy, dtype, {poses});
      if (gradient) require_shape(*gradient, dtype, {poses, atoms, 3});
      if (has_nb) validate_pose_neighbors(a[35], poses, blocks);
    } else {
      require_shape(energy, dtype, {4, poses});
      if (gradient) require_shape(*gradient, dtype, {4, poses, atoms, 3});
      if (has_nb) validate_pose_neighbors(a[34], poses, blocks);
    }

    LKBallWorkspace<Real, Weighted, Sparse, precise> sizing(
        poses, has_nb ? 0 : blocks, atoms, gradient != nullptr);
    if constexpr (Sparse) {
      require_workspace(workspace, sizing.storage.size_bytes());
      sctx->clear();
    } else {
      kctx->prepare(sizing.storage.size_bytes());
    }

    LKBallWorkspace<Real, Weighted, Sparse, precise> work(
        poses, has_nb ? 0 : blocks, atoms, gradient != nullptr, workspace.data);
    if constexpr (!Sparse) {
      int64_t ls_shape[2] = {poses, blocks}, ls_strides[2] = {0, 0};
      water.lockstep_group_for_block =
          TView<I, 2, D>(work.lockstep, ls_shape, ls_strides);
    }
    auto waters = contiguous_view<Vec<Real, 3>, 2, D>(
        work.waters, {count, lk_max_n_water});
    water.water_coords = waters;
    score.water_coords = waters;

    ContextManager ctx;
    LAUNCH_BOX_128;
    auto lockstep = work.lockstep;
    auto water_data = work.waters;
    auto channel_energy = work.channel_energy;
    size_t n_waters = size_t(count) * lk_max_n_water * 3;
    size_t n_energy =
        (!Sparse && (Weighted || precise)) ? size_t(4) * poses : 0;
    size_t n_init =
        std::max(n_waters, std::max<size_t>(Sparse ? 0 : 1, n_energy));
    Ops<D>::template forall_independent<launch_t>(
        ctx, n_init, [=] TMOL_DEVICE_FUNC(int i) {
          size_t idx = size_t(i);
          if (idx < n_waters)
            water_data[idx] = std::numeric_limits<Real>::quiet_NaN();
          if (!Sparse && idx == 0) lockstep[0] = -1;
          if (idx < n_energy) channel_energy[idx] = 0;
        });
    TView<I, 1, D> neighbors{};
    if constexpr (!Sparse) {
      neighbors = resolve_pose_neighbors<Ops, D, Real>(
          ctx,
          has_nb ? &a[a.size() - 1] : nullptr,
          xyz,
          water.rot_coord_offset,
          water.block_ind_for_rot,
          water.pose_ind_for_rot,
          types,
          water.block_type_n_atoms,
          water.first_rot_block_type,
          work.spheres,
          work.neighbors,
          work.neighbor_capacity,
          Real(reach));
    }
    water_gen_forward<Ops, D, Real, I>(ctx, water);

    if constexpr (Weighted && !Sparse) {
      if (gradient) {
        score.output = contiguous_view<AccumReal, 4, D>(
            static_cast<void*>(work.channel_energy), {1, poses, 1, 1});
        score.n_block_pairs = score::common::checked_triangular_size(
            blocks, true, "LK-ball block pairs");
        score.dTdV = contiguous_view<Real, 4, D>(
            static_cast<void*>(work.weights), {4, poses, 1, 1});
        score.dV_d_water_coords = contiguous_view<Vec<AccumReal, 3>, 2, D>(
            work.water_gradient, {count, lk_max_n_water});
        auto weights = work.weights;
        auto water_grad = work.water_gradient;
        auto* coord_grad = work.coordinate_gradient;
        size_t n_wgrad = size_t(count) * lk_max_n_water * 3;
        size_t n_cgrad = precise ? size_t(count) * 3 : 0;
        size_t n_weights = size_t(4) * poses;
        size_t n_bwd = std::max(n_wgrad, n_weights);
        Ops<D>::template forall_independent<launch_t>(
            ctx, n_bwd, [=] TMOL_DEVICE_FUNC(int i) {
              size_t idx = size_t(i);
              if (idx < n_wgrad) water_grad[idx] = 0;
              if (idx < n_cgrad) coord_grad[idx] = 0;
              if (idx < n_weights) weights[idx] = user_weights[idx / poses];
            });
        score.dV_d_pose_coords = contiguous_view<Vec<AccumReal, 3>, 1, D>(
            precise ? static_cast<void*>(coord_grad) : gradient->data, {count});
        lk_ball_score_water_backward<
            false,
            Ops,
            D,
            Real,
            I,
            4,
            AccumReal,
            AccumReal,
            true>(ctx, score, water, neighbors, poses, !has_nb);
        auto total = ref_view<Real, 1, D>(energy);
        auto* ce = work.channel_energy;
        Ops<D>::template forall_independent<launch_t>(
            ctx, poses, [=] TMOL_DEVICE_FUNC(int p) {
              total[p] = Real(ce[p]);
            });
        if constexpr (precise)
          downcast_buffer<Ops, D, Real>(
              ctx, coord_grad, static_cast<Real*>(gradient->data), count * 3);
        return;
      }
    }
    if constexpr (Sparse) {
      score.output_block_pair_energies = true;
      score.n_block_pairs = score.dispatch_indices.size(1);
      score.output = contiguous_view<Real, 2, D>(
          gradient ? nullptr : energy.data, {4, score.n_block_pairs});
      if (!gradient) lk_ball_rotamer_native<false, Ops, D, Real, I>(ctx, score);
    } else {
      score.output = contiguous_view<AccumReal, 4, D>(
          Weighted || precise ? static_cast<void*>(work.channel_energy)
                              : energy.data,
          {4, poses, 1, 1});
      score.n_block_pairs = score::common::checked_triangular_size(
          blocks, true, "LK-ball block pairs");
      lk_ball_pose_native<false, Ops, D, Real, I>(
          ctx, score, neighbors, poses, !has_nb);
    }
    if constexpr (Weighted) {
      auto channels = score.output;
      auto total = ref_view<Real, 1, D>(energy);
      Ops<D>::template forall_independent<launch_t>(
          ctx, poses, [=] TMOL_DEVICE_FUNC(int p) {
            Real value = 0;
            for (int c = 0; c < 4; ++c)
              value += user_weights[c] * Real(channels[c][p][0][0]);
            total[p] = value;
          });
    }
    if constexpr (precise && !Weighted)
      downcast_buffer<Ops, D, Real>(
          ctx, work.channel_energy, static_cast<Real*>(energy.data), 4 * poses);
    if (!gradient) return;
    score.dTdV = contiguous_view<Real, 4, D>(
        Sparse ? a[37].data : static_cast<void*>(work.weights),
        {4, Sparse ? score.dispatch_indices.size(1) : poses, 1, 1});
    score.dV_d_water_coords = contiguous_view<Vec<AccumReal, 3>, 2, D>(
        work.water_gradient, {count, lk_max_n_water});
    auto weights = work.weights;
    auto water_grad = work.water_gradient;
    auto* coord_grad = work.coordinate_gradient;
    size_t n_wgrad = size_t(count) * lk_max_n_water * 3;
    size_t n_cgrad = precise ? size_t(count) * 3 : 0;
    size_t n_weights = Sparse ? 0 : size_t(4) * poses;
    size_t n_bwd = std::max(n_wgrad, n_weights);
    for (int channel = 0; channel < (Sparse || Weighted ? 1 : 4); ++channel) {
      Ops<D>::template forall_independent<launch_t>(
          ctx, n_bwd, [=] TMOL_DEVICE_FUNC(int i) {
            size_t idx = size_t(i);
            if (idx < n_wgrad) water_grad[idx] = 0;
            if (idx < n_cgrad) coord_grad[idx] = 0;
            if (idx < n_weights)
              weights[idx] = Weighted ? user_weights[idx / poses]
                                      : Real(int(idx / poses) == channel);
          });
      score.dV_d_pose_coords = contiguous_view<Vec<AccumReal, 3>, 1, D>(
          precise
              ? static_cast<void*>(coord_grad)
              : static_cast<void*>(
                    static_cast<Real*>(gradient->data) + channel * count * 3),
          {count});
      lk_ball_score_water_backward<Sparse, Ops, D, Real, I>(
          ctx, score, water, neighbors, poses, !has_nb);
      if constexpr (precise)
        downcast_buffer<Ops, D, Real>(
            ctx,
            coord_grad,
            static_cast<Real*>(gradient->data) + channel * count * 3,
            count * 3);
    }
  }

  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k, double reach) {
    run_impl<Ops, D, Real>(
        k.a, k.energy, k.gradient, *k.workspace, reach, &k, nullptr);
  }
};

struct RotamerLKBallStage : StageBase {
  static int fill(int64_t, size_t idx, bool) { return idx == 0 ? 0 : -1; }
  template <template <Device> class Ops, Device D, typename Real>
  static void run_typed(const StageCtx& s, double reach) {
    LKBallKernelT<false, true>::template run_impl<Ops, D, Real>(
        s.a,
        s.out[0],
        s.op == 1 ? &s.out[0] : nullptr,
        s.out[1],
        reach,
        nullptr,
        &s);
  }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double reach) {
    check(
        (s.op >= 0 && s.op <= 3) && !s.a.empty() && s.out.size() == 2,
        "invalid sparse LK-ball operands");
    dispatch_real(require_real(s.a[0]), [&](auto real) {
      run_typed<Ops, D, decltype(real)>(s, reach);
    });
  }
};

using LKBallKernel = LKBallKernelT<false>;
using LKBallWeightedKernel = LKBallKernelT<true>;
using LKBallPreciseKernel = LKBallKernelT<false, false, true>;
using LKBallWeightedPreciseKernel = LKBallKernelT<true, false, true>;

}  // namespace tmol::kernels
