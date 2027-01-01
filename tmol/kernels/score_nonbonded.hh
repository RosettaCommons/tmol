#pragma once
// Framework-free TensorRef runners for all nonbonded terms (LJLK, Elec, HBond,
// LKBall).

#include <tmol/kernels/hbond_topology.hh>
#include <tmol/kernels/plan_nonbonded.hh>
#include <tmol/kernels/registry.hh>

namespace tmol::kernels {

// ---------------------------------------------------------------------------
// Shared nonbonded workspace, output-validation, and topology helpers
// ---------------------------------------------------------------------------
template <typename Real>
struct NeighborWorkspace {
  PackedWorkspace storage;
  Real* spheres = nullptr;
  int32_t* neighbors = nullptr;
  size_t neighbor_capacity = 0;

  explicit NeighborWorkspace(void* data = nullptr) : storage(data) {}

  void take_neighbors(size_t poses, size_t blocks, bool build) {
    if (!build) return;
    neighbor_capacity = pose_neighbor_capacity(poses, blocks);
    spheres = storage.take<Real>(poses * blocks * 4);
    neighbors = storage.take<int32_t>(neighbor_capacity);
  }
};

struct NonbondedCall {
  TensorSpan a;
  TensorRef energy;
  const TensorRef *gradient, *workspace;
  const KernelCtx* kctx = nullptr;
  const StageCtx* sctx = nullptr;

  void prepare(size_t ws) const {
    if (kctx)
      kctx->prepare(ws);
    else {
      require_workspace(*workspace, ws);
      sctx->clear();
    }
  }
};
inline NonbondedCall kernel_call(const KernelCtx& k) {
  return {k.a, k.energy, k.gradient, k.workspace, &k, nullptr};
}
inline NonbondedCall stage_call(const StageCtx& s, bool bwd) {
  return {s.a, s.out[0], bwd ? &s.out[0] : nullptr, &s.out[1], nullptr, &s};
}

template <bool Sparse, typename Real>
inline void require_nonbonded_outputs(
    const TensorRef& energy,
    const TensorRef* gradient,
    int64_t poses,
    int64_t atoms,
    int ch,
    int64_t count_or_blocks,
    const TensorRef* shared_nb = nullptr) {
  auto dt = ElemSpec<Real>::dtype;
  if constexpr (Sparse) {
    if (gradient)
      require_shape(*gradient, dt, {atoms, 3});
    else
      require_shape(energy, dt, {ch, count_or_blocks});
  } else {
    if (ch == 1) {
      require_shape(energy, dt, {poses});
      if (gradient) require_shape(*gradient, dt, {poses, atoms, 3});
    } else {
      require_shape(energy, dt, {ch, poses});
      if (gradient) require_shape(*gradient, dt, {ch, poses, atoms, 3});
    }
    if (shared_nb) validate_pose_neighbors(*shared_nb, poses, count_or_blocks);
  }
}

template <bool Sparse, class Real, Device D>
std::pair<int64_t, int64_t> nonbonded_dimensions(Views<D> in) {
  if constexpr (Sparse)
    return {-1, in.template v<Vec<Real, 3>, 1>(0, {-1}).size(0)};
  auto xyz = in.template v<Vec<Real, 3>, 2>(0, {-1, -1});
  return {xyz.size(0), xyz.size(1)};
}

template <Device D, typename Real>
struct NonbondedPrefix {
  using I = int32_t;
  int64_t poses, atoms, blocks, rots;
  TView<Vec<Real, 3>, 1, D> xyz;
  TView<I, 1, D> coord_offset, block_ind, pose_ind, type_ind, type_n_atoms;
  TView<I, 2, D> block_offset, first_type;
  TView<I, 4, D> near_blocks;
  TView<int8_t, 5, D> bondsep;
};

template <Device D, class Score, class Base, class Real>
void bind_polar_score(
    Score& s,
    TView<Vec<Real, 3>, 1, D> xyz,
    const Base& b,
    Views<D> in,
    size_t nb_slot,
    int64_t poses,
    int64_t blocks,
    int64_t ports) {
  s.rot_coords = xyz;
  s.rot_coord_offset = b.rot_coord_offset;
  s.block_ind_for_rot = b.block_ind_for_rot;
  s.block_type_ind_for_rot = b.block_type_ind_for_rot;
  s.rot_offset_for_block = b.first_rot_for_block;
  s.block_type_n_atoms = b.block_type_n_atoms;
  s.block_type_atoms_forming_chemical_bonds =
      b.block_type_atoms_forming_chemical_bonds;
  s.pose_stack_near_blocks = in(nb_slot, {poses, blocks, -1, 2});
  auto slots = s.pose_stack_near_blocks.size(2);
  check(slots > 0, "polar near-block sentinel is missing");
  s.pose_stack_inter_block_bondsep =
      in(nb_slot + 1, {poses, blocks, slots, ports, ports});
  s.max_n_blocks = blocks;
}

template <
    template <Device> class Ops,
    Device D,
    class Real,
    class Topo,
    class Work>
auto nonbonded_neighbors(
    ContextManager& ctx,
    const TensorRef* shared,
    TView<Vec<Real, 3>, 1, D> xyz,
    const Topo& t,
    Work& w,
    Real reach,
    bool skip_single = false) {
  if constexpr (std::is_same_v<Topo, NonbondedPrefix<D, Real>>)
    return resolve_pose_neighbors<Ops, D, Real>(
        ctx,
        shared,
        xyz,
        t.coord_offset,
        t.block_ind,
        t.pose_ind,
        t.type_ind,
        t.type_n_atoms,
        t.first_type,
        w.spheres,
        w.neighbors,
        w.neighbor_capacity,
        reach,
        skip_single);
  else
    return resolve_pose_neighbors<Ops, D, Real>(
        ctx,
        shared,
        xyz,
        t.rot_coord_offset,
        t.block_ind_for_rot,
        t.pose_ind_for_rot,
        t.block_type_ind_for_rot,
        t.block_type_n_atoms,
        t.first_rot_block_type,
        w.spheres,
        w.neighbors,
        w.neighbor_capacity,
        reach,
        skip_single);
}

// ---------------------------------------------------------------------------
// LJLK + Elec (fused & independent, whole-pose & sparse rotamer)
// ---------------------------------------------------------------------------
template <typename Real, int AccumChannels>
struct NonbondedWorkspace : NeighborWorkspace<Real> {
  using NeighborWorkspace<Real>::storage;
  double *accumulation, *gradient_accumulation;
  NonbondedWorkspace(
      size_t poses,
      size_t blocks,
      void* data = nullptr,
      size_t gradient_values = 0)
      : NeighborWorkspace<Real>(data) {
    this->take_neighbors(poses, blocks, blocks > 1);
    accumulation = storage.template take<double>(AccumChannels * poses);
    gradient_accumulation = storage.template take<double>(gradient_values);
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

template <bool Sparse, Device D, typename Real>
NonbondedPrefix<D, Real> bind_nonbonded_prefix(TensorSpan a) {
  using I = int32_t;
  Views<D> in{a};
  NonbondedPrefix<D, Real> p{};
  auto [ep, atoms] = nonbonded_dimensions<Sparse, Real>(in);
  p.first_type = in(5, {ep, -1});
  p.poses = p.first_type.size(0);
  p.blocks = p.first_type.size(1);
  p.atoms = atoms;
  int64_t exp_rots = Sparse ? -1
                            : score::common::checked_dispatch_product(
                                  p.poses, p.blocks, "nonbonded blocks");
  int64_t natoms = Sparse ? atoms
                          : score::common::checked_dispatch_product(
                                p.poses, atoms, "nonbonded atoms");
  p.xyz = contiguous_view<Vec<Real, 3>, 1, D>(a[0].data, {natoms});
  p.coord_offset = in(1, {exp_rots});
  p.rots = p.coord_offset.size(0);
  p.block_offset = in(Sparse ? 6 : 2, {p.poses, p.blocks});
  p.block_ind = in(Sparse ? 2 : 3, {p.rots});
  p.pose_ind = in(Sparse ? 3 : 4, {p.rots});
  p.type_ind = Sparse ? in.template v<I, 1>(4, {p.rots})
                      : contiguous_view<I, 1, D>(a[5].data, {p.rots});
  auto top = in.tail(Sparse ? 7 : 6);
  p.near_blocks = top(0, {p.poses, p.blocks, -1, 2});
  auto slots = p.near_blocks.size(2);
  p.bondsep = top(1, {p.poses, p.blocks, slots, -1, -1});
  auto ports = p.bondsep.size(3);
  check(
      slots > 0 && ports <= 12 && p.bondsep.size(4) == ports,
      "invalid native nonbonded connection layout");
  p.type_n_atoms = top(2, {-1});
  return p;
}

// Pose and sparse calls differ in their leading topology operands.
template <class Pair, int Rank, class GradReal, Device D, class Real>
auto bind_pair_score(const NonbondedPrefix<D, Real>& p, Views<D> tables) {
  if constexpr (Pair::fused) {
    FusedPairContext<D, Real> c{};
    bind_pair_inputs(c, p);
    bind_fused_tables<D, Real>(c, tables);
    if constexpr (Pair::channels == 1)
      c.score_weights = tables.template v<Real, 1>(11, {4});
    return c;
  } else {
    AtomPairContext<typename Pair::Layout, D, Real, Rank, GradReal> c{};
    bind_pair_inputs(c, p);
    bind_radial_tables(c, c.params, tables);
    return c;
  }
}

template <class Pair, bool PreciseGradient = false>
struct NonbondedKernel : KernelBase {
  static constexpr bool has_workspace = true;
  static constexpr int channels = Pair::channels;
  static constexpr size_t base_operands = 9 + Pair::table_count;
  static constexpr uint8_t zero_mask(Device, DType real) {
    return (Pair::fused ? 0 : 1)
           | (PreciseGradient && real == DType::F32 ? 0 : 2);
  }

  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k, double reach) {
    bool const has_nb = k.a.size() == base_operands + 1;
    check(
        (has_nb || k.a.size() == base_operands) && std::isfinite(reach)
            && reach > 0,
        "invalid native nonbonded operands");
    constexpr bool precise = PreciseGradient && std::is_same_v<Real, float>;
    using GradReal = std::conditional_t<precise, double, Real>;
    auto p = bind_nonbonded_prefix<false, D, Real>(k.a);
    const TensorRef* nb = has_nb ? &k.a[base_operands] : nullptr;
    require_nonbonded_outputs<false, Real>(
        k.energy, k.gradient, p.poses, p.atoms, channels, p.blocks, nb);
    auto c = bind_pair_score<Pair, 4, GradReal>(p, Views<D>{k.a}.tail(9));
    bool const deriv = k.gradient != nullptr;
    auto gv =
        nonbonded_gradient_values(precise, p.poses, p.atoms, channels, deriv);
    using WS = NonbondedWorkspace<Real, Pair::accum_channels>;
    auto blocks = has_nb ? 0 : p.blocks;
    k.prepare(WS(p.poses, blocks, nullptr, gv).storage.size_bytes());
    WS work(p.poses, blocks, k.workspace->data, gv);
    ContextManager ctx;
    if constexpr (Pair::fused || D == Device::CPU)
      zero_values<Ops, D>(
          ctx, work.accumulation, size_t(Pair::accum_channels) * p.poses + gv);
    else if constexpr (precise)
      zero_values<Ops, D>(ctx, work.gradient_accumulation, gv);
    auto neighbors =
        nonbonded_neighbors<Ops, D>(ctx, nb, p.xyz, p, work, Real(reach), true);
    c.output =
        contiguous_view<Real, 4, D>(k.energy.data, {channels, p.poses, 1, 1});
    void* gptr = precise && deriv ? work.gradient_accumulation
                                  : (deriv ? k.gradient->data : nullptr);
    auto gview = contiguous_view<Vec<GradReal, 3>, 2, D>(
        gptr, {channels, deriv ? p.poses * p.atoms : 0});
    if constexpr (Pair::fused) {
      Pair::template pose<Ops, D>(
          ctx, c, neighbors, p.rots, deriv, gview, work.accumulation, !has_nb);
    } else {
      c.dV_dcoords = gview;
      c.max_n_upper_triangle_inds = score::common::checked_triangular_size(
          p.blocks, true, "nonbonded pairs");
      Pair::template pose<Ops, D>(
          ctx, c, neighbors, p.poses, deriv, work.accumulation);
    }
    if constexpr (precise)
      if (deriv) {
        auto* dst = static_cast<Real*>(k.gradient->data);
        downcast_buffer<Ops, D, Real>(ctx, work.gradient_accumulation, dst, gv);
      }
  }
};

template <class Pair, bool PreciseGradient = false>
struct RotamerNonbondedStage : StageBase {
  static constexpr int channels = Pair::channels;
  static constexpr size_t entries_idx = 10 + Pair::table_count;

  static int fill(int64_t op, size_t idx, bool cuda_f32) {
    // The fused forward overwrites every pair, including padded entries.
    if (idx != 0 || (Pair::fused && op == 0)) return -1;
    return PreciseGradient && cuda_f32 && op == 1 ? -1 : 0;
  }

  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double reach) {
    check(
        (s.op == 0 || s.op == 1) && s.a.size() == entries_idx + 1 + size_t(s.op)
            && s.out.size() == 1 + size_t(PreciseGradient)
            && std::isfinite(reach) && reach > 0,
        "invalid sparse nonbonded operands");
    dispatch_real_bool(
        require_real(s.a[0]), s.op != 0, [&](auto rtag, auto btag) {
          using Real = decltype(rtag);
          constexpr bool Bwd = decltype(btag)::value;
          using OptGrad =
              OptionalAccumulator<PreciseGradient && Bwd, Ops, D, Real>;
          using GradReal = typename OptGrad::Value;
          auto p = bind_nonbonded_prefix<true, D, Real>(s.a);
          Views<D> in{s.a};
          auto entries = in.template v<int32_t, 2>(entries_idx, {3, -1});
          auto n = entries.size(1);
          TView<Real, 2, D> dtdv;
          if constexpr (Bwd) dtdv = in(entries_idx + 1, {channels, n});
          const TensorRef* bwd_g = Bwd ? &s.out[0] : nullptr;
          require_nonbonded_outputs<true, Real>(
              s.out[0], bwd_g, p.poses, p.atoms, channels, n);
          if constexpr (PreciseGradient) {
            size_t ws = Bwd && std::is_same_v<Real, float>
                            ? rotamer_elec_gradient_bytes(p.atoms)
                            : 0;
            require_workspace(s.out[1], ws);
          }
          auto c = bind_pair_score<Pair, 2, GradReal>(p, in.tail(10));
          c.dispatch_indices = entries;
          s.clear();
          ContextManager ctx;
          OptGrad deriv;
          auto* wptr =
              PreciseGradient ? static_cast<double*>(s.out[1].data) : nullptr;
          auto* gptr = deriv.bind(ctx, bwd_g, wptr);
          auto grad = contiguous_view<Vec<GradReal, 3>, 2, D>(
              gptr, {1, Bwd ? p.atoms : 0});
          if constexpr (Pair::fused) {
            static_assert(channels == 1);
            if constexpr (!Bwd)
              c.output =
                  contiguous_view<Real, 4, D>(s.out[0].data, {1, 1, 1, n});
            auto wg = contiguous_view<Real, 1, D>(dtdv.data(), {Bwd ? n : 0});
            score::ljlk::potentials::
                ljlk_elec_native_forward<Bwd, true, true, Ops, D>(
                    ctx, c, {}, wg, int32_t(p.rots), grad, nullptr);
          } else if constexpr (Bwd) {
            c.dTdV = dtdv;
            c.dV_dcoords = grad;
            Pair::template backward<Ops, D>(ctx, c, p.poses);
          } else {
            c.output = ref_view<Real, 2, D>(s.out[0]);
            c.output_block_pair_energies = true;
            Pair::template rotamers<Ops, D>(ctx, c);
          }
          if constexpr (Bwd) deriv.finish(ctx);
        });
  }
};

// ---------------------------------------------------------------------------
// HBond (whole-pose, base indices, sparse rotamer)
// ---------------------------------------------------------------------------
template <typename Real, bool Sparse = false, bool Precise = false>
struct HBondWorkspace : NeighborWorkspace<Real> {
  using NeighborWorkspace<Real>::storage;
  double *energy = nullptr, *gradient = nullptr;
  HBondWorkspace(
      size_t poses,
      size_t blocks,
      size_t atoms,
      void* data = nullptr,
      bool derivative = false)
      : NeighborWorkspace<Real>(data) {
    auto count = score::common::checked_dispatch_product(
        Sparse ? 1 : poses, atoms, "HB atoms");
    check(count <= INT32_MAX / 9, "HBond flattened layout exceeds int32");
    this->take_neighbors(poses, blocks, !Sparse && blocks > 0);
    if constexpr (!Sparse && std::is_same_v<Real, float>) {
      energy = storage.template take<double>(poses);
      if constexpr (Precise)
        if (derivative) gradient = storage.template take<double>(count * 3);
    }
  }
};

template <
    template <class, class> class Score,
    bool Sparse = false,
    bool Weighted = false,
    bool Precise = false>
struct HBondKernel : KernelBase {
  static constexpr bool has_workspace = true;
  static constexpr uint8_t zero_mask(Device d, DType real) {
    return (d == Device::CUDA && real == DType::F32) ? (Precise ? 0 : 2) : 3;
  }

  template <template <Device> class Ops, Device D, typename Real>
  static void run_impl(const NonbondedCall& c) {
    using I = int32_t;
    using namespace score::hbond::potentials;
    bool has_nb = !Sparse && c.a.size() == 29;
    check(
        has_nb
            || c.a.size() == (Sparse ? 30 + size_t(c.gradient != nullptr) : 28),
        "invalid HBond operands");
    Views<D> in{c.a};
    auto [expected_poses, atoms] = nonbonded_dimensions<Sparse, Real>(in);
    HBondBasesCtxT<TViewBinder<D>::template View> bases{};
    auto d =
        bind_hbond_topology<D>(in, bases, 1, 9, Sparse, 28, expected_poses);
    auto count = Sparse ? atoms
                        : score::common::checked_dispatch_product(
                              d.poses, atoms, "HBond atoms");
    check(
        count <= INT32_MAX / 9 && d.rots <= INT32_MAX,
        "HBond flattened layout exceeds int32");
    auto xyz = contiguous_view<Vec<Real, 3>, 1, D>(c.a[0].data, {count});

    using PairAccum = PrecisePairAccumulator<Precise, Ops, D, Real>;
    using EReal =
        std::conditional_t<Sparse, Real, typename PairAccum::EnergyValue>;
    using GReal =
        std::conditional_t<Sparse, Real, typename PairAccum::GradValue>;
    constexpr int R = Sparse ? 2 : 4, G = Sparse ? 2 : 3, W = Weighted ? 1 : 2;
    HBondCtx<Real, I, D, R, G, W, EReal, GReal> score{};
    bind_polar_score<D>(score, xyz, bases, in, 7, d.poses, d.blocks, d.ports);
    score.block_type_n_interblock_bonds = bases.block_type_n_interblock_bonds;
    bind_hbond_tables<D, Real>(score, in.tail(16), d.type_atoms);

    const TensorRef* nb = has_nb ? &c.a[28] : nullptr;
    if constexpr (Sparse) {
      score.dispatch_indices = in(29, {3, -1});
      auto entries = score.dispatch_indices.size(1);
      if (c.gradient) score.dTdV = in(30, {1, entries});
      require_nonbonded_outputs<true, Real>(
          c.energy, c.gradient, d.poses, count, 1, entries);
    } else {
      require_nonbonded_outputs<false, Real>(
          c.energy, c.gradient, d.poses, atoms, 1, d.blocks, nb);
    }

    using WS = HBondWorkspace<Real, Sparse, Precise>;
    auto nb_blocks = has_nb ? 0 : d.blocks;
    bool deriv = c.gradient != nullptr;
    c.prepare(
        WS(d.poses, nb_blocks, atoms, nullptr, deriv).storage.size_bytes());
    WS work(d.poses, nb_blocks, atoms, c.workspace->data, deriv);
    ContextManager ctx;
    TView<I, 1, D> neighbors{};
    if constexpr (!Sparse)
      neighbors = nonbonded_neighbors<Ops, D>(
          ctx, nb, xyz, bases, work, Real(hbond_neighbor_reach()));

    std::optional<PairAccum> accum;
    if constexpr (!Sparse)
      accum.emplace(ctx, c.energy, c.gradient, work.energy, work.gradient);
    if constexpr (Sparse) {
      score.output = contiguous_view<Real, 2, D>(
          deriv ? nullptr : c.energy.data,
          {1, deriv ? 0 : score.dispatch_indices.size(1)});
    } else {
      score.output = accum->template energy_view<4>({1, d.poses, 1, 1});
      score.dTdV =
          contiguous_view<Real, 4, D>(c.energy.data, {1, d.poses, 1, 1});
    }
    if (deriv) {
      if constexpr (Precise)
        score.dV_dcoords =
            contiguous_view<Vec<GReal, 3>, 2, D>(accum->grad_ptr, {1, count});
      else if constexpr (Weighted)
        score.dV_dcoords = ref_view<Vec<Real, 3>, 1, D>(*c.gradient);
      else
        score.dV_dcoords =
            contiguous_view<Vec<Real, 3>, 2, D>(c.gradient->data, {1, count});
    }
    score.output_block_pair_energies = Sparse;
    score.accumulate_derivs = deriv;
    if constexpr (Sparse) {
      launch_hbond_rotamer<Score<Real, I>, Weighted, Ops, D>(ctx, score);
    } else {
      launch_hbond_pose<Score<Real, I>, Ops, D>(ctx, score, neighbors, !has_nb);
      accum->finish(ctx);
    }
  }

  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k) {
    run_impl<Ops, D, Real>(kernel_call(k));
  }
};

struct HBondBaseIndicesStage : StageBase {
  static int fill(int64_t, size_t, bool) { return 0xff; }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s) {
    using namespace score::hbond::potentials;
    check(
        (s.op == 0 || s.op == 1) && s.a.size() == (s.op ? 19 : 18)
            && s.out.size() == 1 && s.extent >= 0 && s.extent <= INT32_MAX / 3,
        "invalid HBond base-indices operands");
    auto b = bind_hbond_bases<D>(Views<D>{s.a}, s.op == 1);
    b.derived_atom_inds = Views<D>{s.out}(0, {s.extent, 3});
    s.clear();
    ContextManager ctx;
    launch_hbond_bases<Ops, D>(ctx, b);
  }
};

template <template <class, class> class Score>
struct RotamerHBondStage : StageBase {
  static int fill(int64_t, size_t idx, bool) { return idx == 0 ? 0 : -1; }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double) {
    check(
        (s.op == 0 || s.op == 1) && !s.a.empty() && s.out.size() == 2,
        "invalid sparse HBond outputs");
    dispatch_real_bool(
        require_real(s.a[0]), s.op != 0, [&](auto rtag, auto btag) {
          constexpr bool Bwd = decltype(btag)::value;
          HBondKernel<Score, true, Bwd>::
              template run_impl<Ops, D, decltype(rtag)>(stage_call(s, Bwd));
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
struct LKBallWorkspace : NeighborWorkspace<Real> {
  using NeighborWorkspace<Real>::storage;
  using AccumReal = std::conditional_t<Precise, double, Real>;
  Real *waters, *weights;
  AccumReal *water_gradient, *channel_energy, *coordinate_gradient;
  int32_t* lockstep;
  LKBallWorkspace(
      size_t poses,
      size_t blocks,
      size_t atoms,
      bool derivative,
      void* data = nullptr)
      : NeighborWorkspace<Real>(data) {
    this->take_neighbors(poses, blocks, !Sparse && blocks > 0);
    lockstep = storage.template take<int32_t>(Sparse ? 0 : 1);
    auto count = Sparse ? atoms : poses * atoms;
    waters = storage.template take<Real>(count * 4 * 3);
    water_gradient =
        storage.template take<AccumReal>(derivative ? count * 4 * 3 : 0);
    weights = storage.template take<Real>(
        derivative && !Sparse && !Weighted && poses ? 4 : 0);
    // Keep wide energy and coordinate derivatives adjacent for one downcast.
    channel_energy = storage.template take<AccumReal>(
        Weighted && derivative ? (Precise ? poses : 0)
                               : (Weighted || Precise ? poses * 4 : 0));
    coordinate_gradient =
        storage.template take<AccumReal>(Precise && derivative ? count * 3 : 0);
  }
};

template <
    template <class, int> class Score,
    bool Weighted = false,
    bool Sparse = false,
    bool Precise = false>
struct LKBallKernel : KernelBase {
  static constexpr bool has_workspace = true;
  static constexpr size_t base_operands = Sparse ? 37 : (Weighted ? 35 : 34);
  static constexpr uint8_t zero_mask(Device, DType real) {
    bool f32 = real == DType::F32;
    return uint8_t(!Weighted && !(Precise && f32))
           | uint8_t((!(Precise && f32)) << 1);
  }

  template <template <Device> class Ops, Device D, typename Real>
  static void run_impl(const NonbondedCall& c, double reach) {
    using I = int32_t;
    constexpr bool precise = Precise && std::is_same_v<Real, float>;
    static_assert(!Precise || !Sparse);
    using AccumReal = std::conditional_t<precise, double, Real>;
    using namespace score::lk_ball::potentials;
    using Potential = Score<Real, lk_max_n_water>;
    bool has_nb = !Sparse && c.a.size() == base_operands + 1;
    bool water_only = Sparse && c.sctx && c.sctx->op == 2,
         precomp_waters = Sparse && c.sctx && c.sctx->op == 3;
    bool deriv = c.gradient != nullptr;
    size_t exp = Sparse ? ((deriv || precomp_waters) ? 38 : 37) : base_operands;
    check(
        (has_nb || c.a.size() == exp) && std::isfinite(reach) && reach > 0,
        "invalid LK-ball operands");
    Views<D> in{c.a};
    auto [expected_poses, atoms] = nonbonded_dimensions<Sparse, Real>(in);
    WaterGenInputs<Real, I, D> water{};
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
    auto xyz = contiguous_view<Vec<Real, 3>, 1, D>(c.a[0].data, {count});
    auto types = Sparse ? in.template v<I, 1>(34, {rots})
                        : contiguous_view<I, 1, D>(c.a[4].data, {rots});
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
    bind_water_tables<Real>(water, in.tail(9));

    LKBallCtx<Real, I, D, Sparse ? 2 : 4, AccumReal, AccumReal> score{};
    bind_polar_score<D>(score, xyz, water, in, 26, poses, blocks, ports);
    score.pose_stack_inter_residue_connections =
        water.pose_stack_inter_residue_connections;
    score.block_type_n_interblock_bonds =
        in(8, {water.block_type_n_atoms.size(0)});
    auto tb = water.block_type_atom_all_bond_ranges.size(1);
    auto td = water.block_type_tile_n_donH.size(1);
    bind_lk_ball_tables<Real>(score, in.tail(28), tb, td);

    auto dtype = ElemSpec<Real>::dtype;
    auto* ep = static_cast<Real*>(c.energy.data);
    TView<Real, 1, D> user_w = Weighted
                                   ? in.template v<Real, 1>(34, {4})
                                   : contiguous_view<Real, 1, D>(nullptr, {0});
    ContextManager ctx;
    LAUNCH_BOX_128;
    const TensorRef* nb = has_nb ? &c.a[base_operands] : nullptr;
    auto water_view = [&](void* p) {
      return contiguous_view<Vec<Real, 3>, 2, D>(p, {count, lk_max_n_water});
    };
    size_t n_waters = size_t(count) * lk_max_n_water * 3;
    if constexpr (Sparse) {
      water.lockstep_group_for_block = in(35, {poses, blocks});
      score.dispatch_indices = in(36, {3, -1});
      auto entries = score.dispatch_indices.size(1);
      if (water_only) {
        require_shape(c.energy, dtype, {atoms, lk_max_n_water, 3});
        Ops<D>::template forall_independent<launch_t>(
            ctx, n_waters, [=] TMOL_DEVICE_FUNC(int i) {
              ep[i] = std::numeric_limits<Real>::quiet_NaN();
            });
        water_gen_forward<Ops, D, Real, I>(
            ctx, water, water_view(c.energy.data));
        return;
      }
      if (precomp_waters) {
        require_shape(c.a[37], dtype, {atoms, lk_max_n_water, 3});
        require_shape(c.energy, dtype, {4, entries});
        c.sctx->clear();
        score.water_coords = water_view(c.a[37].data);
        score.output_block_pair_energies = true;
        score.output = contiguous_view<Real, 2, D>(c.energy.data, {4, entries});
        lk_ball_rotamer_native<Potential, false, Ops, D>(ctx, score);
        return;
      }
      if (deriv) in.template v<Real, 2>(37, {4, entries});
      require_nonbonded_outputs<true, Real>(
          c.energy, c.gradient, poses, atoms, 4, entries);
    } else {
      require_nonbonded_outputs<false, Real>(
          c.energy, c.gradient, poses, atoms, Weighted ? 1 : 4, blocks, nb);
    }

    using WS = LKBallWorkspace<Real, Weighted, Sparse, precise>;
    auto nb_blocks = has_nb ? 0 : blocks;
    c.prepare(WS(poses, nb_blocks, atoms, deriv).storage.size_bytes());
    WS work(poses, nb_blocks, atoms, deriv, c.workspace->data);
    if constexpr (!Sparse) {
      int64_t ls_shape[2] = {poses, blocks}, ls_strides[2] = {0, 0};
      water.lockstep_group_for_block =
          TView<I, 2, D>(work.lockstep, ls_shape, ls_strides);
    }
    auto waters = water_view(work.waters);
    score.water_coords = waters;

    auto lockstep = work.lockstep;
    auto water_data = work.waters;
    auto* channel_energy = Weighted && deriv && !precise
                               ? static_cast<AccumReal*>(c.energy.data)
                               : work.channel_energy;
    size_t n_energy = Weighted && deriv
                          ? poses
                          : (Weighted || precise ? size_t(4) * poses : 0);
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
    if constexpr (!Sparse)
      neighbors =
          nonbonded_neighbors<Ops, D>(ctx, nb, xyz, water, work, Real(reach));
    water_gen_forward<Ops, D, Real, I>(ctx, water, waters);

    // Weighted gradients accumulate the energy in the backward traversal.
    if constexpr (Sparse) {
      score.output_block_pair_energies = true;
      score.output = contiguous_view<Real, 2, D>(
          deriv ? nullptr : c.energy.data, {4, score.dispatch_indices.size(1)});
      if (!deriv) lk_ball_rotamer_native<Potential, false, Ops, D>(ctx, score);
    } else if (Weighted && deriv) {
      score.output =
          contiguous_view<AccumReal, 4, D>(channel_energy, {1, poses, 1, 1});
    } else {
      score.output = contiguous_view<AccumReal, 4, D>(
          Weighted || precise ? static_cast<void*>(work.channel_energy)
                              : c.energy.data,
          {4, poses, 1, 1});
      lk_ball_pose_native<Potential, false, Ops>(
          ctx, score, neighbors, poses, !has_nb);
      if constexpr (Weighted) {
        auto ch = score.output;
        auto total = ref_view<Real, 1, D>(c.energy);
        Ops<D>::template forall_independent<launch_t>(
            ctx, poses, [=] TMOL_DEVICE_FUNC(int p) {
              Real value = 0;
              for (int k = 0; k < 4; ++k)
                value += user_w[k] * Real(ch[k][p][0][0]);
              total[p] = value;
            });
      }
    }
    if constexpr (precise && !Weighted)
      downcast_buffer<Ops, D, Real>(ctx, work.channel_energy, ep, 4 * poses);
    if (!deriv) return;
    if constexpr (Sparse)
      score.dTdV = contiguous_view<Real, 4, D>(
          c.a[37].data, {4, score.dispatch_indices.size(1), 1, 1});
    else
      score.dTdV =
          lk_ball_weights<D>(Weighted ? user_w.data() : work.weights, poses);
    score.dV_d_water_coords = contiguous_view<Vec<AccumReal, 3>, 2, D>(
        work.water_gradient, {count, lk_max_n_water});
    auto weights = work.weights;
    auto water_grad = work.water_gradient;
    auto* coord_grad = work.coordinate_gradient;
    size_t n_cgrad = precise ? size_t(count) * 3 : 0;
    size_t n_weights = Sparse || Weighted || !poses ? 0 : 4;
    size_t n_bwd = std::max(n_waters, n_weights);
    for (int channel = 0; channel < (Sparse || Weighted ? 1 : 4); ++channel) {
      Ops<D>::template forall_independent<launch_t>(
          ctx, n_bwd, [=] TMOL_DEVICE_FUNC(int i) {
            size_t idx = size_t(i);
            if (idx < n_waters) water_grad[idx] = 0;
            if (idx < n_cgrad) coord_grad[idx] = 0;
            if (idx < n_weights) weights[idx] = Real(i == channel);
          });
      auto* gdst = static_cast<Real*>(c.gradient->data) + channel * count * 3;
      score.dV_d_pose_coords = contiguous_view<Vec<AccumReal, 3>, 1, D>(
          precise ? static_cast<void*>(coord_grad) : static_cast<void*>(gdst),
          {count});
      lk_ball_score_water_backward<Potential, Ops, Weighted>(
          ctx, score, water, neighbors, poses, !has_nb);
      if constexpr (precise && Weighted)
        downcast_energy_and_gradient<Ops, D, Real>(
            ctx, channel_energy, ep, gdst, poses, poses + n_cgrad);
      else if constexpr (precise)
        downcast_buffer<Ops, D, Real>(ctx, coord_grad, gdst, count * 3);
    }
  }

  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k, double reach) {
    run_impl<Ops, D, Real>(kernel_call(k), reach);
  }
};

template <template <class, int> class Score>
struct RotamerLKBallStage : StageBase {
  static int fill(int64_t, size_t idx, bool) { return idx == 0 ? 0 : -1; }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double reach) {
    check(
        (s.op >= 0 && s.op <= 3) && !s.a.empty() && s.out.size() == 2,
        "invalid sparse LK-ball operands");
    dispatch_real(require_real(s.a[0]), [&](auto real) {
      LKBallKernel<Score, false, true>::
          template run_impl<Ops, D, decltype(real)>(
              stage_call(s, s.op == 1), reach);
    });
  }
};

}  // namespace tmol::kernels
