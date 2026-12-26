// Framework-free TensorRef runners for bonded, torsion, Dunbrack, disulfide,
// metal, NA, and constraint kernels.
#pragma once

#include <tuple>
#include <tmol/kernels/registry.hh>
#include <tmol/score/backbone_torsion/potentials/backbone_pair.hh>
#include <tmol/score/backbone_torsion/potentials/backbone_rotamer_kernels.hh>
#include <tmol/score/backbone_torsion/potentials/backbone_torsion_pose_kernels.hh>
#include <tmol/score/cartbonded/potentials/cartbonded_pair.hh>
#include <tmol/score/common/bonded.hh>
#include <tmol/score/common/connection.hh>
#include <tmol/score/constraint/potentials/constraint_topology.hh>
#include <tmol/score/disulfide/potentials/disulfide_pose_kernels.hh>
#include <tmol/score/disulfide/potentials/disulfide_rotamer_kernels.hh>
#include <tmol/score/dunbrack/potentials/dunbrack_pose_kernels.hh>
#include <tmol/score/genbonded/potentials/genbonded_pair.hh>
#include <tmol/score/metal/potentials/metal_coordination_pose_kernels.hh>
#include <tmol/score/metal/potentials/metal_rotamer_kernels.hh>
#include <tmol/score/na_torsion/potentials/na_rotamer_topology.hh>
#include <tmol/score/na_torsion/potentials/na_torsion_native.hh>

namespace tmol::kernels {

// ---------------------------------------------------------------------------
// GenBonded & CartBonded (whole-pose & sparse rotamer)
// ---------------------------------------------------------------------------
// Standalone pose and rotamer kernels put the shared connection table at
// slot 5, followed by term-specific tables. A fused plan shares that first
// table across terms and supplies the same payload at its own offset.
namespace detail {
template <Device D>
auto atom_paths(Views<D> in, int64_t ports) {
  return in.template v<Vec<int32_t, 3>, 3>(
      0, {-1, ports, score::common::MAX_PATHS_FROM_CONN});
}

template <Device D>
auto atom_downstream(Views<D> in, int64_t ports) {
  return in.template v<int32_t, 3>(0, {-1, ports, -1});
}

// Sparse pose scoring uses the same optional mobility mask as whole-pose
// scoring. Packing omits it. Dunbrack has implicit diagonal entries.
template <Device D, typename Real>
struct SparseScoreArgs {
  TView<int32_t, 2, D> movable{}, indices{};
  TView<Real, 2, D> values;

  SparseScoreArgs(
      const StageCtx& s,
      size_t first,
      int channels,
      int64_t entries,
      TView<Vec<int32_t, 2>, 3, D> connections,
      bool diagonal = false,
      bool allow_movable = true) {
    auto tail = Views<D>{s.a}.tail(first);
    size_t const expected = size_t(!diagonal) + size_t(s.op);
    size_t slot = 0;
    if (allow_movable && tail.size() == expected + 1)
      movable = tail(slot++, {connections.size(0), connections.size(1)});
    check(tail.size() == expected + slot, "invalid sparse score operands");
    if (!diagonal) {
      indices = tail(slot++, {3, entries});
      entries = indices.size(1);
    }
    // Forward writes scores. Backward reads upstream weights of the same shape.
    values = s.op ? tail(slot, {channels, entries})
                  : Views<D>{s.out}(0, {channels, entries});
  }
};

template <class Stage, template <Device> class Ops, Device D>
void run_sparse_score(const StageCtx& s, size_t outputs, const char* message) {
  check(
      (s.op == 0 || s.op == 1) && !s.a.empty() && s.out.size() == outputs,
      message);
  dispatch_real_bool(
      require_real(s.a[0]), s.op != 0, [&](auto real, auto backward) {
        Stage::template run_typed<
            Ops,
            D,
            decltype(real),
            decltype(backward)::value>(s);
      });
}
}  // namespace detail

template <Device D, typename Real>
auto bind_genbonded_tables(Views<D> in, TView<Vec<int32_t, 3>, 3, D> paths) {
  using I = int32_t;
  auto types = paths.size(0);
  auto ports = paths.size(1);
  using namespace score::genbonded::potentials;
  auto subgraphs = in.template v<Vec<I, 5>, 1>(0, {-1});
  auto parameters = in.template v<Vec<Real, 5>, 1>(2, {subgraphs.size(0)});
  auto hierarchy = in.template v<Vec<I, GB_MAX_HIER_DEPTH>, 2>(3, {types, -1});
  auto atoms = hierarchy.size(1);
  return GenBondedTables<Real, I, D>{
      paths,
      subgraphs,
      in(1, {types}),
      parameters,
      hierarchy,
      in(4, {types, atoms}),
      in(5, {types, ports, score::common::MAX_PATHS_FROM_CONN + 1}),
      in(6, {types, ports}),
      in(7, {types, atoms}),
      in(8, {types}),
      in(9, {-1}),
      in(10, {-1}),
      in(11, {-1}),
      in(12, {-1})};
}

template <Device D, typename Real>
auto bind_cartbonded_tables(Views<D> in, TView<Vec<int32_t, 3>, 3, D> paths) {
  using I = int32_t;
  auto types = paths.size(0);
  auto atom_ids = in.template v<I, 2>(0, {types, -1});
  auto atoms = atom_ids.size(1);
  auto subgraphs = in.template v<Vec<I, 4>, 1>(10, {-1});
  // Keep validating the count and offset slots in the existing ABI.
  in.template v<Vec<I, 3>, 1>(12, {types});
  in.template v<Vec<I, 3>, 1>(13, {types});
  return score::cartbonded::potentials::CartBondedTables<Real, I, D>{
      paths,
      atom_ids,
      in(1, {types, atoms}),
      in(2, {types, atoms}),
      in(3, {types}),
      in(4, {types, atoms}),
      in(5, {-1}),
      in(6, {-1}),
      in(7, {-1}),
      in(8, {-1}),
      in(9, {-1}),
      subgraphs,
      in(11, {types}),
      in(14, {subgraphs.size(0)})};
}

struct CartBonded {
  static constexpr int channels = 5, tables = 16;
  static constexpr bool wide = true;
  template <Device D, typename Real>
  static auto bind(Views<D> in, int64_t ports) {
    return bind_cartbonded_tables<D, Real>(
        in.tail(1), detail::atom_paths(in, ports));
  }
};

struct GenBonded {
  static constexpr int channels = 1, tables = 14;
  static constexpr bool wide = false;
  template <Device D, typename Real>
  static auto bind(Views<D> in, int64_t ports) {
    return bind_genbonded_tables<D, Real>(
        in.tail(1), detail::atom_paths(in, ports));
  }
};

template <class Term>
struct BondedKernelT : KernelBase {
  static constexpr int channels = Term::channels;
  static constexpr size_t expected = 5 + Term::tables;

  template <
      template <Device> class Ops,
      Device D,
      typename Real,
      typename Tables,
      typename EnergyReal,
      typename GradReal>
  static void launch(
      ContextManager& ctx,
      const WholePoseViews<D, Real>& p,
      const Tables& tables,
      bool deriv,
      TView<EnergyReal, 4, D> e,
      TView<Vec<GradReal, 3>, 2, D> g,
      TView<Real, 1, D> weights = {}) {
    score::common::bonded_pose<false, Ops>(
        ctx,
        p.xyz,
        p.coord_offset,
        p.block_offset,
        p.block_type,
        p.conns,
        tables,
        p.movable,
        false,
        deriv,
        e,
        g,
        weights);
  }

  template <template <Device> class Ops, Device D, typename Real, bool Wide>
  static void run_pose(const KernelCtx& k) {
    using Accum = std::conditional_t<Wide, double, Real>;
    auto p = bind_whole_pose<D, Real>(k, expected, channels, false, true);
    Views<D> in{k.a};
    auto tables = Term::template bind<D, Real>(in.tail(5), p.ports);
    size_t nenergy = size_t(channels) * p.poses, total = 0;
    if constexpr (Wide) {
      total = PreciseWholePoseKernel<BondedKernelT<Term>, channels>::values(
          p.poses, p.atoms, k.gradient != nullptr);
      k.prepare(total * sizeof(double));
    } else {
      k.prepare(0);
    }
    void* eptr = Wide ? k.workspace->data : k.energy.data;
    void* gptr = !k.gradient ? nullptr
                 : Wide ? static_cast<void*>(
                              static_cast<double*>(k.workspace->data) + nenergy)
                        : k.gradient->data;
    auto e = contiguous_view<Accum, 4, D>(eptr, {channels, p.poses, 1, 1});
    auto g = contiguous_view<Vec<Accum, 3>, 2, D>(
        gptr, {channels, k.gradient ? p.poses * p.atoms : 0});
    ContextManager ctx;
    launch<Ops>(ctx, p, tables, k.gradient != nullptr, e, g);
    if constexpr (Wide)
      downcast_energy_and_gradient<Ops, D, Real>(
          ctx,
          static_cast<const double*>(k.workspace->data),
          static_cast<Real*>(k.energy.data),
          k.gradient ? static_cast<Real*>(k.gradient->data) : nullptr,
          nenergy,
          total);
  }

  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k) {
    run_pose<Ops, D, Real, false>(k);
  }
};
using GenBondedKernel = BondedKernelT<GenBonded>;
using CartBondedKernel = BondedKernelT<CartBonded>;
template <class Term>
using PreciseBondedKernel =
    PreciseWholePoseKernel<BondedKernelT<Term>, Term::channels>;

template <class Term>
struct RotamerBondedStage : StageBase {
  static constexpr int channels = BondedKernelT<Term>::channels;
  static constexpr size_t types_slot = BondedKernelT<Term>::expected;
  static constexpr size_t owner_slot = types_slot + 1;

  template <template <Device> class Ops, Device D, typename Real, bool Bwd>
  static void run_typed(const StageCtx& s) {
    using I = int32_t;
    Views<D> in{s.a}, out{s.out};
    auto xyz = in.template v<Vec<Real, 3>, 1>(0, {-1});
    auto offsets = in.template v<I, 1>(1, {-1});
    auto atoms = xyz.size(0), rots = offsets.size(0);
    auto blocks = in.template v<I, 1>(2, {rots});
    auto poses = in.template v<I, 1>(3, {rots});
    auto types = in.template v<I, 1>(types_slot, {rots});
    auto connections = in.template v<Vec<I, 2>, 3>(4, {-1, -1, -1});
    auto owners = in.template v<I, 1>(owner_slot, {-1});
    detail::SparseScoreArgs<D, Real> args(
        s, owner_slot + 1, channels, owners.size(0), connections);
    TView<Vec<Real, 3>, 2, D> grad;
    if constexpr (Bwd) {
      auto dst = out.template v<Vec<Real, 3>, 1>(0, {atoms});
      int64_t shape[] = {channels, atoms}, strides[] = {0, 1};
      grad = {dst.data(), shape, strides};
    }
    auto tables = Term::template bind<D, Real>(in.tail(5), connections.size(2));
    s.clear();
    ContextManager ctx;
    score::common::bonded_rotamer<Bwd, Ops>(
        ctx,
        xyz,
        offsets,
        blocks,
        poses,
        types,
        connections,
        tables,
        owners,
        args.indices,
        args.values,
        grad,
        true,
        Bwd,
        args.movable);
  }

  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double) {
    detail::run_sparse_score<RotamerBondedStage, Ops, D>(
        s, 1, "invalid sparse bonded operands");
  }
};

// ---------------------------------------------------------------------------
// Backbone Torsion (whole-pose & sparse rotamer)
// ---------------------------------------------------------------------------
template <Device D, typename Real>
auto bind_backbone_tables(Views<D> in, TView<int32_t, 3, D> downstream) {
  using I = int32_t;
  auto types = downstream.size(0);
  auto rama = in.template v<Real, 3>(6, {-1, -1, -1});
  auto omega = in.template v<Real, 4>(8, {-1, 2, -1, -1});
  return score::backbone_torsion::potentials::BackboneTables<Real, I, D>{
      downstream,
      in(0, {types, 2}),
      in(1, {types, 2}),
      in(2, {types}),
      in(3, {types}),
      in(4, {types}),
      in(5, {types, 12}),
      rama,
      in(7, {rama.size(0)}),
      omega,
      in(9, {omega.size(0)})};
}

template <typename Real>
struct BackboneWorkspace {
  PackedWorkspace storage;
  double *energy = nullptr, *gradient = nullptr;
  BackboneWorkspace(size_t poses, size_t gradient_values, void* data = nullptr)
      : storage(data) {
    if constexpr (std::is_same_v<Real, float>) {
      energy = storage.take<double>(2 * poses);
      gradient = storage.take<double>(gradient_values);
    }
  }
};

inline size_t backbone_gradient_values(size_t atoms, bool sparse = false) {
  return score::common::checked_dispatch_product(
      atoms, sparse ? 3 : 6, "backbone gradient values");
}

template <bool PreciseGradient = false>
struct BackboneTorsionKernelT : KernelBase {
  static constexpr bool has_workspace = true;
  static constexpr uint8_t zero_mask(Device d, DType real) {
    return (d == Device::CUDA && real == DType::F32) ? (PreciseGradient ? 0 : 2)
                                                     : 3;
  }

  template <
      template <Device> class Ops,
      Device D,
      typename Real,
      typename Tables,
      typename EnergyReal,
      typename GradReal>
  static void launch(
      ContextManager& ctx,
      const WholePoseViews<D, Real>& p,
      const Tables& tables,
      bool deriv,
      TView<EnergyReal, 4, D> e,
      TView<Vec<GradReal, 3>, 2, D> g,
      TView<Real, 1, D> weights = {}) {
    score::backbone_torsion::potentials::backbone_torsion_pose<false, Ops>(
        ctx,
        p.xyz,
        p.coord_offset,
        p.block_offset,
        p.block_type,
        p.conns,
        tables,
        p.movable,
        false,
        deriv,
        e,
        g,
        weights);
  }

  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k) {
    auto p = bind_whole_pose<D, Real>(k, 16, 2, false, true);
    Views<D> in{k.a};
    auto tables = bind_backbone_tables<D, Real>(
        in.tail(6), detail::atom_downstream(in.tail(5), p.ports));
    bool deriv = k.gradient != nullptr;
    size_t gvals = PreciseGradient && deriv && std::is_same_v<Real, float>
                       ? backbone_gradient_values(p.poses * p.atoms)
                       : 0;
    BackboneWorkspace<Real> sizing(p.poses, gvals);
    k.prepare(sizing.storage.size_bytes());

    BackboneWorkspace<Real> work(p.poses, gvals, k.workspace->data);
    ContextManager ctx;
    PrecisePairAccumulator<PreciseGradient, Ops, D, Real> accum(
        ctx, k.energy, k.gradient, work.energy, work.gradient);
    using GradReal = typename decltype(accum)::GradValue;
    auto e = accum.template energy_view<4>({2, p.poses, 1, 1});
    auto g = contiguous_view<Vec<GradReal, 3>, 2, D>(
        accum.grad_ptr, {2, deriv ? p.poses * p.atoms : 0});
    launch<Ops>(ctx, p, tables, deriv, e, g);
    accum.finish(ctx);
  }
};
using BackboneTorsionKernel = BackboneTorsionKernelT<false>;
using BackboneTorsionPreciseKernel = BackboneTorsionKernelT<true>;

template <bool PreciseGradient = false>
struct RotamerBackboneTorsionStageT : StageBase {
  static int fill(int64_t op, size_t idx, bool cuda_f32) {
    return (idx == 0 && !(PreciseGradient && cuda_f32 && op == 1)) ? 0 : -1;
  }

  template <template <Device> class Ops, Device D, typename Real, bool Bwd>
  static void run_typed(const StageCtx& s) {
    using I = int32_t;
    Views<D> in{s.a}, out{s.out};
    auto xyz = in.template v<Vec<Real, 3>, 1>(0, {-1});
    auto a1 = in.template v<I, 1>(1, {-1});
    auto atoms = xyz.size(0), rots = a1.size(0);
    auto a2 = in.template v<I, 2>(2, {-1, -1});
    auto p = a2.size(0), b = a2.size(1);
    auto a3 = in.template v<I, 2>(3, {p, b});
    auto a4 = in.template v<Vec<I, 2>, 3>(4, {p, b, -1});
    auto tables = bind_backbone_tables<D, Real>(
        in.tail(6), detail::atom_downstream(in.tail(5), a4.size(2)));
    auto a16 = in.template v<I, 1>(16, {rots});
    auto a17 = in.template v<I, 1>(17, {rots});
    auto a18 = in.template v<I, 2>(18, {p, b});
    detail::SparseScoreArgs<D, Real> args(s, 19, 2, -1, a4);
    if constexpr (Bwd) out.template v<Vec<Real, 3>, 1>(0, {atoms});
    if constexpr (PreciseGradient) {
      auto vals = Bwd && std::is_same_v<Real, float>
                      ? backbone_gradient_values(atoms, true)
                      : 0;
      require_workspace(
          s.out[1], BackboneWorkspace<float>(0, vals).storage.size_bytes());
    }
    s.clear();
    ContextManager mgr;
    OptionalAccumulator<PreciseGradient && Bwd, Ops, D, Real> deriv;
    using GradReal = typename decltype(deriv)::Value;
    auto* gptr = Bwd ? deriv.bind(
                           mgr,
                           &s.out[0],
                           PreciseGradient ? static_cast<double*>(s.out[1].data)
                                           : nullptr)
                     : nullptr;
    int64_t gs[] = {2, Bwd ? atoms : 0}, st[] = {0, 1};
    TView<Vec<GradReal, 3>, 2, D> g(
        Bwd ? static_cast<Vec<GradReal, 3>*>(gptr) : nullptr, gs, st);
    score::backbone_torsion::potentials::
        backbone_rotamer_score_native<Bwd, Ops>(
            mgr,
            xyz,
            a1,
            a2,
            a3,
            a16,
            a17,
            a4,
            tables,
            args.indices,
            args.values,
            g,
            args.values,
            true,
            Bwd,
            a18,
            args.movable);
    deriv.finish(mgr);
  }

  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double) {
    detail::run_sparse_score<RotamerBackboneTorsionStageT, Ops, D>(
        s, 1 + size_t(PreciseGradient), "invalid sparse backbone operands");
  }
};

// ---------------------------------------------------------------------------
// Dunbrack (whole-pose & sparse rotamer)
// ---------------------------------------------------------------------------
template <typename Real>
struct DunbrackScratch {
  using I = int32_t;
  using Derivative = tmol::portable::Mat<Real, 4, 3>;
  Vec<I, 4>* atoms;
  Real* values;
  Derivative *dihedral_derivatives, *term_derivatives;

  template <size_t Alignment>
  void bind(
      Workspace<Alignment>& storage,
      size_t rots,
      size_t dihedrals,
      bool derivatives) {
    auto const n = score::common::checked_count_product(
        rots, dihedrals, "Dunbrack dihedrals");
    atoms = storage.template take<Vec<I, 4>>(n);
    values = storage.template take<Real>(n);
    dihedral_derivatives =
        storage.template take<Derivative>(derivatives ? n : 0);
    term_derivatives =
        storage.template take<Derivative>(derivatives ? rots * 3 : 0);
  }
};

template <typename Real>
struct DunbrackWorkspace : DunbrackScratch<Real> {
  PackedWorkspace storage;
  double *energy = nullptr, *gradient_accumulation = nullptr;

  DunbrackWorkspace(
      size_t rots,
      size_t dihedrals,
      bool derivatives,
      void* data = nullptr,
      size_t poses = 0,
      size_t gradient_values = 0)
      : storage(data) {
    this->bind(storage, rots, dihedrals, derivatives);
    if constexpr (std::is_same_v<Real, float>) {
      energy = storage.take<double>(3 * poses);
      gradient_accumulation = storage.take<double>(gradient_values);
    }
  }
};

template <Device D, typename Real, typename Index = int32_t>
auto bind_dunbrack_tables(Views<D> in, TView<int32_t, 3, D> downstream) {
  using I = int32_t;
  using UAID = tmol::UnresolvedAtomID<I>;
  auto types = downstream.size(0);
  auto probability = in.template v<Real, 3>(0, {-1, -1, -1});
  auto n_probability = probability.size(0);
  auto mean = in.template v<Real, 3>(3, {-1, -1, -1});
  auto n_mean = mean.size(0);
  auto backbone_start = in.template v<Vec<Real, 2>, 1>(7, {-1});
  auto n_backbone_start = backbone_start.size(0);
  auto semirotamer = in.template v<Real, 4>(12, {-1, -1, -1, -1});
  auto n_semirotamer = semirotamer.size(0);
  auto semirotamer_start = in.template v<Vec<Real, 3>, 1>(15, {-1});
  auto n_semirotamer_start = semirotamer_start.size(0);
  auto dihedral_atoms = in.template v<UAID, 3>(19, {types, -1, 4});
  return std::make_tuple(
      downstream,
      probability,
      in.template v<Vec<Index, 2>, 1>(1, {n_probability}),
      in.template v<Vec<Index, 2>, 1>(2, {n_probability}),
      mean,
      in.template v<Real, 3>(4, {n_mean, mean.size(1), mean.size(2)}),
      in.template v<Vec<Index, 2>, 1>(5, {n_mean}),
      in.template v<Vec<Index, 2>, 1>(6, {n_mean}),
      backbone_start,
      in.template v<Vec<Real, 2>, 1>(8, {n_backbone_start}),
      in.template v<Vec<Real, 2>, 1>(9, {n_backbone_start}),
      in.template v<I, 1>(10, {-1}),
      in.template v<I, 1>(11, {-1}),
      semirotamer,
      in.template v<Vec<Index, 3>, 1>(13, {n_semirotamer}),
      in.template v<Vec<Index, 3>, 1>(14, {n_semirotamer}),
      semirotamer_start,
      in.template v<Vec<Real, 3>, 1>(16, {n_semirotamer_start}),
      in.template v<Vec<Real, 3>, 1>(17, {n_semirotamer_start}),
      in.template v<I, 1>(18, {types}),
      dihedral_atoms,
      in.template v<I, 1>(20, {types}),
      in.template v<I, 1>(21, {types}),
      in.template v<I, 1>(22, {types}),
      in.template v<I, 1>(23, {types}),
      in.template v<I, 1>(24, {types}),
      in.template v<I, 1>(25, {types}),
      in.template v<I, 1>(26, {types}),
      in.template v<I, 1>(27, {types}),
      in.template v<I, 1>(28, {types}),
      in.template v<I, 1>(29, {types}));
}

template <bool PreciseGradient = false>
struct DunbrackKernelT : KernelBase {
  static constexpr bool has_workspace = true;
  static constexpr uint8_t zero_mask(Device d, DType real) {
    return (d == Device::CUDA && real == DType::F32) ? (PreciseGradient ? 0 : 2)
                                                     : 3;
  }

  static size_t gradient_values(size_t atoms) {
    return score::common::checked_dispatch_product(
        atoms, 9, "Dunbrack gradient values");
  }

  template <
      template <Device> class Ops,
      Device D,
      typename Real,
      typename Tables,
      typename EnergyReal,
      typename GradReal>
  static void launch(
      ContextManager& ctx,
      const WholePoseViews<D, Real>& p,
      const Tables& tables,
      bool deriv,
      TView<EnergyReal, 4, D> e,
      TView<Vec<GradReal, 3>, 2, D> g,
      const DunbrackScratch<Real>& work,
      TView<Real, 1, D> weights = {}) {
    using I = int32_t;
    std::apply(
        [&](auto... t) {
          score::dunbrack::potentials::
              dunbrack_pose<false, Ops, D, Real, I, I, 4, EnergyReal, GradReal>(
                  ctx,
                  p.xyz,
                  p.coord_offset,
                  p.block_offset,
                  p.block_type,
                  p.conns,
                  t...,
                  p.movable,
                  false,
                  deriv,
                  e,
                  g,
                  work,
                  {},
                  {},
                  {},
                  {},
                  weights);
        },
        tables);
  }

  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k) {
    auto p = bind_whole_pose<D, Real>(k, 36, 3, false, true);
    Views<D> in{k.a};
    auto tables = bind_dunbrack_tables<D, Real>(
        in.tail(6), detail::atom_downstream(in.tail(5), p.ports));
    auto rots = p.coord_offset.size(0),
         dihedrals = std::get<20>(tables).size(1);
    bool deriv = k.gradient != nullptr;
    size_t gvals = PreciseGradient && deriv && std::is_same_v<Real, float>
                       ? gradient_values(p.poses * p.atoms)
                       : 0;
    DunbrackWorkspace<Real> sizing(
        rots, dihedrals, deriv, nullptr, p.poses, gvals);
    k.prepare(sizing.storage.size_bytes());

    DunbrackWorkspace<Real> work(
        rots, dihedrals, deriv, k.workspace->data, p.poses, gvals);
    ContextManager ctx;
    PrecisePairAccumulator<PreciseGradient, Ops, D, Real> accum(
        ctx, k.energy, k.gradient, work.energy, work.gradient_accumulation);
    using GradReal = typename decltype(accum)::GradValue;
    launch<Ops>(
        ctx,
        p,
        tables,
        deriv,
        accum.template energy_view<4>({3, p.poses, 1, 1}),
        contiguous_view<Vec<GradReal, 3>, 2, D>(
            accum.grad_ptr, {3, deriv ? p.poses * p.atoms : 0}),
        work);
    accum.finish(ctx);
  }
};
using DunbrackKernel = DunbrackKernelT<false>;
using DunbrackPreciseKernel = DunbrackKernelT<true>;

template <bool PreciseGradient = false>
struct RotamerDunbrackStageT : StageBase {
  static int fill(int64_t op, size_t idx, bool cuda_f32) {
    return (idx == 1 || (PreciseGradient && cuda_f32 && op == 1 && idx == 0))
               ? -1
               : 0;
  }

  template <template <Device> class Ops, Device D, typename Real, bool Bwd>
  static void run_typed(const StageCtx& s) {
    using I = int32_t;
    Views<D> in{s.a}, out{s.out};
    auto xyz = in.template v<Vec<Real, 3>, 1>(0, {-1});
    auto off = in.template v<I, 1>(1, {-1});
    auto atoms = xyz.size(0), rots = off.size(0);
    auto a2 = in.template v<I, 2>(2, {-1, -1});
    auto poses = a2.size(0), blocks = a2.size(1);
    auto a3 = in.template v<I, 2>(3, {poses, blocks});
    auto a4 = in.template v<Vec<I, 2>, 3>(4, {poses, blocks, -1});
    auto tables = bind_dunbrack_tables<D, Real>(
        in.tail(6), detail::atom_downstream(in.tail(5), a4.size(2)));
    auto o0 = in.template v<I, 1>(36, {rots});
    auto o1 = in.template v<I, 1>(37, {rots});
    auto o2 = in.template v<I, 1>(38, {rots});
    auto dihedrals = std::get<20>(tables).size(1);
    detail::SparseScoreArgs<D, Real> args(s, 39, 3, rots, a4, true);
    if constexpr (Bwd) out.template v<Vec<Real, 3>, 2>(0, {3, atoms});
    auto assign = out.template v<I, 2>(2, {3, Bwd ? 0 : rots});
    size_t gvals = PreciseGradient && Bwd && std::is_same_v<Real, float>
                       ? DunbrackKernel::gradient_values(atoms)
                       : 0;
    DunbrackWorkspace<Real> sizing(rots, dihedrals, Bwd, nullptr, 0, gvals);
    require_workspace(s.out[1], sizing.storage.size_bytes());
    s.clear();

    DunbrackWorkspace<Real> work(rots, dihedrals, Bwd, s.out[1].data, 0, gvals);
    ContextManager ctx;
    OptionalAccumulator<PreciseGradient, Ops, D, Real> deriv;
    using GradReal = typename decltype(deriv)::Value;
    auto* gptr =
        Bwd ? deriv.bind(ctx, &s.out[0], work.gradient_accumulation) : nullptr;
    std::apply(
        [&](auto... t) {
          score::dunbrack::potentials::
              dunbrack_pose<Bwd, Ops, D, Real, I, I, 2>(
                  ctx,
                  xyz,
                  off,
                  a2,
                  a3,
                  a4,
                  t...,
                  args.movable,
                  true,
                  Bwd,
                  args.values,
                  contiguous_view<Vec<GradReal, 3>, 2, D>(
                      gptr, {3, Bwd ? atoms : 0}),
                  work,
                  o0,
                  o1,
                  o2,
                  assign);
        },
        tables);
    deriv.finish(ctx);
  }

  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s) {
    detail::run_sparse_score<RotamerDunbrackStageT, Ops, D>(
        s, 3, "invalid sparse Dunbrack operands");
  }
};

// ---------------------------------------------------------------------------
// Disulfide & Metal Coordination (whole-pose, rotamer topology, sparse rotamer)
// ---------------------------------------------------------------------------
template <Device D, typename Real>
auto bind_disulfide_plan_tables(Views<D> in, TView<int32_t, 3, D> downstream) {
  using Params = score::disulfide::potentials::DisulfideGlobalParams<Real>;
  auto types = downstream.size(0);
  auto ports = downstream.size(1);
  check(downstream.size(2) >= 3, "disulfide requires three downstream atoms");
  auto has_d = in.template v<bool, 2>(0, {types, ports});
  auto params = in.template v<Params, 1>(1, {types});
  return std::make_tuple(has_d, downstream, params);
}

template <Device D, typename Real>
auto bind_disulfide_tables(Views<D> in, int64_t ports) {
  using I = int32_t;
  using Params = score::disulfide::potentials::DisulfideGlobalParams<Real>;
  auto has_d = in.template v<bool, 2>(0, {-1, ports});
  auto types = has_d.size(0);
  auto down = in.template v<I, 3>(1, {types, ports, -1});
  check(down.size(2) >= 3, "disulfide requires three downstream atoms");
  auto params = in.template v<Params, 1>(2, {types});
  return std::make_tuple(has_d, down, params);
}

template <Device D, typename Real>
auto bind_metal_tables(Views<D> in, int64_t ports) {
  using I = int32_t;
  using Site = score::metal::potentials::MetalSiteParams<Real>;
  using Fan = score::metal::potentials::MetalFanParams<Real>;
  using Bridge = score::metal::potentials::MetalBridgeParams<Real>;
  auto t5 = in.template v<I, 2>(0, {-1, ports});
  auto types = t5.size(0);
  auto t6 = in.template v<I, 2>(1, {types, ports});
  auto t7 = in.template v<I, 2>(2, {types, ports});
  auto t8 = in.template v<I, 2>(3, {types, ports});
  auto t9 = in.template v<Site, 3>(4, {types, ports, -1});
  auto keys = t9.size(2);
  auto t10 = in.template v<Vec<I, 2>, 2>(5, {types, -1});
  auto t11 = in.template v<Fan, 2>(6, {types, t10.size(1)});
  auto t12 = in.template v<I, 3>(7, {types, ports, -1});
  auto t13 = in.template v<Real, 3>(8, {types, ports, t12.size(2)});
  auto t14 = in.template v<Bridge, 1>(9, {keys});
  return std::make_tuple(t5, t6, t7, t8, t9, t10, t11, t12, t13, t14);
}

// All connection terms use the same pose and sparse layouts. The term
// supplies the table binder, topology operands and chemical scoring calls.
template <Device D, typename Real>
struct ConnPrefix {
  using I = int32_t;
  TView<Vec<Real, 3>, 1, D> xyz;
  TView<I, 1, D> coord_off, block_ind, pose_ind, type_ind;
  TView<I, 2, D> rot_off, first_type, rot_counts;
  TView<Vec<I, 2>, 3, D> conns;
  TView<I, 2, D> movable{};
};

struct Disulfide {
  static constexpr size_t tables = 3, identities = 2;
  static constexpr bool always_gradient = true, movable = true;

  template <Device D, typename Real>
  static auto bind(Views<D> in, int64_t ports) {
    return bind_disulfide_tables<D, Real>(in, ports);
  }

  template <
      bool Bwd,
      template <Device> class Ops,
      Device D,
      typename Real,
      class... Args>
  static void pose(
      const WholePoseViews<D, Real>& p,
      ContextManager& ctx,
      bool pair,
      bool deriv,
      TView<Real, 4, D> e,
      TView<Vec<Real, 3>, 2, D> g,
      Args... t) {
    score::disulfide::potentials::disulfide_pose<Bwd, Ops, D, Real, int32_t>(
        ctx,
        p.xyz,
        p.coord_offset,
        p.block_offset,
        p.block_type,
        p.conns,
        t...,
        pair,
        e,
        g,
        deriv,
        p.movable);
  }

  template <
      template <Device> class Ops,
      Device D,
      typename Real,
      typename EnergyReal,
      typename GradReal,
      class Tables>
  static void launch_plan(
      ContextManager& ctx,
      const WholePoseViews<D, Real>& p,
      const Tables& tables,
      bool deriv,
      TView<EnergyReal, 4, D> e,
      TView<Vec<GradReal, 3>, 2, D> g,
      TView<Real, 1, D> weights) {
    std::apply(
        [&](auto... t) {
          score::disulfide::potentials::disulfide_pose<
              false,
              Ops,
              D,
              Real,
              int32_t,
              EnergyReal,
              GradReal>(
              ctx,
              p.xyz,
              p.coord_offset,
              p.block_offset,
              p.block_type,
              p.conns,
              t...,
              false,
              e,
              g,
              deriv,
              p.movable,
              weights);
        },
        tables);
  }

  template <
      bool Fill,
      template <Device> class Ops,
      Device D,
      typename Real,
      class Tables,
      class... Outputs>
  static void topology(
      ContextManager& ctx,
      const ConnPrefix<D, Real>& c,
      const Tables& t,
      Outputs... out) {
    using namespace score::disulfide::potentials;
    auto args = std::make_tuple(
        c.block_ind,
        c.pose_ind,
        c.type_ind,
        c.rot_counts,
        c.conns,
        std::get<0>(t));
    std::apply(
        [&](auto... a) {
          if constexpr (Fill)
            disulfide_rotamer_fill_native<Ops, D, Real, int32_t>(
                ctx, c.rot_off, a..., out...);
          else
            disulfide_rotamer_count_native<Ops, D, Real, int32_t>(
                ctx, a..., out...);
        },
        args);
  }

  template <
      bool Bwd,
      template <Device> class Ops,
      Device D,
      typename Real,
      class Tables>
  static void rotamer(
      ContextManager& ctx,
      const ConnPrefix<D, Real>& c,
      const Tables& t,
      TView<int32_t, 2, D> idx,
      TView<int32_t, 2, D> meta,
      bool,
      bool,
      TView<Real, 2, D> e,
      TView<Vec<Real, 3>, 2, D> g,
      TView<Real, 2, D> weights) {
    std::apply(
        [&](auto... a) {
          score::disulfide::potentials::
              disulfide_rotamer_score_native<Bwd, Ops, D, Real, int32_t>(
                  ctx,
                  c.xyz,
                  c.coord_off,
                  c.type_ind,
                  a...,
                  idx,
                  meta,
                  e,
                  g,
                  weights,
                  c.block_ind,
                  c.movable);
        },
        t);
  }
};

struct MetalCoordination {
  static constexpr size_t tables = 10, identities = 3;
  static constexpr bool always_gradient = false, movable = true;

  template <Device D, typename Real>
  static auto bind(Views<D> in, int64_t ports) {
    return bind_metal_tables<D, Real>(in, ports);
  }

  template <
      bool Bwd,
      template <Device> class Ops,
      Device D,
      typename Real,
      class... Args>
  static void pose(
      const WholePoseViews<D, Real>& p,
      ContextManager& ctx,
      bool pair,
      bool deriv,
      TView<Real, 4, D> e,
      TView<Vec<Real, 3>, 2, D> g,
      Args... t) {
    score::metal::potentials::
        metal_coordination_pose<Bwd, Ops, D, Real, int32_t>(
            ctx,
            p.xyz,
            p.coord_offset,
            p.block_offset,
            p.block_type,
            p.conns,
            t...,
            p.movable,
            pair,
            deriv,
            e,
            g);
  }

  template <
      template <Device> class Ops,
      Device D,
      typename Real,
      typename EnergyReal,
      typename GradReal,
      class Tables>
  static void launch_plan(
      ContextManager& ctx,
      const WholePoseViews<D, Real>& p,
      const Tables& tables,
      bool deriv,
      TView<EnergyReal, 4, D> e,
      TView<Vec<GradReal, 3>, 2, D> g,
      TView<Real, 1, D> weights) {
    std::apply(
        [&](auto... t) {
          score::metal::potentials::metal_coordination_pose<
              false,
              Ops,
              D,
              Real,
              int32_t,
              EnergyReal,
              GradReal>(
              ctx,
              p.xyz,
              p.coord_offset,
              p.block_offset,
              p.block_type,
              p.conns,
              t...,
              p.movable,
              false,
              deriv,
              e,
              g,
              weights);
        },
        tables);
  }

  template <
      bool Fill,
      template <Device> class Ops,
      Device D,
      typename Real,
      class Tables,
      class... Outputs>
  static void topology(
      ContextManager& ctx,
      const ConnPrefix<D, Real>& c,
      const Tables& t,
      Outputs... out) {
    using namespace score::metal::potentials;
    auto args = std::make_tuple(
        c.first_type,
        c.block_ind,
        c.pose_ind,
        c.type_ind,
        c.rot_counts,
        c.conns,
        std::get<0>(t),
        std::get<1>(t),
        std::get<2>(t),
        std::get<3>(t),
        std::get<4>(t),
        std::get<5>(t),
        std::get<7>(t),
        std::get<8>(t));
    std::apply(
        [&](auto... a) {
          if constexpr (Fill)
            metal_rotamer_fill_native<Ops, D, Real, int32_t>(
                ctx, c.rot_off, a..., out...);
          else
            metal_rotamer_count_native<Ops, D, Real, int32_t>(
                ctx, a..., out...);
        },
        args);
  }

  template <
      bool Bwd,
      template <Device> class Ops,
      Device D,
      typename Real,
      class Tables>
  static void rotamer(
      ContextManager& ctx,
      const ConnPrefix<D, Real>& c,
      const Tables& t,
      TView<int32_t, 2, D> idx,
      TView<int32_t, 2, D> meta,
      bool deriv,
      bool pair,
      TView<Real, 2, D> e,
      TView<Vec<Real, 3>, 2, D> g,
      TView<Real, 2, D> weights) {
    std::apply(
        [&](auto... a) {
          score::metal::potentials::
              metal_rotamer_score_native<Bwd, Ops, D, Real, int32_t>(
                  ctx,
                  c.xyz,
                  c.coord_off,
                  c.first_type,
                  c.block_ind,
                  c.pose_ind,
                  c.type_ind,
                  c.conns,
                  a...,
                  idx,
                  meta,
                  deriv,
                  pair,
                  e,
                  g,
                  weights,
                  c.movable);
        },
        t);
  }
};

template <class Term>
struct ConnectionKernel : KernelBase {
  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k) {
    auto p = bind_whole_pose<D, Real>(
        k, 5 + Term::tables, 1, Term::always_gradient, Term::movable);
    auto tables = Term::template bind<D, Real>(Views<D>{k.a}.tail(5), p.ports);
    k.prepare();
    ContextManager ctx;
    auto e = contiguous_view<Real, 4, D>(k.energy.data, {1, p.poses, 1, 1});
    auto g = contiguous_view<Vec<Real, 3>, 2, D>(
        k.gradient ? k.gradient->data : nullptr,
        {1, k.gradient ? p.poses * p.atoms : 0});
    std::apply(
        [&](auto... t) {
          Term::template pose<false, Ops>(
              p, ctx, false, k.gradient != nullptr, e, g, t...);
        },
        tables);
  }
};

template <class Term, Device D, typename Real>
auto bind_conn_prefix(Views<D> in) {
  using I = int32_t;
  constexpr size_t blk = 5 + Term::tables;
  auto xyz = in.template v<Vec<Real, 3>, 1>(0, {-1});
  auto off = in.template v<I, 1>(1, {-1});
  auto rots = off.size(0);
  auto rot_off = in.template v<I, 2>(2, {-1, -1});
  auto poses = rot_off.size(0), blocks = rot_off.size(1);
  return ConnPrefix<D, Real>{
      xyz,
      off,
      in.template v<I, 1>(blk, {rots}),
      in.template v<I, 1>(blk + 1, {rots}),
      in.template v<I, 1>(blk + 2, {rots}),
      rot_off,
      in.template v<I, 2>(3, {poses, blocks}),
      in.template v<I, 2>(blk + 3, {poses, blocks}),
      in.template v<Vec<I, 2>, 3>(4, {poses, blocks, -1})};
}

template <class Term>
struct ConnectionTopologyStage : StageBase {
  static constexpr size_t extra = 9 + Term::tables;
  template <template <Device> class Ops, Device D, typename Real>
  static void run_typed(const StageCtx& s) {
    using I = int32_t;
    Views<D> in{s.a}, out{s.out};
    auto c = bind_conn_prefix<Term, D, Real>(in);
    auto t = Term::template bind<D, Real>(in.tail(5), c.conns.size(2));
    auto lock = in.template v<I, 2>(
        s.a.size() - 1, {c.rot_off.size(0), c.rot_off.size(1)});
    auto rots = c.coord_off.size(0);
    ContextManager mgr;
    if (s.op) {
      auto counts = in.template v<int64_t, 1>(extra, {rots});
      auto offsets = in.template v<int64_t, 1>(extra + 1, {rots});
      auto indices = out.template v<I, 2>(0, {3, -1});
      auto meta = out.template v<I, 2>(1, {Term::identities, indices.size(1)});
      check(
          s.extent >= 0 && s.extent <= INT32_MAX
              && s.width
                     == score::common::checked_dispatch_product(
                         rots, s.extent, "connection dispatch"),
          "invalid connection dispatch extent");
      s.clear();
      Term::template topology<true, Ops>(
          mgr, c, t, counts, offsets, indices, meta, s.extent, s.width, lock);
    } else {
      auto counts = out.template v<int64_t, 1>(0, {rots});
      s.clear();
      Term::template topology<false, Ops>(mgr, c, t, counts, lock);
    }
  }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s) {
    check(
        (s.op == 0 || s.op == 1) && s.a.size() == extra + 2 * size_t(s.op) + 1
            && s.out.size() == (s.op ? 2 : 1),
        "invalid connection candidate operands");
    dispatch_real(require_real(s.a[0]), [&](auto real) {
      run_typed<Ops, D, decltype(real)>(s);
    });
  }
};

template <class Term>
struct RotamerConnectionStage : StageBase {
  static constexpr size_t extra = 9 + Term::tables;
  template <template <Device> class Ops, Device D, typename Real, bool Bwd>
  static void run_typed(const StageCtx& s) {
    Views<D> in{s.a}, out{s.out};
    auto c = bind_conn_prefix<Term, D, Real>(in);
    auto tables = Term::template bind<D, Real>(in.tail(5), c.conns.size(2));
    auto atoms = c.xyz.size(0);
    auto meta = in.template v<int32_t, 2>(extra, {Term::identities, -1});
    detail::SparseScoreArgs<D, Real> args(
        s, extra + 1, 1, meta.size(1), c.conns, false, Term::movable);
    c.movable = args.movable;
    if constexpr (Bwd) out.template v<Vec<Real, 3>, 1>(0, {atoms});
    if constexpr (Term::always_gradient)
      require_workspace(s.out[1], Bwd ? 0 : size_t(atoms) * 3 * sizeof(Real));
    s.clear();
    ContextManager mgr;
    void* grad =
        Bwd ? s.out[0].data : (Term::always_gradient ? s.out[1].data : nullptr);
    auto g = contiguous_view<Vec<Real, 3>, 2, D>(grad, {1, grad ? atoms : 0});
    Term::template rotamer<Bwd, Ops>(
        mgr,
        c,
        tables,
        args.indices,
        meta,
        Bwd,
        true,
        args.values,
        g,
        args.values);
  }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double) {
    detail::run_sparse_score<RotamerConnectionStage, Ops, D>(
        s,
        Term::always_gradient ? 2 : 1,
        "invalid sparse connection score operands");
  }
};

// ---------------------------------------------------------------------------
// NA Torsion (whole-pose, rotamer topology, sparse rotamer)
// ---------------------------------------------------------------------------
template <typename Real, typename Int>
auto bind_na_context(
    TensorSpan a,
    double pucker_temp,
    double blend_sdev,
    int poses,
    int blocks,
    int atoms,
    Real* output,
    Real* derivatives,
    const Real* weights = nullptr) {
  check(
      std::isfinite(pucker_temp) && pucker_temp > 0 && std::isfinite(blend_sdev)
          && blend_sdev > 0,
      "NA smoothing widths must be finite and positive");
  auto real = ElemSpec<Real>::dtype, b = DType::Bool;
  require_shape(a[8], real, {2, 6, 3});
  require_shape(a[9], real, {2, 6});
  require_shape(a[10], real, {2, 10, 4});
  require_shape(a[11], real, {10, 10});
  for (int k : {12, 13, 20, 21, 22}) require_shape(a[k], real, {2});
  require_shape(a[14], real, {2, 10});
  require_shape(a[15], real, {2, 3, 3});
  require_shape(a[16], real, {2, 2, 2});
  require_shape(a[17], real, {2, 3, 2});
  require_shape(a[18], real, {2, 10, 10});
  require_shape(a[19], b, {10});
  auto r = [&](size_t k) { return static_cast<const Real*>(a[k].data); };
  auto iv = [&](size_t k) { return static_cast<const Int*>(a[k].data); };
  auto bv = [&](size_t k) { return static_cast<const bool*>(a[k].data); };
  return score::na_torsion::potentials::NATorsionContext<Real, Int>{
      r(0),
      iv(1),
      bv(2),
      iv(3),
      bv(4),
      iv(5),
      bv(6),
      iv(7),
      r(8),
      r(9),
      r(10),
      r(11),
      r(12),
      r(13),
      r(14),
      r(15),
      r(16),
      r(17),
      r(18),
      bv(19),
      r(20),
      r(21),
      r(22),
      Real(pucker_temp),
      Real(blend_sdev),
      poses,
      blocks,
      atoms,
      int(a[11].shape[0]),
      derivatives,
      output,
      weights,
      int64_t(poses) * blocks,
      1};
}

template <typename Int>
int64_t na_pose_blocks(TensorSpan a, int64_t poses) {
  auto i = ElemSpec<Int>::dtype, b = DType::Bool;
  require_shape(a[1], i, {poses, -1});
  auto blocks = a[1].shape[1];
  score::common::checked_dispatch_product(poses, blocks, "NA blocks");
  require_shape(a[2], b, {poses, blocks});
  require_shape(a[3], i, {poses, blocks, 10, 4});
  require_shape(a[4], b, {poses, blocks, 10});
  require_shape(a[5], i, {poses, blocks, 5});
  require_shape(a[6], b, {poses, blocks, 5});
  require_shape(a[7], i, {poses, blocks});
  return blocks;
}

struct NaTorsionKernel : KernelBase {
  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k, double pucker_temp, double blend_sdev) {
    check(k.a.size() == 23, "NA kernel expects 23 operands");
    auto real = ElemSpec<Real>::dtype;
    require_shape(k.a[0], real, {-1, -1, 3});
    auto poses = k.a[0].shape[0], atoms = k.a[0].shape[1];
    auto blocks = na_pose_blocks<int32_t>(k.a, poses);
    auto natoms =
        score::common::checked_dispatch_product(poses, atoms, "NA atoms");
    require_shape(k.energy, real, {2, poses});
    if (k.gradient) require_shape(*k.gradient, real, {2, poses, atoms, 3});
    auto ctx = bind_na_context<Real, int32_t>(
        k.a,
        pucker_temp,
        blend_sdev,
        poses,
        blocks,
        natoms,
        static_cast<Real*>(k.energy.data),
        k.gradient ? static_cast<Real*>(k.gradient->data) : nullptr);
    k.prepare();
    ContextManager mgr;
    using namespace score::na_torsion::potentials;
    if (k.gradient)
      launch_na_torsion_native<true, false, Ops, D>(mgr, ctx);
    else
      launch_na_torsion_native<false, false, Ops, D>(mgr, ctx);
  }

  template <
      template <Device> class Ops,
      Device D,
      typename Real,
      typename EnergyReal,
      typename GradReal>
  static void launch_plan(
      ContextManager& mgr,
      const WholePoseViews<D, Real>& p,
      TensorSpan in,
      bool deriv,
      EnergyReal* energy,
      TView<Vec<GradReal, 3>, 2, D> grad_2d,
      TView<Real, 1, D> weights) {
    check(in.size() == 23, "WholePosePlan NA torsion expects 23 operands");
    auto real = ElemSpec<Real>::dtype, i32 = DType::I32, b = DType::Bool;
    require_shape(in[0], i32, {p.poses, p.blocks});
    require_shape(in[1], b, {p.poses, p.blocks});
    require_shape(in[2], i32, {p.poses, p.blocks, 10, 4});
    require_shape(in[3], b, {p.poses, p.blocks, 10});
    require_shape(in[4], i32, {p.poses, p.blocks, 5});
    require_shape(in[5], b, {p.poses, p.blocks, 5});
    require_shape(in[6], i32, {p.poses, p.blocks});
    require_shape(in[7], real, {2, 6, 3});
    require_shape(in[8], real, {2, 6});
    require_shape(in[9], real, {2, 10, 4});
    require_shape(in[10], real, {10, 10});
    for (int k : {11, 12, 19, 20, 21, 22}) require_shape(in[k], real, {2});
    require_shape(in[13], real, {2, 10});
    require_shape(in[14], real, {2, 3, 3});
    require_shape(in[15], real, {2, 2, 2});
    require_shape(in[16], real, {2, 3, 2});
    require_shape(in[17], real, {2, 10, 10});
    require_shape(in[18], b, {10});
    auto r = [&](size_t k) { return static_cast<const Real*>(in[k].data); };
    auto iv = [&](size_t k) { return static_cast<const int32_t*>(in[k].data); };
    auto bv = [&](size_t k) { return static_cast<const bool*>(in[k].data); };
    auto natoms =
        score::common::checked_dispatch_product(p.poses, p.atoms, "NA atoms");
    score::na_torsion::potentials::
        NATorsionContext<Real, int32_t, EnergyReal, GradReal>
            ctx{reinterpret_cast<const Real*>(p.xyz.data()),
                iv(0),
                bv(1),
                iv(2),
                bv(3),
                iv(4),
                bv(5),
                iv(6),
                r(7),
                r(8),
                r(9),
                r(10),
                r(11),
                r(12),
                r(13),
                r(14),
                r(15),
                r(16),
                r(17),
                bv(18),
                r(19),
                r(20),
                r(21),
                Real(0),
                Real(0),
                int(p.poses),
                int(p.blocks),
                int(natoms),
                int(in[10].shape[0]),
                deriv ? reinterpret_cast<GradReal*>(grad_2d.data()) : nullptr,
                energy,
                weights.data(),
                int64_t(p.poses) * p.blocks,
                1,
                r(22)};
    using namespace score::na_torsion::potentials;
    if (deriv)
      launch_na_torsion_native<
          true,
          false,
          Ops,
          D,
          Real,
          int32_t,
          EnergyReal,
          GradReal,
          true>(mgr, ctx);
    else
      launch_na_torsion_native<
          false,
          false,
          Ops,
          D,
          Real,
          int32_t,
          EnergyReal,
          GradReal,
          true>(mgr, ctx);
  }
};

struct ConstraintPlanKernel {
  template <
      template <Device> class Ops,
      Device D,
      typename Real,
      typename EnergyReal,
      typename GradReal>
  static void launch_plan(
      ContextManager& mgr,
      const WholePoseViews<D, Real>& p,
      Views<D> in,
      bool deriv,
      EnergyReal* energy,
      TView<Vec<GradReal, 3>, 2, D> grad_2d,
      TView<Real, 1, D> weights) {
    using I = int32_t;
    auto opcodes = in.template v<I, 1>(0, {-1});
    auto count = opcodes.size(0);
    auto poses = in.template v<I, 1>(1, {count});
    auto atoms = in.template v<Vec<I, 4>, 1>(2, {count});
    auto params = in.template v<Real, 2>(3, {count, -1});
    score::constraint::potentials::
        launch_constraint_plan_native<Ops, D, Real, I, EnergyReal, GradReal>(
            mgr,
            p.xyz,
            opcodes,
            poses,
            atoms,
            params,
            weights,
            deriv,
            energy,
            grad_2d);
  }
};

struct NaRotamerTopologyStage : StageBase {
  template <template <Device> class Ops, Device D, typename I = int32_t>
  static void run(const StageCtx& s) {
    check(
        s.op == 0 && s.a.size() == 12 && s.out.size() == 8,
        "invalid NA candidate topology operands");
    Views<D> in{s.a}, out{s.out};
    auto a0 = in.template v<I, 1>(0, {-1});
    auto r = a0.size(0);
    auto a4 = in.template v<I, 2>(4, {-1, -1});
    auto p = a4.size(0), n = a4.size(1);
    auto a6 = in.template v<Vec<I, 2>, 3>(6, {p, n, -1});
    auto a8 = in.template v<I, 1>(8, {-1});
    auto t = a8.size(0);
    auto rings = in.template v<I, 2>(10, {t, -1});
    auto torsions = in.template v<Vec<I, 3>, 3>(9, {t, -1, 4});
    auto nr = rings.size(1), nt = torsions.size(1);
    score::na_torsion::potentials::NARotamerTopology<I, D> ctx{
        a0,
        in(1, {r}),
        in(2, {r}),
        in(3, {r}),
        a8,
        in(11, {t}),
        a4,
        in(5, {p, n}),
        rings,
        a6,
        in(7, {t, -1, -1}),
        torsions,
        out(0, {r}),
        out(1, {r}),
        out(2, {r}),
        out(3, {r, nt, 4}),
        out(4, {r, nt, 4}),
        out(5, {r, nt}),
        out(7, {r, nr}),
        out(6, {r, nr})};
    s.clear();
    ContextManager mgr;
    score::na_torsion::potentials::na_torsion_rotamer_topology_native<Ops, D>(
        mgr, ctx);
  }
};

struct RotamerNaTorsionStage : StageBase {
  template <template <Device> class Ops, Device D, typename Real, bool Bwd>
  static void run_typed(const StageCtx& s, double temperature, double blend) {
    auto dt = ElemSpec<Real>::dtype, b = DType::Bool;
    require_shape(s.a[0], dt, {-1, 3});
    require_i64_shape(s.a[1], {-1});
    auto r = s.a[1].shape[0], atoms = s.a[0].shape[0];
    require_shape(s.a[2], b, {r});
    require_i64_shape(s.a[3], {r, 10, 4});
    require_shape(s.a[4], b, {r, 10});
    require_i64_shape(s.a[5], {r, 5});
    require_shape(s.a[6], b, {r, 5});
    require_i64_shape(s.a[7], {r});
    if constexpr (Bwd) {
      require_shape(s.a[23], dt, {2, r});
      require_shape(s.out[0], dt, {atoms, 3});
    } else {
      require_shape(s.out[0], dt, {2, r});
    }
    auto ctx = bind_na_context<Real, int64_t>(
        s.a,
        temperature,
        blend,
        r,
        1,
        atoms,
        Bwd ? nullptr : static_cast<Real*>(s.out[0].data),
        Bwd ? static_cast<Real*>(s.out[0].data) : nullptr,
        Bwd ? static_cast<const Real*>(s.a[23].data) : nullptr);
    s.clear();
    ContextManager mgr;
    score::na_torsion::potentials::launch_na_torsion_native<Bwd, Bwd, Ops, D>(
        mgr, ctx);
  }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double temperature, double blend) {
    check(
        (s.op == 0 || s.op == 1) && s.a.size() == 23 + size_t(s.op)
            && s.out.size() == 1,
        "invalid sparse NA scoring operands");
    dispatch_real_bool(
        require_real(s.a[0]), s.op != 0, [&](auto real, auto backward) {
          run_typed<Ops, D, decltype(real), decltype(backward)::value>(
              s, temperature, blend);
        });
  }
};

struct ConstraintTorsionKernel : KernelBase {
  static constexpr uint8_t zero_mask(Device, DType) { return 0; }

  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k) {
    check(k.a.size() == 1, "constraint torsion expects one coordinate operand");
    Views<D> in{k.a};
    auto xyz = in.template v<Vec<Real, 3>, 2>(0, {-1, 4});
    auto count = xyz.size(0);
    auto dt = ElemSpec<Real>::dtype;
    require_shape(k.energy, dt, {2, count});
    if (k.gradient) require_shape(*k.gradient, dt, {2, count, 4, 3});
    k.prepare();
    auto value = ref_view<Real, 2, D>(k.energy);
    TView<Vec<Real, 3>, 3, D> deriv{};
    if (k.gradient) deriv = ref_view<Vec<Real, 3>, 3, D>(*k.gradient);
    ContextManager ctx;
    score::constraint::potentials::launch_torsion_angle_native<Ops, D, Real>(
        ctx, xyz, value, deriv, k.gradient != nullptr);
  }
};

}  // namespace tmol::kernels
