// Framework-free TensorRef runners for bonded, torsion, Dunbrack, disulfide,
// metal, NA, and constraint kernels.
#pragma once

#include <tuple>
#include <tmol/kernels/registry.hh>
#include <tmol/score/backbone_torsion/potentials/backbone_rotamer_kernels.hh>
#include <tmol/score/backbone_torsion/potentials/backbone_torsion_pose_kernels.hh>
#include <tmol/score/cartbonded/potentials/cartbonded_pose_kernels.hh>
#include <tmol/score/cartbonded/potentials/cartbonded_rotamer_kernels.hh>
#include <tmol/score/constraint/potentials/constraint_topology.hh>
#include <tmol/score/disulfide/potentials/disulfide_pose_kernels.hh>
#include <tmol/score/disulfide/potentials/disulfide_rotamer_kernels.hh>
#include <tmol/score/dunbrack/potentials/dunbrack_pose_kernels.hh>
#include <tmol/score/genbonded/potentials/genbonded_pose_kernels.hh>
#include <tmol/score/genbonded/potentials/genbonded_rotamer_kernels.hh>
#include <tmol/score/metal/potentials/metal_coordination_pose_kernels.hh>
#include <tmol/score/metal/potentials/metal_rotamer_kernels.hh>
#include <tmol/score/na_torsion/potentials/na_rotamer_topology.hh>
#include <tmol/score/na_torsion/potentials/na_torsion_native.hh>

namespace tmol::kernels {

TMOL_KERNEL_ELEM_T(score::backbone_torsion::potentials::RamaTableParams, 4);
TMOL_KERNEL_ELEM_T(score::disulfide::potentials::DisulfideGlobalParams, 33);
TMOL_KERNEL_ELEM_T(score::metal::potentials::MetalSiteParams, 4);
TMOL_KERNEL_ELEM_T(score::metal::potentials::MetalFanParams, 2);
TMOL_KERNEL_ELEM_T(score::metal::potentials::MetalBridgeParams, 2);

// ---------------------------------------------------------------------------
// GenBonded & CartBonded (whole-pose & sparse rotamer)
// ---------------------------------------------------------------------------
// Standalone pose and rotamer kernels put the shared connection table at
// slot 5, followed by term-specific tables. A fused plan shares that first
// table across terms and supplies the same payload at its own offset.
namespace detail {
template <Device D>
auto atom_paths(Views<D> in, int64_t ports) {
  return in.template v<Vec<int32_t, 3>, 3>(5, {-1, ports, 13});
}

template <Device D>
auto atom_downstream(Views<D> in, int64_t ports) {
  return in.template v<int32_t, 3>(5, {-1, ports, -1});
}
}  // namespace detail

template <Device D, typename Real>
auto bind_genbonded_tables(Views<D> in, TView<Vec<int32_t, 3>, 3, D> paths) {
  using I = int32_t;
  auto types = paths.size(0);
  auto ports = paths.size(1);
  auto subgraphs = in.template v<Vec<I, 5>, 1>(0, {-1});
  auto parameters = in.template v<Vec<Real, 5>, 1>(2, {subgraphs.size(0)});
  auto hierarchy = in.template v<Vec<I, 5>, 2>(3, {types, -1});
  auto atoms = hierarchy.size(1);
  return std::make_tuple(
      paths,
      subgraphs,
      in.template v<I, 1>(1, {types}),
      parameters,
      hierarchy,
      in.template v<I, 2>(4, {types, atoms}),
      in.template v<I, 3>(5, {types, ports, 14}),
      in.template v<I, 2>(6, {types, ports}),
      in.template v<I, 2>(7, {types, atoms}),
      in.template v<I, 1>(8, {types}),
      in.template v<Vec<I, 6>, 1>(9, {-1}),
      in.template v<Vec<Real, 5>, 1>(10, {-1}),
      in.template v<Vec<I, 5>, 1>(11, {-1}),
      in.template v<Vec<Real, 5>, 1>(12, {-1}));
}

template <Device D, typename Real>
auto bind_cartbonded_tables(Views<D> in, TView<Vec<int32_t, 3>, 3, D> paths) {
  using I = int32_t;
  auto types = paths.size(0);
  auto atom_ids = in.template v<I, 2>(0, {types, -1});
  auto atoms = atom_ids.size(1);
  auto subgraphs = in.template v<Vec<I, 4>, 1>(10, {-1});
  auto type_counts = in.template v<Vec<I, 3>, 1>(12, {types});
  auto type_offsets = in.template v<Vec<I, 3>, 1>(13, {types});
  auto parameter_indices = in.template v<I, 1>(14, {subgraphs.size(0)});
  return std::make_tuple(
      std::make_tuple(
          paths,
          atom_ids,
          in.template v<I, 2>(1, {types, atoms}),
          in.template v<I, 2>(2, {types, atoms}),
          in.template v<I, 1>(3, {types}),
          in.template v<I, 2>(4, {types, atoms}),
          in.template v<Vec<I, 5>, 1>(5, {-1}),
          in.template v<Vec<I, 2>, 1>(6, {-1}),
          in.template v<Vec<I, 5>, 1>(7, {-1}),
          in.template v<Vec<I, 5>, 1>(8, {-1}),
          in.template v<Vec<Real, 7>, 1>(9, {-1}),
          subgraphs,
          in.template v<I, 1>(11, {types})),
      type_counts,
      type_offsets,
      parameter_indices);
}

template <bool Cartesian>
struct BondedKernelT : KernelBase {
  static constexpr int channels = Cartesian ? 5 : 1;
  static constexpr size_t expected = Cartesian ? 21 : 19;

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
    if constexpr (Cartesian) {
      std::apply(
          [&](auto... t) {
            score::cartbonded::potentials::cartbonded_pose_forward<
                Ops,
                D,
                Real,
                int32_t,
                GradReal,
                EnergyReal>(
                ctx,
                p.xyz,
                p.coord_offset,
                p.block_offset,
                p.block_type,
                p.conns,
                t...,
                std::get<1>(tables),
                std::get<2>(tables),
                std::get<3>(tables),
                p.movable,
                false,
                deriv,
                e,
                g,
                weights);
          },
          std::get<0>(tables));
    } else {
      std::apply(
          [&](auto... t) {
            score::genbonded::potentials::genbonded_pose_forward<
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
  }

  template <template <Device> class Ops, Device D, typename Real, bool Wide>
  static void run_pose(const KernelCtx& k) {
    using Accum = std::conditional_t<Wide, double, Real>;
    auto p = bind_whole_pose<D, Real>(k, expected, channels, false, true);
    Views<D> in{k.a};
    auto paths = detail::atom_paths(in, p.ports);
    auto tables = [&] {
      if constexpr (Cartesian)
        return bind_cartbonded_tables<D, Real>(in.tail(6), paths);
      else
        return bind_genbonded_tables<D, Real>(in.tail(6), paths);
    }();
    size_t nenergy = size_t(channels) * p.poses, total = 0;
    if constexpr (Wide) {
      total =
          PreciseWholePoseKernel<BondedKernelT<Cartesian>, channels>::values(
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
using GenBondedKernel = BondedKernelT<false>;
using CartBondedKernel = BondedKernelT<true>;
using GenBondedPreciseKernel = PreciseWholePoseKernel<GenBondedKernel, 1>;
using CartBondedPreciseKernel = PreciseWholePoseKernel<CartBondedKernel, 5>;

template <bool Cartesian>
struct RotamerBondedStage : StageBase {
  static constexpr int channels = Cartesian ? 5 : 1;
  static constexpr size_t types_slot = Cartesian ? 21 : 19;
  static constexpr size_t owner_slot = types_slot + 1,
                          index_slot = types_slot + 2,
                          weight_slot = types_slot + 3;

  template <template <Device> class Ops, Device D, typename Real, bool Bwd>
  static void run_typed(const StageCtx& s) {
    using I = int32_t;
    Views<D> in{s.a}, out{s.out};
    auto xyz = in.template v<Vec<Real, 3>, 1>(0, {-1});
    auto a1 = in.template v<I, 1>(1, {-1});
    auto atoms = xyz.size(0), rots = a1.size(0);
    auto a2 = in.template v<I, 1>(2, {rots});
    auto a3 = in.template v<I, 1>(3, {rots});
    auto a_types = in.template v<I, 1>(types_slot, {rots});
    auto a4 = in.template v<Vec<I, 2>, 3>(4, {-1, -1, -1});
    auto owners = in.template v<I, 1>(owner_slot, {-1});
    auto entries = owners.size(0);
    auto indices = in.template v<I, 2>(index_slot, {3, entries});
    TView<Real, 2, D> weights =
        Bwd ? in.template v<Real, 2>(weight_slot, {channels, entries})
            : contiguous_view<Real, 2, D>(nullptr, {channels, 0});
    if constexpr (Bwd)
      out.template v<Vec<Real, 3>, 1>(0, {atoms});
    else
      out.template v<Real, 2>(0, {channels, entries});
    auto paths = detail::atom_paths(in, a4.size(2));
    auto tables = [&] {
      if constexpr (Cartesian)
        return bind_cartbonded_tables<D, Real>(in.tail(6), paths);
      else
        return bind_genbonded_tables<D, Real>(in.tail(6), paths);
    }();
    s.clear();
    ContextManager ctx;
    auto energy = contiguous_view<Real, 2, D>(
        Bwd ? nullptr : s.out[0].data, {channels, Bwd ? 0 : entries});
    int64_t gshape[] = {channels, Bwd ? atoms : 0}, gstrides[] = {0, 1};
    TView<Vec<Real, 3>, 2, D> grad(
        Bwd ? static_cast<Vec<Real, 3>*>(s.out[0].data) : nullptr,
        gshape,
        gstrides);
    if constexpr (Cartesian) {
      std::apply(
          [&](auto... t) {
            score::cartbonded::potentials::
                cartbonded_rotamer_score_native<Bwd, Ops, D, Real, I>(
                    ctx,
                    xyz,
                    a1,
                    a2,
                    a3,
                    a_types,
                    a4,
                    t...,
                    std::get<3>(tables),
                    owners,
                    indices,
                    energy,
                    grad,
                    weights,
                    true,
                    Bwd);
          },
          std::get<0>(tables));
    } else {
      std::apply(
          [&](auto... t) {
            score::genbonded::potentials::
                genbonded_rotamer_score_native<Bwd, Ops, D, Real, I>(
                    ctx,
                    xyz,
                    a1,
                    a2,
                    a3,
                    a_types,
                    a4,
                    t...,
                    owners,
                    indices,
                    energy,
                    grad,
                    weights,
                    true,
                    Bwd);
          },
          tables);
    }
  }

  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double) {
    check(
        (s.op == 0 || s.op == 1) && s.a.size() == weight_slot + size_t(s.op)
            && s.out.size() == 1,
        "invalid sparse bonded operands");
    dispatch_real_bool(
        require_real(s.a[0]), s.op != 0, [&](auto real, auto backward) {
          run_typed<Ops, D, decltype(real), decltype(backward)::value>(s);
        });
  }
};
using RotamerGenBondedStage = RotamerBondedStage<false>;
using RotamerCartBondedStage = RotamerBondedStage<true>;

// ---------------------------------------------------------------------------
// Backbone Torsion (whole-pose & sparse rotamer)
// ---------------------------------------------------------------------------
template <bool Sparse, Device D, typename Real>
auto bind_backbone_tables(Views<D> in, TView<int32_t, 3, D> downstream) {
  using I = int32_t;
  using Params = score::backbone_torsion::potentials::RamaTableParams<Real>;
  auto types = downstream.size(0);
  auto rama_indices = in.template v<I, 2>(0, {types, 2});
  auto omega_indices = in.template v<I, 2>(1, {types, 2});
  auto lower_conn = in.template v<I, 1>(2, {types});
  auto upper_conn = in.template v<I, 1>(3, {types});
  auto is_pro = in.template v<I, 1>(4, {types});
  auto torsion_atoms = in.template v<UnresolvedAtomID<I>, 2>(5, {types, 12});
  auto rama = in.template v<Real, 3>(6, {-1, -1, -1});
  auto rama_params = in.template v<Params, 1>(7, {rama.size(0)});
  auto omega = in.template v<Real, 4>(8, {-1, 2, -1, -1});
  auto omega_params = in.template v<Params, 1>(9, {omega.size(0)});
  auto tables = std::make_tuple(
      upper_conn,
      is_pro,
      torsion_atoms,
      rama,
      rama_params,
      omega,
      omega_params);
  if constexpr (Sparse)
    return std::tuple_cat(
        std::make_tuple(downstream, rama_indices, omega_indices), tables);
  else
    return std::tuple_cat(
        std::make_tuple(downstream, rama_indices, omega_indices, lower_conn),
        tables);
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
    std::apply(
        [&](auto... t) {
          score::backbone_torsion::potentials::backbone_torsion_pose_forward<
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

  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k) {
    auto p = bind_whole_pose<D, Real>(k, 16, 2, false, true);
    Views<D> in{k.a};
    auto tables = bind_backbone_tables<false, D, Real>(
        in.tail(6), detail::atom_downstream(in, p.ports));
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
struct RotamerBackboneStageT : StageBase {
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
    auto tables = bind_backbone_tables<true, D, Real>(
        in.tail(6), detail::atom_downstream(in, a4.size(2)));
    auto a16 = in.template v<I, 1>(16, {rots});
    auto a17 = in.template v<I, 1>(17, {rots});
    auto a18 = in.template v<I, 2>(18, {p, b});
    auto a19 = in.template v<I, 2>(19, {3, -1});
    auto entries = a19.size(1);
    TView<Real, 2, D> weights =
        Bwd ? in.template v<Real, 2>(20, {2, entries})
            : contiguous_view<Real, 2, D>(nullptr, {2, 0});
    if constexpr (Bwd)
      out.template v<Vec<Real, 3>, 1>(0, {atoms});
    else
      out.template v<Real, 2>(0, {2, entries});
    if constexpr (PreciseGradient) {
      auto vals = Bwd && std::is_same_v<Real, float>
                      ? backbone_gradient_values(atoms, true)
                      : 0;
      require_workspace(
          s.out[1], BackboneWorkspace<float>(0, vals).storage.size_bytes());
    }
    s.clear();
    ContextManager mgr;
    auto e = contiguous_view<Real, 2, D>(
        Bwd ? nullptr : s.out[0].data, {2, Bwd ? 0 : entries});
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
    std::apply(
        [&](auto... t) {
          score::backbone_torsion::potentials::
              backbone_rotamer_score_native<Bwd, Ops, D, Real, I, GradReal>(
                  mgr,
                  xyz,
                  a1,
                  a2,
                  a3,
                  a16,
                  a17,
                  a4,
                  t...,
                  a19,
                  e,
                  g,
                  weights,
                  true,
                  Bwd,
                  a18);
        },
        tables);
    deriv.finish(mgr);
  }

  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double) {
    check(
        (s.op == 0 || s.op == 1) && s.a.size() == 20 + size_t(s.op)
            && s.out.size() == 1 + size_t(PreciseGradient),
        "invalid sparse backbone operands");
    dispatch_real_bool(
        require_real(s.a[0]), s.op != 0, [&](auto real, auto backward) {
          run_typed<Ops, D, decltype(real), decltype(backward)::value>(s);
        });
  }
};
using RotamerBackboneStage = RotamerBackboneStageT<false>;
using RotamerBackbonePreciseStage = RotamerBackboneStageT<true>;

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
  I *rotameric_assignment, *semirotameric_assignment;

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
    rotameric_assignment = storage.template take<I>(rots);
    semirotameric_assignment = storage.template take<I>(rots);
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

template <Device D, typename Real>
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
      in.template v<Vec<I, 2>, 1>(1, {n_probability}),
      in.template v<Vec<I, 2>, 1>(2, {n_probability}),
      mean,
      in.template v<Real, 3>(4, {n_mean, mean.size(1), mean.size(2)}),
      in.template v<Vec<I, 2>, 1>(5, {n_mean}),
      in.template v<Vec<I, 2>, 1>(6, {n_mean}),
      backbone_start,
      in.template v<Vec<Real, 2>, 1>(8, {n_backbone_start}),
      in.template v<Vec<Real, 2>, 1>(9, {n_backbone_start}),
      in.template v<I, 1>(10, {-1}),
      in.template v<I, 1>(11, {-1}),
      semirotamer,
      in.template v<Vec<I, 3>, 1>(13, {n_semirotamer}),
      in.template v<Vec<I, 3>, 1>(14, {n_semirotamer}),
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
    using Derivative = typename DunbrackScratch<Real>::Derivative;
    auto rots = p.coord_offset.size(0),
         dihedrals = std::get<20>(tables).size(1);
    auto drots = deriv ? rots : 0;
    std::apply(
        [&](auto... t) {
          score::dunbrack::potentials::dunbrack_pose_forward<
              Ops,
              D,
              Real,
              I,
              I,
              4,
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
              contiguous_view<Vec<I, 4>, 2, D>(work.atoms, {rots, dihedrals}),
              contiguous_view<Real, 2, D>(work.values, {rots, dihedrals}),
              contiguous_view<Derivative, 2, D>(
                  work.dihedral_derivatives, {drots, dihedrals}),
              contiguous_view<Derivative, 2, D>(
                  work.term_derivatives, {drots, 3}),
              contiguous_view<I, 1, D>(work.rotameric_assignment, {rots}),
              contiguous_view<I, 1, D>(work.semirotameric_assignment, {rots}),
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
        in.tail(6), detail::atom_downstream(in, p.ports));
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
    using Derivative = typename DunbrackWorkspace<Real>::Derivative;
    Views<D> in{s.a}, out{s.out};
    auto xyz = in.template v<Vec<Real, 3>, 1>(0, {-1});
    auto off = in.template v<I, 1>(1, {-1});
    auto atoms = xyz.size(0), rots = off.size(0);
    auto a2 = in.template v<I, 2>(2, {-1, -1});
    auto poses = a2.size(0), blocks = a2.size(1);
    auto a3 = in.template v<I, 2>(3, {poses, blocks});
    auto a4 = in.template v<Vec<I, 2>, 3>(4, {poses, blocks, -1});
    auto tables = bind_dunbrack_tables<D, Real>(
        in.tail(6), detail::atom_downstream(in, a4.size(2)));
    auto o0 = in.template v<I, 1>(36, {rots});
    auto o1 = in.template v<I, 1>(37, {rots});
    auto o2 = in.template v<I, 1>(38, {rots});
    auto dihedrals = std::get<20>(tables).size(1);
    TView<Real, 2, D> dtdv =
        Bwd ? in.template v<Real, 2>(39, {3, rots}) : TView<Real, 2, D>{};
    if constexpr (Bwd)
      out.template v<Vec<Real, 3>, 2>(0, {3, atoms});
    else
      out.template v<Real, 2>(0, {3, rots});
    auto assign = out.template v<I, 2>(2, {3, Bwd ? 0 : rots});
    size_t gvals = PreciseGradient && Bwd && std::is_same_v<Real, float>
                       ? DunbrackKernel::gradient_values(atoms)
                       : 0;
    DunbrackWorkspace<Real> sizing(rots, dihedrals, Bwd, nullptr, 0, gvals);
    require_workspace(s.out[1], sizing.storage.size_bytes());
    s.clear();

    DunbrackWorkspace<Real> work(rots, dihedrals, Bwd, s.out[1].data, 0, gvals);
    auto s_atoms =
        contiguous_view<Vec<I, 4>, 2, D>(work.atoms, {rots, dihedrals});
    auto s_vals = contiguous_view<Real, 2, D>(work.values, {rots, dihedrals});
    auto s_dder = contiguous_view<Derivative, 2, D>(
        work.dihedral_derivatives, {Bwd ? rots : 0, dihedrals});
    auto s_tder = contiguous_view<Derivative, 2, D>(
        work.term_derivatives, {Bwd ? rots : 0, 3});
    ContextManager ctx;
    OptionalAccumulator<PreciseGradient, Ops, D, Real> deriv;
    using GradReal = typename decltype(deriv)::Value;
    auto* gptr =
        Bwd ? deriv.bind(ctx, &s.out[0], work.gradient_accumulation) : nullptr;
    std::apply(
        [&](auto... t) {
          if constexpr (Bwd) {
            score::dunbrack::potentials::
                dunbrack_pose_backward<Ops, D, Real, I, I, 2, GradReal>(
                    ctx,
                    xyz,
                    off,
                    a2,
                    a3,
                    a4,
                    t...,
                    TView<I, 2, D>{},
                    dtdv,
                    contiguous_view<Vec<GradReal, 3>, 2, D>(gptr, {3, atoms}),
                    s_atoms,
                    s_vals,
                    s_dder,
                    s_tder,
                    o0,
                    o1,
                    o2);
          } else {
            score::dunbrack::potentials::
                dunbrack_pose_forward<Ops, D, Real, I, I, 2>(
                    ctx,
                    xyz,
                    off,
                    a2,
                    a3,
                    a4,
                    t...,
                    TView<I, 2, D>{},
                    true,
                    false,
                    ref_view<Real, 2, D>(s.out[0]),
                    contiguous_view<Vec<Real, 3>, 2, D>(nullptr, {3, 0}),
                    s_atoms,
                    s_vals,
                    s_dder,
                    s_tder,
                    contiguous_view<I, 1, D>(work.rotameric_assignment, {rots}),
                    contiguous_view<I, 1, D>(
                        work.semirotameric_assignment, {rots}),
                    o0,
                    o1,
                    o2,
                    assign);
          }
        },
        tables);
    deriv.finish(ctx);
  }

  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s) {
    check(
        (s.op == 0 || s.op == 1) && s.a.size() == 39 + size_t(s.op)
            && s.out.size() == 3,
        "invalid sparse Dunbrack operands");
    dispatch_real_bool(
        require_real(s.a[0]), s.op != 0, [&](auto real, auto backward) {
          run_typed<Ops, D, decltype(real), decltype(backward)::value>(s);
        });
  }
};
using RotamerDunbrackStage = RotamerDunbrackStageT<false>;
using RotamerDunbrackPreciseStage = RotamerDunbrackStageT<true>;

// ---------------------------------------------------------------------------
// Disulfide & Metal Coordination (whole-pose, rotamer topology, sparse rotamer)
// ---------------------------------------------------------------------------
template <Device D, typename Real>
auto bind_disulfide_tables(Views<D> in, int64_t ports) {
  using I = int32_t;
  using Params = score::disulfide::potentials::DisulfideGlobalParams<Real>;
  auto has_d = in.template v<bool, 2>(5, {-1, ports});
  auto types = has_d.size(0);
  auto down = in.template v<I, 3>(6, {types, ports, -1});
  check(down.size(2) >= 3, "disulfide requires three downstream atoms");
  auto params = in.template v<Params, 1>(7, {types});
  return std::make_tuple(has_d, down, params);
}

template <Device D, typename Real>
auto bind_metal_tables(Views<D> in, int64_t ports) {
  using I = int32_t;
  using Site = score::metal::potentials::MetalSiteParams<Real>;
  using Fan = score::metal::potentials::MetalFanParams<Real>;
  using Bridge = score::metal::potentials::MetalBridgeParams<Real>;
  auto t5 = in.template v<I, 2>(5, {-1, ports});
  auto types = t5.size(0);
  auto t6 = in.template v<I, 2>(6, {types, ports});
  auto t7 = in.template v<I, 2>(7, {types, ports});
  auto t8 = in.template v<I, 2>(8, {types, ports});
  auto t9 = in.template v<Site, 3>(9, {types, ports, -1});
  auto keys = t9.size(2);
  auto t10 = in.template v<Vec<I, 2>, 2>(10, {types, -1});
  auto t11 = in.template v<Fan, 2>(11, {types, t10.size(1)});
  auto t12 = in.template v<I, 3>(12, {types, ports, -1});
  auto t13 = in.template v<Real, 3>(13, {types, ports, t12.size(2)});
  auto t14 = in.template v<Bridge, 1>(14, {keys});
  return std::make_tuple(t5, t6, t7, t8, t9, t10, t11, t12, t13, t14);
}

struct DisulfideKernel : KernelBase {
  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k) {
    auto p = bind_whole_pose<D, Real>(k, 8, 1, true, false);
    auto tables = bind_disulfide_tables<D, Real>(Views<D>{k.a}, p.ports);
    k.prepare();
    ContextManager ctx;
    auto e = contiguous_view<Real, 4, D>(k.energy.data, {1, p.poses, 1, 1});
    auto g = contiguous_view<Vec<Real, 3>, 2, D>(
        k.gradient->data, {1, p.poses * p.atoms});
    std::apply(
        [&](auto... t) {
          score::disulfide::potentials::
              disulfide_pose_forward<Ops, D, Real, int32_t>(
                  ctx,
                  p.xyz,
                  p.coord_offset,
                  p.block_offset,
                  p.block_type,
                  p.conns,
                  t...,
                  false,
                  e,
                  g);
        },
        tables);
  }
};

struct MetalCoordinationKernel : KernelBase {
  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k) {
    auto p = bind_whole_pose<D, Real>(k, 15, 1, false, true);
    auto tables = bind_metal_tables<D, Real>(Views<D>{k.a}, p.ports);
    k.prepare();
    ContextManager ctx;
    auto e = contiguous_view<Real, 4, D>(k.energy.data, {1, p.poses, 1, 1});
    auto g = contiguous_view<Vec<Real, 3>, 2, D>(
        k.gradient ? k.gradient->data : nullptr,
        {1, k.gradient ? p.poses * p.atoms : 0});
    std::apply(
        [&](auto... t) {
          score::metal::potentials::
              metal_coordination_pose_forward<Ops, D, Real, int32_t>(
                  ctx,
                  p.xyz,
                  p.coord_offset,
                  p.block_offset,
                  p.block_type,
                  p.conns,
                  t...,
                  p.movable,
                  false,
                  k.gradient != nullptr,
                  e,
                  g);
        },
        tables);
  }
};

template <bool Metal, Device D, typename Real>
struct ConnPrefix {
  using I = int32_t;
  static constexpr size_t blk = Metal ? 15 : 8, pose = blk + 1, type = blk + 2,
                          counts = blk + 3, extra = blk + 4;
  int64_t atoms, rots, poses, blocks, ports;
  TView<Vec<Real, 3>, 1, D> xyz;
  TView<I, 1, D> coord_off, block_ind, pose_ind, type_ind;
  TView<I, 2, D> rot_off, first_type, rot_counts;
  TView<Vec<I, 2>, 3, D> conns;
};

template <bool Metal, Device D, typename Real>
ConnPrefix<Metal, D, Real> bind_conn_prefix(Views<D> in) {
  using C = ConnPrefix<Metal, D, Real>;
  using I = int32_t;
  auto xyz = in.template v<Vec<Real, 3>, 1>(0, {-1});
  auto off = in.template v<I, 1>(1, {-1});
  auto rots = off.size(0);
  auto rot_off = in.template v<I, 2>(2, {-1, -1});
  auto poses = rot_off.size(0), blocks = rot_off.size(1);
  auto first_type = in.template v<I, 2>(3, {poses, blocks});
  auto conns = in.template v<Vec<I, 2>, 3>(4, {poses, blocks, -1});
  auto bind = in.template v<I, 1>(C::blk, {rots});
  auto pind = in.template v<I, 1>(C::pose, {rots});
  auto tind = in.template v<I, 1>(C::type, {rots});
  auto cnt = in.template v<I, 2>(C::counts, {poses, blocks});
  return {
      xyz.size(0),
      rots,
      poses,
      blocks,
      conns.size(2),
      xyz,
      off,
      bind,
      pind,
      tind,
      rot_off,
      first_type,
      cnt,
      conns};
}

template <bool Metal>
struct ConnectionTopologyStage : StageBase {
  static constexpr size_t extra = ConnPrefix<Metal, Device::CPU, float>::extra;
  template <template <Device> class Ops, Device D, typename Real>
  static void run_typed(const StageCtx& s) {
    using I = int32_t;
    Views<D> in{s.a}, out{s.out};
    auto c = bind_conn_prefix<Metal, D, Real>(in);
    auto lock = in.template v<I, 2>(s.a.size() - 1, {c.poses, c.blocks});
    auto run_op = [&](auto... common) {
      ContextManager mgr;
      if (s.op) {
        auto e0 = in.template v<int64_t, 1>(extra, {c.rots});
        auto e1 = in.template v<int64_t, 1>(extra + 1, {c.rots});
        auto o0 = out.template v<I, 2>(0, {3, -1});
        auto o1 = out.template v<I, 2>(1, {Metal ? 3 : 2, o0.size(1)});
        check(
            s.extent >= 0 && s.extent <= INT32_MAX
                && s.width
                       == score::common::checked_dispatch_product(
                           c.rots, s.extent, "connection dispatch"),
            "invalid connection dispatch extent");
        s.clear();
        if constexpr (Metal)
          score::metal::potentials::metal_rotamer_fill_native<Ops, D, Real, I>(
              mgr,
              c.rot_off,
              common...,
              e0,
              e1,
              o0,
              o1,
              s.extent,
              s.width,
              lock);
        else
          score::disulfide::potentials::
              disulfide_rotamer_fill_native<Ops, D, Real, I>(
                  mgr,
                  c.rot_off,
                  common...,
                  e0,
                  e1,
                  o0,
                  o1,
                  s.extent,
                  s.width,
                  lock);
      } else {
        auto o0 = out.template v<int64_t, 1>(0, {c.rots});
        s.clear();
        if constexpr (Metal)
          score::metal::potentials::metal_rotamer_count_native<Ops, D, Real, I>(
              mgr, common..., o0, lock);
        else
          score::disulfide::potentials::
              disulfide_rotamer_count_native<Ops, D, Real, I>(
                  mgr, common..., o0, lock);
      }
    };
    if constexpr (Metal) {
      auto t = bind_metal_tables<D, Real>(in, c.ports);
      run_op(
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
    } else {
      auto t = bind_disulfide_tables<D, Real>(in, c.ports);
      run_op(
          c.block_ind,
          c.pose_ind,
          c.type_ind,
          c.rot_counts,
          c.conns,
          std::get<0>(t));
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

template <bool Metal>
struct RotamerConnectionStage : StageBase {
  static constexpr size_t extra = ConnPrefix<Metal, Device::CPU, float>::extra;
  template <template <Device> class Ops, Device D, typename Real, bool Bwd>
  static void run_typed(const StageCtx& s) {
    using I = int32_t;
    Views<D> in{s.a}, out{s.out};
    auto c = bind_conn_prefix<Metal, D, Real>(in);
    auto meta = in.template v<I, 2>(extra, {Metal ? 3 : 2, -1});
    auto n = meta.size(1);
    auto idx = in.template v<I, 2>(extra + 1, {3, n});
    TView<Real, 2, D> weights =
        Bwd ? in.template v<Real, 2>(extra + 2, {1, n})
            : contiguous_view<Real, 2, D>(nullptr, {1, 0});
    if constexpr (Bwd)
      out.template v<Vec<Real, 3>, 1>(0, {c.atoms});
    else
      out.template v<Real, 2>(0, {1, n});
    if constexpr (!Metal)
      require_workspace(s.out[1], Bwd ? 0 : size_t(c.atoms) * 3 * sizeof(Real));
    auto tables = [&] {
      if constexpr (Metal)
        return bind_metal_tables<D, Real>(in, c.ports);
      else
        return bind_disulfide_tables<D, Real>(in, c.ports);
    }();
    s.clear();
    ContextManager mgr;
    auto e = contiguous_view<Real, 2, D>(
        Bwd ? nullptr : s.out[0].data, {1, Bwd ? 0 : n});
    void* grad = Bwd ? s.out[0].data : (Metal ? nullptr : s.out[1].data);
    auto g = contiguous_view<Vec<Real, 3>, 2, D>(grad, {1, grad ? c.atoms : 0});
    std::apply(
        [&](auto... t) {
          if constexpr (Metal)
            score::metal::potentials::
                metal_rotamer_score_native<Bwd, Ops, D, Real, I>(
                    mgr,
                    c.xyz,
                    c.coord_off,
                    c.first_type,
                    c.block_ind,
                    c.pose_ind,
                    c.type_ind,
                    c.conns,
                    t...,
                    idx,
                    meta,
                    Bwd,
                    true,
                    e,
                    g,
                    weights);
          else
            score::disulfide::potentials::
                disulfide_rotamer_score_native<Bwd, Ops, D, Real, I>(
                    mgr,
                    c.xyz,
                    c.coord_off,
                    c.block_ind,
                    c.type_ind,
                    t...,
                    idx,
                    meta,
                    e,
                    g,
                    weights);
        },
        tables);
  }
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s, double) {
    check(
        (s.op == 0 || s.op == 1) && s.a.size() == extra + 2 + size_t(s.op)
            && s.out.size() == (Metal ? 1 : 2),
        "invalid sparse connection score operands");
    dispatch_real_bool(
        require_real(s.a[0]), s.op != 0, [&](auto real, auto backward) {
          run_typed<Ops, D, decltype(real), decltype(backward)::value>(s);
        });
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

struct NaTorsionKernel : KernelBase {
  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k, double pucker_temp, double blend_sdev) {
    check(k.a.size() == 23, "NA kernel expects 23 operands");
    auto real = ElemSpec<Real>::dtype, i = DType::I32, b = DType::Bool;
    require_shape(k.a[0], real, {-1, -1, 3});
    auto poses = k.a[0].shape[0], atoms = k.a[0].shape[1];
    require_shape(k.a[1], i, {poses, -1});
    auto blocks = k.a[1].shape[1];
    auto natoms =
        score::common::checked_dispatch_product(poses, atoms, "NA atoms");
    score::common::checked_dispatch_product(poses, blocks, "NA blocks");
    require_shape(k.a[2], b, {poses, blocks});
    require_shape(k.a[3], i, {poses, blocks, 10, 4});
    require_shape(k.a[4], b, {poses, blocks, 10});
    require_shape(k.a[5], i, {poses, blocks, 5});
    require_shape(k.a[6], b, {poses, blocks, 5});
    require_shape(k.a[7], i, {poses, blocks});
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
};

struct NaRotamerTopologyStage : StageBase {
  template <template <Device> class Ops, Device D>
  static void run(const StageCtx& s) {
    using I = int32_t;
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
    score::na_torsion::potentials::NARotamerTopology<I, D> ctx{
        a0,
        in(1, {r}),
        in(2, {r}),
        in(3, {r}),
        a8,
        in(11, {t}),
        a4,
        in(5, {p, n}),
        in(10, {t, 5}),
        a6,
        in(7, {t, a6.size(2), -1}),
        in(9, {t, 10, 4}),
        out(0, {r}),
        out(1, {r}),
        out(2, {r}),
        out(3, {r, 10, 4}),
        out(4, {r, 10, 4}),
        out(5, {r, 10}),
        out(7, {r, 5}),
        out(6, {r, 5})};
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

// ---------------------------------------------------------------------------
// Constraint Torsion
// ---------------------------------------------------------------------------
template <bool DoublePrecision = false>
struct TorsionKernel : KernelBase {
  static constexpr uint8_t zero_mask(Device, DType) { return 0; }

  template <template <Device> class Ops, Device D, typename Real>
  static void run(const KernelCtx& k) {
    check(k.a.size() == 1, "constraint torsion expects one coordinate operand");
    Views<D> in{k.a};
    auto xyz = in.template v<Vec<Real, 3>, 2>(0, {-1, 4});
    auto count = xyz.size(0);
    auto dt = ElemSpec<Real>::dtype;
    require_shape(k.energy, dt, {count});
    if (k.gradient) require_shape(*k.gradient, dt, {count, 4, 3});
    k.prepare();
    auto value = ref_view<Real, 1, D>(k.energy);
    TView<Vec<Real, 3>, 2, D> deriv{};
    if (k.gradient) deriv = ref_view<Vec<Real, 3>, 2, D>(*k.gradient);
    ContextManager ctx;
    score::constraint::potentials::
        launch_torsion_angle_native<DoublePrecision, Ops, D, Real>(
            ctx, xyz, value, deriv, k.gradient != nullptr);
  }
};
using ConstraintTorsionKernel = TorsionKernel<false>;
using PreciseTorsionKernel = TorsionKernel<true>;

}  // namespace tmol::kernels
