#pragma once
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tuple>
#include <optional>
#include <tmol/score/common/segmented_scan_workspace.hh>

#include <tmol/utility/portable/reduce_ops.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/utility/portable/math.hh>
#include <tmol/numeric/bspline_compiled/bspline_kernel.hh>
#include <tmol/score/common/geom.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace tmol::pack::rotamer::dunbrack {
template <typename... Message>
inline void sampling_require(bool valid, Message const&... message) {
  if (!valid) {
    std::ostringstream text;
    (text << ... << message);
    throw std::runtime_error(text.str());
  }
}

using tmol::portable::Vec;

// Immutable views of library, molecular topology and requested sampling.
// Unused legacy ABI arguments remain in f, outside this scientific contract.
template <typename Real, typename Int, Device D>
struct DunbrackSamplingInputs {
  TView<Vec<Real, 3>, 1, D> coords;
  TView<Real, 3, D> rotameric_prob_tables;
  TView<Vec<int64_t, 2>, 1, D> rotprob_table_sizes, rotprob_table_strides;
  TView<Real, 3, D> rotameric_mean_tables, rotameric_sdev_tables;
  TView<Vec<int64_t, 2>, 1, D> rotmean_table_sizes, rotmean_table_strides;
  TView<Int, 1, D> rotameric_meansdev_tableset_offsets;
  TView<Vec<Real, 2>, 1, D> rotameric_bb_start, rotameric_bb_step;
  TView<Vec<Real, 2>, 1, D> rotameric_bb_periodicity, rotameric_bb_source_start;
  TView<bool, 1, D> rotameric_bb_is_mirrored;
  TView<int64_t, 1, D> n_rotamers_for_tableset;
  TView<Int, 1, D> n_rotamers_for_tableset_offsets;
  TView<int64_t, 3, D> sorted_rotamer_2_rotamer;
  TView<Int, 1, D> nchi_for_tableset, ndihe_for_res, dihedral_offset_for_res;
  TView<Vec<Int, 4>, 1, D> dihedral_atom_inds;
  TView<Int, 2, D> bubl_and_rottable_set_for_buildable_restype,
      chi_expansion_for_buildable_restype;
  TView<Real, 3, D> non_dunbrack_expansion_for_buildable_restype;
  TView<Int, 2, D> non_dunbrack_expansion_counts_for_buildable_restype;
  TView<Real, 1, D> prob_cumsum_limit_for_buildable_restype;
  TView<Int, 1, D> nchi_for_buildable_restype;
};

template <typename Real, typename Int, Device D>
struct DunbrackSamplingPlan {
  TView<Real, 1, D> backbone_dihedrals;
  TView<Int, 1, D> n_expansions_for_brt;
  TView<Int, 2, D> expansion_dim_prods_for_brt;
  TView<Int, 1, D> n_rotamers_to_build_per_brt;
};

// Possible counts/offsets are prepared from host library metadata first.
// The staged adapter still supplies boundaries, keep, count_prefix and
// count_workspace. Neither eager nor staged sampling reads these four slots.
template <typename Real, typename Int, Device D>
struct DunbrackSamplingScratch {
  TView<Int, 1, D> n_possible_rotamers_per_brt, possible_rotamer_offset_for_brt;
  TView<Int, 1, D> brt_for_possible_rotamer, boundaries;
  TView<Real, 1, D> rotamer_probability, probability_prefix;
  TView<Int, 1, D> keep, count_prefix;
  score::common::SegmentedScanWorkspace<Real, D> probability_workspace;
  score::common::SegmentedScanWorkspace<Int, D> count_workspace;
};

template <
    template <tmol::Device> class Dispatch,
    tmol::Device D,
    typename Real,
    typename Int,
    template <typename, size_t, tmol::Device> class Pack,
    typename Context>
// One canonical sampling implementation; execution primitives, buffer ownership
// and context are supplied by the frontend. The eager f entry returns dynamic
// output sizes after checked prefix scans synchronize their totals to the host.
struct NativeDunbrackChiSampler {
  LAUNCH_BOX_32
  using ProbabilityWorkspace =
      score::common::OwnedSegmentedScanWorkspace<Real, D, Pack>;
  using Inputs = DunbrackSamplingInputs<Real, Int, D>;
  using Plan = DunbrackSamplingPlan<Real, Int, D>;
  using Scratch = DunbrackSamplingScratch<Real, Int, D>;

  using TableLayout = TView<Vec<int64_t, 2>, 1, D>;
  using GridAxes = TView<Vec<Real, 2>, 1, D>;
  using Indices = TView<Int, 1, D>;
  using Values = TView<Real, 1, D>;
  using IndexMatrix = TView<Int, 2, D>;
  using Tables = TView<Real, 3, D>;

  template <typename Fn>
  static void forall(Context& mgr, int n, Fn fn) {
    Dispatch<D>::template forall<launch_t>(mgr, n, fn);
  }

  // No allocation or host synchronization; frontends own all buffers/scratch.
  static void prepare_sampling_plan(
      Context& mgr,
      Inputs const& in,
      Plan const& plan,
      Scratch const& scratch) {
    sampling_require(
        in.rotameric_bb_is_mirrored.size(0) == in.rotameric_bb_start.size(0),
        "Dunbrack reflection metadata must cover every table set");
    sampling_require(
        in.rotameric_bb_source_start.size(0) == in.rotameric_bb_start.size(0),
        "Dunbrack source origins must cover every table set");
    compute_backbone_dihedrals(
        mgr,
        in.coords,
        in.ndihe_for_res,
        in.dihedral_offset_for_res,
        in.dihedral_atom_inds,
        plan.backbone_dihedrals);
    map_from_rotamer_index_to_brt(
        mgr,
        scratch.possible_rotamer_offset_for_brt,
        scratch.brt_for_possible_rotamer);
    interpolate_probabilities_for_possible_rotamers(
        mgr,
        in.rotameric_prob_tables,
        in.rotprob_table_sizes,
        in.rotprob_table_strides,
        in.rotameric_bb_start,
        in.rotameric_bb_step,
        in.rotameric_bb_periodicity,
        in.rotameric_bb_source_start,
        in.rotameric_bb_is_mirrored,
        in.n_rotamers_for_tableset_offsets,
        in.sorted_rotamer_2_rotamer,
        in.bubl_and_rottable_set_for_buildable_restype,
        scratch.brt_for_possible_rotamer,
        scratch.possible_rotamer_offset_for_brt,
        plan.backbone_dihedrals,
        scratch.rotamer_probability);
    determine_n_base_rotamers_to_build_into(
        mgr,
        in.prob_cumsum_limit_for_buildable_restype,
        scratch.n_possible_rotamers_per_brt,
        scratch.possible_rotamer_offset_for_brt,
        scratch.rotamer_probability,
        plan.n_rotamers_to_build_per_brt,
        scratch.probability_prefix,
        scratch.probability_workspace);
    count_expanded_rotamers(
        mgr,
        in.nchi_for_buildable_restype,
        in.bubl_and_rottable_set_for_buildable_restype,
        in.nchi_for_tableset,
        in.chi_expansion_for_buildable_restype,
        in.non_dunbrack_expansion_counts_for_buildable_restype,
        plan.n_expansions_for_brt,
        plan.expansion_dim_prods_for_brt,
        plan.n_rotamers_to_build_per_brt);
  }

  static void emit_samples(
      Context& mgr,
      Inputs const& in,
      Plan const& plan,
      Indices offsets,
      Indices brt,
      Indices /* staged boundary workspace */,
      TView<Real, 2, D> chi) {
    map_from_rotamer_index_to_brt(mgr, offsets, brt);
    sample_chi_for_rotamers(
        mgr,
        in.rotameric_mean_tables,
        in.rotameric_sdev_tables,
        in.rotmean_table_sizes,
        in.rotmean_table_strides,
        in.rotameric_meansdev_tableset_offsets,
        in.rotameric_bb_start,
        in.rotameric_bb_step,
        in.rotameric_bb_periodicity,
        in.rotameric_bb_source_start,
        in.rotameric_bb_is_mirrored,
        in.sorted_rotamer_2_rotamer,
        in.nchi_for_tableset,
        in.bubl_and_rottable_set_for_buildable_restype,
        in.chi_expansion_for_buildable_restype,
        in.non_dunbrack_expansion_for_buildable_restype,
        in.nchi_for_buildable_restype,
        plan.backbone_dihedrals,
        offsets,
        brt,
        plan.n_expansions_for_brt,
        in.n_rotamers_for_tableset_offsets,
        plan.expansion_dim_prods_for_brt,
        chi);
  }

  static void compute_backbone_dihedrals(
      Context& mgr,
      TView<Vec<Real, 3>, 1, D> coords,
      Indices ndihe_for_res,
      Indices dihedral_offset_for_res,
      TView<Vec<Int, 4>, 1, D> dihedral_atom_inds,
      Values backbone_dihedrals) {
    forall(mgr, dihedral_offset_for_res.size(0), [=] TMOL_DEVICE_FUNC(int b) {
      for (int di = 0; di < ndihe_for_res[b]; ++di) {
        int const i = dihedral_offset_for_res[b] + di;
        auto const& a = dihedral_atom_inds[i];
        backbone_dihedrals[i] =
            a[0] >= 0 && a[1] >= 0 && a[2] >= 0 && a[3] >= 0
                ? score::common::dihedral_angle<Real>::V(
                      coords[a[0]], coords[a[1]], coords[a[2]], coords[a[3]])
                : std::numeric_limits<Real>::quiet_NaN();
      }
    });
  }

  static TMOL_HOST_DEVICE_FUNC void backbone_lookup_coordinate(
      Real dihedral,
      Real start,
      Real source_start,
      Real step,
      Real period,
      Real& coordinate,
      Int& bin,
      bool mirrored,
      Int axis) {
    auto wrap = [](Real v, Real p) {
      while (v < 0) v += p;
      while (v >= p) v -= p;
      return v;
    };
    // Missing terminal torsions use the source library's neutral angles.
    if (dihedral != dihedral)
      dihedral = axis == 0 ? Real(-M_PI / 3.0) : Real(M_PI / 3.0);
    else if (mirrored)
      dihedral = -dihedral;
    coordinate =
        wrap(dihedral - (mirrored ? source_start : start), period) / step;
    Int const n_bins = Int(period / step + Real(0.5));
    if (coordinate >= n_bins) coordinate = 0;
    bin = Int(coordinate);
    if (mirrored) {
      // Reflect source cell (origin - k) mod n_bins before flooring.
      Int const origin = Int(std::round(-(source_start + start) / step));
      coordinate = wrap(Real(origin) - coordinate, Real(n_bins));
      bin = (origin - bin) % n_bins;
      if (bin < 0) bin += n_bins;
    }
  }

  static TMOL_HOST_DEVICE_FUNC Int checked_count_product(Int a, Int b) {
    if (a < 0 || b < 0) return -1;
    if constexpr (sizeof(Int) < sizeof(int64_t)) {
      int64_t const product = int64_t(a) * int64_t(b);
      return product > std::numeric_limits<Int>::max() ? Int(-1) : Int(product);
    } else {
      return (b != 0 && a > std::numeric_limits<Int>::max() / b) ? Int(-1)
                                                                 : a * b;
    }
  }

  static Int checked_count_offsets(
      Context& mgr, Indices counts, Indices offsets) {
    sampling_require(
        counts.size(0) == offsets.size(0),
        "Dunbrack count/offset shape mismatch");
    if (counts.size(0) == 0) return 0;
    auto add = [] TMOL_DEVICE_FUNC(Int a, Int b) -> Int {
      return (a < 0 || b < 0 || a > std::numeric_limits<Int>::max() - b)
                 ? Int(-1)
                 : a + b;
    };
    Int const total = Dispatch<D>::template scan_and_return_total<
        tmol::portable::scan_type::exclusive>(
        mgr, counts.data(), offsets.data(), counts.size(0), add);
    sampling_require(
        total >= 0,
        "Dunbrack sampling count exceeds index capacity ",
        std::numeric_limits<Int>::max(),
        " or contains a negative count");
    return total;
  }

  // Dynamic allocation barrier shared by host and eager execution.
  static Int checked_sample_offsets(
      Context& mgr,
      Indices counts,
      Indices offsets,
      int64_t max_samples_per_restype) {
    Int const n_rotamers = checked_count_offsets(mgr, counts, offsets);
    if (max_samples_per_restype > 0 && n_rotamers > max_samples_per_restype) {
      Int const maximum = Dispatch<D>::reduce(
          mgr, counts.data(), counts.size(0), portable::maximum_t<Int>());
      sampling_require(
          maximum <= max_samples_per_restype,
          "Sampling budget ",
          max_samples_per_restype,
          " cannot fit the required ",
          maximum,
          " Dunbrack library/extra-chi states");
    }
    return n_rotamers;
  }

  using Counts = Pack<Int, 1, D>;
  using Samples = Pack<Real, 2, D>;
  static std::tuple<Counts, Counts, Counts, Samples>
  f(Context& mgr,
    TView<Vec<Real, 3>, 1, D> coords,
    Tables probs,
    TableLayout prob_sizes,
    TableLayout prob_strides,
    Tables means,
    Tables deviations,
    TableLayout mean_sizes,
    TableLayout mean_strides,
    Indices chi_offsets,
    GridAxes start,   // ntable-set entries
    GridAxes step,    // ntable-set entries
    GridAxes period,  // ntable-set entries
    GridAxes source_start,
    TView<bool, 1, D> mirrored,
    TView<Real, 4, D> /*semirotameric_tables*/,              // n-semirot-tabset
    TView<Vec<int64_t, 3>, 1, D> /*semirot_table_sizes*/,    // n-semirot-tabset
    TView<Vec<int64_t, 3>, 1, D> /*semirot_table_strides*/,  // n-semirot-tabset
    TView<Vec<Real, 3>, 1, D> /*semirot_start*/,             // n-semirot-tabset
    TView<Vec<Real, 3>, 1, D> /*semirot_step*/,              // n-semirot-tabset
    TView<Vec<Real, 3>, 1, D> /*semirot_periodicity*/,       // n-semirot-tabset
    Indices /*rotameric_rotind2tableind*/,
    Indices /*semirotameric_rotind2tableind*/,
    Indices /*all_chi_rotind2tableind*/,
    Indices /*all_chi_rotind2tableind_offsets*/,
    TView<int64_t, 1, D> n_rotamers_for_tableset,
    Indices table_offsets,
    TView<int64_t, 3, D> ranks,
    Indices nchi_for_tableset,
    IndexMatrix /*rotwells*/,
    Indices ndihe_for_res,                        // nbubl x 1
    Indices dihedral_offset_for_res,              // nbubl x 1
    TView<Vec<Int, 4>, 1, D> dihedral_atom_inds,  // ndihe x 4

    IndexMatrix residue_and_table,
    IndexMatrix expand,
    Tables extra_samples,
    IndexMatrix extra_counts,
    Values limits,
    Indices chi_counts,  // inc. hydroxyl chi, e.g.
    int64_t max_samples_per_restype) {
    Int const n_brt = residue_and_table.size(0);
    if (n_brt == 0) {
      auto empty_i = Counts::zeros(0);
      return {empty_i, empty_i, empty_i, Samples::zeros({0, 0})};
    }
    Inputs in = {
        coords,
        probs,
        prob_sizes,
        prob_strides,
        means,
        deviations,
        mean_sizes,
        mean_strides,
        chi_offsets,
        start,
        step,
        period,
        source_start,
        mirrored,
        n_rotamers_for_tableset,
        table_offsets,
        ranks,
        nchi_for_tableset,
        ndihe_for_res,
        dihedral_offset_for_res,
        dihedral_atom_inds,
        residue_and_table,
        expand,
        extra_samples,
        extra_counts,
        limits,
        chi_counts};
    auto possible_counts = Counts::empty(n_brt);
    auto possible_offsets = Counts::empty(n_brt);
    determine_n_possible_rots(
        mgr, residue_and_table, n_rotamers_for_tableset, possible_counts.view);
    Int const n_possible =
        checked_count_offsets(mgr, possible_counts.view, possible_offsets.view);
    Int const max_n_chi = Dispatch<D>::reduce(
        mgr, chi_counts.data(), n_brt, portable::maximum_t<Int>());
    auto backbone = Pack<Real, 1, D>::empty(ndihe_for_res.size(0) * 2);
    auto expansions = Counts::empty(n_brt);
    auto products = Pack<Int, 2, D>::empty({n_brt, max_n_chi});
    auto counts = Counts::empty(n_brt);
    Plan plan = {backbone.view, expansions.view, products.view, counts.view};
    {
      auto possible_brt = Counts::empty(n_possible);
      auto probability = Pack<Real, 1, D>::empty(n_possible);
      auto probability_prefix = Pack<Real, 1, D>::empty(n_possible);
      ProbabilityWorkspace probability_ws(n_possible, n_brt);
      Scratch scratch = {
          possible_counts.view,
          possible_offsets.view,
          possible_brt.view,
          {},
          probability.view,
          probability_prefix.view,
          {},
          {},
          probability_ws.views(),
          {}};
      prepare_sampling_plan(mgr, in, plan, scratch);
    }
    auto offsets = Counts::empty(n_brt);
    Int const n_rotamers = checked_sample_offsets(
        mgr, counts.view, offsets.view, max_samples_per_restype);
    auto brt = Counts::empty(n_rotamers);
    auto chi = Samples::empty({n_rotamers, max_n_chi});
    emit_samples(mgr, in, plan, offsets.view, brt.view, {}, chi.view);
    return {counts, offsets, brt, chi};
  }

  static void determine_n_possible_rots(
      Context& mgr,
      IndexMatrix residue_and_table,
      TView<int64_t, 1, D> n_rotamers_for_tableset,
      Indices possible_counts) {
    Int const n_brt = residue_and_table.size(0);
    assert(possible_counts.size(0) == n_brt);
    forall(mgr, n_brt, [=] TMOL_DEVICE_FUNC(int brt) {
      Int const t = residue_and_table[brt][1];
      // Libraryless residues expand a single base rotamer.
      int64_t const count = t < 0 ? 1 : n_rotamers_for_tableset[t];
      possible_counts[brt] =
          count < 0 || count > std::numeric_limits<Int>::max() ? Int(-1)
                                                               : Int(count);
    });
  }

  static void fill_in_brt_for_possrots(
      Context& mgr, Indices possible_offsets, Indices possible_brt) {
    map_from_rotamer_index_to_brt(mgr, possible_offsets, possible_brt);
  }

  // Probability, mean and deviation tables share the same cubic interpolation.
  static TMOL_HOST_DEVICE_FUNC Real interpolate(
      Tables tables,
      TableLayout sizes,
      TableLayout strides,
      Int index,
      Vec<Real, 2> const& point) {
    TensorAccessor<Real, 2, D> slice(
        tables.data() + index * tables.stride(0),
        sizes[index].data(),
        strides[index].data());
    using Spline = tmol::numeric::bspline::ndspline_kernel<2, 3, D, Real, Int>;
    return score::common::get<0>(
        Spline::template interpolate<false>(slice, point));
  }

  // Sorted rank omits strained rotamers; prob and chi use the same lookup.
  struct BackboneGrid {
    GridAxes start, source, step, period;
    TView<bool, 1, D> mirrored;
    Values angles;
    Indices offsets;
    TView<int64_t, 3, D> ranks;

    TMOL_HOST_DEVICE_FUNC int64_t
    lookup(int residue, int table, int rank, Vec<Real, 2>& point) const {
      Vec<Int, 2> bin;
      for (int i = 0; i < 2; ++i)
        backbone_lookup_coordinate(
            angles[2 * residue + i],
            start[table][i],
            source[table][i],
            step[table][i],
            period[table][i],
            point[i],
            bin[i],
            mirrored[table],
            i);
      return ranks[bin[0]][bin[1]][offsets[table] + rank];
    }
  };

  static void interpolate_probabilities_for_possible_rotamers(
      Context& mgr,
      Tables probs,
      TableLayout sizes,
      TableLayout strides,
      GridAxes start,
      GridAxes step,
      GridAxes period,
      GridAxes source,
      TView<bool, 1, D> mirrored,
      Indices offsets,
      TView<int64_t, 3, D> ranks,
      IndexMatrix residue_and_table,
      Indices possible_brt,
      Indices possible_offsets,
      Values angles,
      Values probabilities) {
    BackboneGrid grid = {
        start, source, step, period, mirrored, angles, offsets, ranks};
    forall(mgr, possible_brt.size(0), [=] TMOL_DEVICE_FUNC(int pr) {
      int const brt = possible_brt[pr];
      int const bbi = residue_and_table[brt][0], t = residue_and_table[brt][1];
      if (t < 0) {
        probabilities[pr] = 1.0;
        return;
      }
      Vec<Real, 2> bbdihe;
      auto const phys = grid.lookup(bbi, t, pr - possible_offsets[brt], bbdihe);
      probabilities[pr] = interpolate(
          probs, sizes, strides, Int(phys + grid.offsets[t]), bbdihe);
    });
  }

  static void determine_n_base_rotamers_to_build(
      Context& mgr,
      Values limits,
      Indices possible_counts,
      Indices possible_brt,
      Indices possible_offsets,
      Values probabilities,
      Indices rotamer_counts) {
    int const count = probabilities.size(0);
    assert(possible_brt.size(0) == count);
    auto probability_prefix = Pack<Real, 1, D>::empty(count);
    ProbabilityWorkspace probability_ws(count, possible_offsets.size(0));
    determine_n_base_rotamers_to_build_into(
        mgr,
        limits,
        possible_counts,
        possible_offsets,
        probabilities,
        rotamer_counts,
        probability_prefix.view,
        probability_ws.views());
  }

  static void determine_n_base_rotamers_to_build_into(
      Context& mgr,
      Values limits,
      Indices possible_counts,
      Indices possible_offsets,
      Values probabilities,
      Indices rotamer_counts,
      Values prefix,
      score::common::SegmentedScanWorkspace<Real, D> probability_workspace) {
    int const n_brt = rotamer_counts.size(0);
    assert(limits.size(0) == n_brt && possible_offsets.size(0) == n_brt);
    // Reassociation can move a prefix across the cutoff.
    Dispatch<D>::template segmented_scan_into<
        tmol::portable::scan_type::exclusive>(
        mgr,
        probabilities.data(),
        possible_offsets.data(),
        prefix.data(),
        probabilities.size(0),
        n_brt,
        tmol::portable::plus_t<Real>(),
        Real(0),
        probability_workspace);
    // Only the final count is needed. Test every prefix: interpolated
    // probabilities need not be positive, so a binary search is incorrect.
    forall(mgr, n_brt, [=] TMOL_DEVICE_FUNC(int brt) {
      Int count = 0, offset = possible_offsets[brt];
      auto const limit = limits[brt];
      for (Int i = 0; i < possible_counts[brt]; ++i)
        count += prefix[offset + i] <= limit;
      rotamer_counts[brt] = count;
    });
  }

  static Int count_expanded_rotamers(
      Context& mgr,
      Indices chi_counts,
      IndexMatrix residue_and_table,
      Indices nchi_for_tableset,
      IndexMatrix expand,
      IndexMatrix extra_counts,
      Indices expansions,
      IndexMatrix products,
      Indices rotamer_counts,
      std::optional<Indices> rotamer_offsets = std::nullopt) {
    int const n_brt = chi_counts.size(0);
    assert(
        residue_and_table.size(0) == n_brt && expand.size(0) == n_brt
        && expansions.size(0) == n_brt && products.size(0) == n_brt
        && rotamer_counts.size(0) == n_brt);
    forall(mgr, n_brt, [=] TMOL_DEVICE_FUNC(int brt) {
      Int const nchi = chi_counts[brt], t = residue_and_table[brt][1];
      Int const n_dun_chi = t < 0 ? 0 : nchi_for_tableset[t];
      Int n_expansions = 1;
      for (int ii = nchi - 1; ii >= n_dun_chi; --ii) {
        products[brt][ii] = n_expansions;
        if (Int const c = extra_counts[brt][ii]; c != 0)
          n_expansions = checked_count_product(n_expansions, c);
      }
      for (int ii = n_dun_chi - 1; ii >= 0; --ii) {
        products[brt][ii] = n_expansions;
        if (expand[brt][ii])
          n_expansions = checked_count_product(n_expansions, Int(3));
      }
      expansions[brt] = n_expansions;
      rotamer_counts[brt] =
          checked_count_product(rotamer_counts[brt], n_expansions);
    });
    return rotamer_offsets
               ? checked_count_offsets(mgr, rotamer_counts, *rotamer_offsets)
               : 0;
  }

  static void map_from_rotamer_index_to_brt(
      Context& mgr, Indices rotamer_offsets, Indices brt_for_rotamer) {
    constexpr int lanes = launch_t::sm_ptx::nt;
    int const n_brt = rotamer_offsets.size(0), total = brt_for_rotamer.size(0);
    Dispatch<D>::template foreach_workgroup<launch_t>(
        mgr, n_brt, [=] TMOL_DEVICE_FUNC(int brt) {
          int const start = rotamer_offsets[brt];
          int const end = brt + 1 < n_brt ? rotamer_offsets[brt + 1] : total;
          Dispatch<D>::template for_each_in_workgroup<lanes>(
              [=] TMOL_DEVICE_FUNC(int lane) {
                for (int64_t i = int64_t(start) + lane; i < end; i += lanes)
                  brt_for_rotamer[i] = brt;
              });
        });
  }

  static void sample_chi_for_rotamers(
      Context& mgr,
      Tables means,
      Tables sdevs,
      TableLayout sizes,
      TableLayout strides,
      Indices chi_offsets,
      GridAxes start,
      GridAxes step,
      GridAxes period,
      GridAxes source,
      TView<bool, 1, D> mirrored,
      TView<int64_t, 3, D> ranks,
      Indices nchi_for_tableset,
      IndexMatrix residue_and_table,
      IndexMatrix expand,
      Tables extra_samples,
      Indices chi_counts,
      Values angles,
      Indices rotamer_offsets,
      Indices brt_for_rotamer,
      Indices expansions,
      Indices offsets,
      IndexMatrix products,
      TView<Real, 2, D> chi_for_rotamers) {
    int const max_n_chi = chi_for_rotamers.size(1);
    BackboneGrid grid = {
        start, source, step, period, mirrored, angles, offsets, ranks};
    forall(mgr, chi_for_rotamers.size(0), [=] TMOL_DEVICE_FUNC(int rotamer) {
      int const brt = brt_for_rotamer[rotamer];
      int const res = residue_and_table[brt][0], t = residue_and_table[brt][1];
      int const local = rotamer - rotamer_offsets[brt], n_exp = expansions[brt];
      int remainder = local % n_exp;
      Vec<Real, 2> bbdihe{Real(0), Real(0)};
      Int const n_dun_chi = t >= 0 ? nchi_for_tableset[t] : 0;
      Int const n_chi = chi_counts[brt];
      Int const rot_table_start =
          t >= 0 ? n_dun_chi * grid.lookup(res, t, local / n_exp, bbdihe)
                       + chi_offsets[t]
                 : 0;
      for (int ii = 0; ii < n_chi; ++ii) {
        int const radix = products[brt][ii], choice = remainder / radix;
        remainder %= radix;
        Real ii_chi;
        if (ii < n_dun_chi) {
          Int const idx = rot_table_start + ii;
          ii_chi = interpolate(means, sizes, strides, idx, bbdihe);
          if (expand[brt][ii] && choice != 1) {
            Real const sdev = interpolate(sdevs, sizes, strides, idx, bbdihe);
            if (choice == 0)
              ii_chi -= sdev;
            else if (choice == 2)
              ii_chi += sdev;
          }
        } else {
          ii_chi = extra_samples[brt][ii][choice];
        }
        chi_for_rotamers[rotamer][ii] = ii_chi;
      }
      for (int ii = n_chi; ii < max_n_chi; ++ii)
        chi_for_rotamers[rotamer][ii] = Real(0);
    });
  }
};
}  // namespace tmol::pack::rotamer::dunbrack
