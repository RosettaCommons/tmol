#pragma once

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/count_pair.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/tile_atom_pair_evaluation.hh>
#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/matrix.hh>

namespace tmol {
namespace score {
namespace common {

// A potential returns one value and radial derivative per channel. The
// traversal handles distance cutoffs, count-pair separation and Cartesian
// gradients for whole poses, block pairs and sparse rotamers.
template <typename Real, int Channels>
struct AtomPairResult {
  tmol::portable::array<Real, Channels> energy;
  tmol::portable::array<Real, Channels> derivative;
};

template <
    bool Weighted,
    bool Charged,
    tmol::Device D,
    typename GradReal,
    typename Real,
    int Channels,
    typename Weights,
    typename GradientView>
TMOL_DEVICE_FUNC void add_pair_gradient(
    int atom1,
    int atom2,
    Real dist,
    TMOL_THREAD tmol::portable::Vec<Real, 3> const& delta,
    TMOL_THREAD tmol::portable::array<Real, Channels> const& radial_derivatives,
    TMOL_THREAD Weights const& weights,
    GradientView gradients,
    Real scale = Real(1)) {
  if (dist == 0) return;
  // Preserve the established rounding for each parameter layout.
  auto const unit = Charged ? delta * (Real(1) / dist) : delta / dist;
  // Backward contracts all channels into one atom gradient. The forward
  // derivative path retains an independent gradient for each channel.
#pragma unroll
  for (int t = 0; t < (Weighted ? 1 : Channels); ++t) {
    Real radial = radial_derivatives[t];
    if constexpr (Weighted) {
      radial *= weights[0];
#pragma unroll
      for (int k = 1; k < Channels; ++k)
        radial += weights[k] * radial_derivatives[k];
      radial *= scale;
    }
    // Skip all three components together to avoid a branch per atomic add.
    if (radial == 0) continue;
    auto const force = radial * unit;
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
      accumulate_grad<D, GradReal>::add(gradients[t][atom1][axis], force[axis]);
      accumulate_grad<D, GradReal>::add(
          gradients[t][atom2][axis], -force[axis]);
    }
  }
}

template <typename Real, class Tables, int Channels>
struct AtomPairScoringData {
  struct Residue {
    int block_type, rot_coord_offset, n_atoms, n_conn;
    TMOL_SHARED_PTR(Real) coords;
    TMOL_DEVICE_PTR(typename Tables::Atom) params;
    TMOL_SHARED_PTR(unsigned char) path_dist;
  };
  Residue r1, r2;
  int min_separation;
  TMOL_SHARED_PTR(unsigned char) conn_seps;
  typename Tables::GlobalParams global_params;
  tmol::portable::array<Real, Channels> totals;
};

template <
    PairEvaluationMode Mode,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    class Potential,
    typename Ctx,
    typename Shared,
    typename PoseAccum>
TMOL_DEVICE_FUNC inline void evaluate_atom_pair_block(
    TMOL_THREAD Ctx const& ctx,
    TMOL_SHARED_REF(Shared) shared,
    int cta,
    PoseAccum cpu_pose_accum,
    WorkgroupLane<D> lane = {},
    int pair_shard = 0,
    int pair_shards = 1) {
  using Real = typename Ctx::Scalar;
  using Data =
      AtomPairScoringData<Real, typename Ctx::Tables, Potential::channels>;
  constexpr int nt = Shared::nt;
  constexpr int TileSize = atom_pair_tile_size;
  BlockPair pair;
  constexpr int channels = Potential::channels;
  constexpr bool derivatives = Mode != PairEvaluationMode::Energy;
  constexpr bool weighted = Mode == PairEvaluationMode::Backward;
  using Scores = tmol::portable::array<Real, channels>;
  Scores weights{};
  if (!pair.load<Mode>(ctx, cta, weights)) return;

  auto const gradients = ctx.dV_dcoords;
  Data data{};
  using Residue = typename Data::Residue;
  bool const crossover_3full = pair.crossover_3full(ctx);
  count_pair::prepare<DeviceDispatch, D, nt>(ctx, pair, data, shared.m, lane);
  data.global_params = ctx.params.global_params[0];
  data.r1.coords = shared.m.coords1;
  data.r2.coords = shared.m.coords2;
  data.r1.path_dist = shared.m.path_dist1;
  data.r2.path_dist = shared.m.path_dist2;

  auto load_tile = [&](int,
                       int start,
                       int count,
                       TMOL_THREAD Residue& res,
                       TMOL_SHARED_PTR(int const) conn_ats) {
    res.coords = common::load_tile_coords<DeviceDispatch, D, nt>(
        res.coords, ctx.rot_coords, res.rot_coord_offset + start, count, lane);
    if constexpr (Ctx::charged)
      res.params = &ctx.params.charges[res.block_type][start];
    else
      res.params = &ctx.params.atom_types[res.block_type][start];
    count_pair::load_paths<DeviceDispatch, D, nt, TileSize>(
        ctx.params.paths, res, conn_ats, start, count, lane);
  };
  auto const intra_paths = [&]() {
    if constexpr (Ctx::charged)
      return ctx.params.intra_paths;
    else
      return ctx.params.paths;
  }();
  auto parameter = [&](TMOL_THREAD Residue const& res,
                       int i) -> decltype(auto) {
    if constexpr (Ctx::charged)
      return res.params[i];
    else
      return ctx.params
          .type_params[res.params[i * ctx.params.atom_types.stride(1)]];
  };
  auto evaluate_tile = [=](TMOL_THREAD Data& tile,
                           int start1,
                           int start2,
                           bool intra) {
    auto score_in_range =
        [&](int offset1,
            int offset2,
            int i,
            int j,
            TMOL_THREAD Data const& atoms,
            Real dist2,
            TMOL_THREAD tmol::portable::Vec<Real, 3> const& delta) {
          int const separation =
              intra ? intra_paths[atoms.r1.block_type][offset1 + i][offset2 + j]
                    : count_pair::interres_separation<TileSize>(
                          atoms, i, j, crossover_3full);
          if (separation < 4) return Scores{};
          Real const dist = tmol::portable::math::sqrt(dist2);
          auto const result = Potential::template evaluate<derivatives, Real>(
              dist,
              separation,
              parameter(atoms.r1, i),
              parameter(atoms.r2, j),
              atoms.global_params);
          if (derivatives) {
            add_pair_gradient<
                weighted,
                Ctx::charged,
                D,
                typename Ctx::GradientReal>(
                atoms.r1.rot_coord_offset + offset1 + i,
                atoms.r2.rot_coord_offset + offset2 + j,
                dist,
                delta,
                result.derivative,
                weights,
                gradients);
          }
          return weighted ? Scores{} : result.energy;
        };
    auto score = [&](int offset1,
                     int offset2,
                     int i,
                     int j,
                     TMOL_THREAD Data const& atoms) {
      // Keep the cutoff test in the inner loop even when the compiler
      // chooses to call the potential and separation logic out of line.
      auto const delta = coord_from_shared(atoms.r1.coords, i)
                         - coord_from_shared(atoms.r2.coords, j);
      Real const dist2 = delta.squaredNorm();
      Real const cutoff = atoms.global_params.max_dis;
      if (derivatives ? dist2 >= cutoff * cutoff : dist2 > cutoff * cutoff)
        return Scores{};
      return score_in_range(offset1, offset2, i, j, atoms, dist2, delta);
    };
    auto evaluate = [&](int tid) {
      Scores sum = evaluate_atom_pairs<TileSize, Scores>(
          tid + pair_shard * nt,
          nt * pair_shards,
          start1,
          start2,
          intra,
          tile,
          score);
#pragma unroll
      for (int t = 0; t < channels; ++t) tile.totals[t] += sum[t];
    };
    DeviceDispatch<D>::template for_each_in_workgroup<nt>(evaluate, lane);
  };

  tile_evaluate_rot_pair<DeviceDispatch, D, TileSize>(
      pair, data, shared.m, load_tile, evaluate_tile, lane);

  if constexpr (Mode != PairEvaluationMode::Backward) {
    auto reduce_energies = [&](int tid) {
      auto const totals =
          reduce_pair_scores<DeviceDispatch, D, nt>(data.totals, shared, lane);
      if (tid != 0) return;
#pragma unroll
      for (int term = 0; term < channels; ++term) {
        if constexpr (Ctx::is_rotamer) {
          ctx.output[term][cta] = totals[term];
        } else {
          int const p = pair.pose;
          if (ctx.output_block_pair_energies) {
            ctx.output[term][p][pair.block1][pair.block2] = totals[term];
          } else if constexpr (D == tmol::Device::CPU && !Ctx::charged) {
            cpu_pose_accum[channels * p + term] += totals[term];
          } else {
            accumulate<D, Real>::add(ctx.output[term][p][0][0], totals[term]);
          }
        }
      }
    };
    DeviceDispatch<D>::template for_each_in_workgroup<nt>(
        reduce_energies, lane);
  }
}

}  // namespace common
}  // namespace score
}  // namespace tmol
