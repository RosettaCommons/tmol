#pragma once

// CPU, CUDA and Metal share the hydrogen-bond tile callbacks. The caller
// supplies view-backed state and allocates the workgroup's shared storage.

#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/reduce_ops.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/count_pair.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/tile_atom_pair_evaluation.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/hbond/potentials/hbond.hh>
#include <tmol/score/hbond/potentials/hbond_ctx.hh>
#include <tmol/utility/portable/device.hh>
#include <tmol/utility/portable/metal_view.hh>

namespace tmol {
namespace score {
namespace hbond {
namespace potentials {

enum : int { MAX_N_CONN = 12, TILE_SIZE = 32 };

using tmol::portable::Vec;
using tmol::score::common::accumulate;

using common::PairEvaluationMode;
using common::TilePairMode;

// Shared-memory block for one hbond workgroup.
//
// Hoisted to namespace scope so a kernel body can take it by reference rather
// than declare it inline. Metal permits `threadgroup` declarations only at
// kernel-entry scope, so the entry declares the storage and passes it down;
// CUDA and CPU are unaffected, since the caller declares it either way (via
// SHARED_MEMORY, which is __shared__ under nvcc and empty on the host).
template <typename Real, int TILE, int MAX_CONN, typename launch_t>
union HBondSharedMem {
  CTA_REAL_REDUCE_T_TYPEDEF;

#if !TMOL_PORTABLE_METAL
  // A union whose members have non-trivial default constructors needs one of
  // its own. Metal has no such member here -- the reduction storage is empty
  // on that backend -- and a `threadgroup` variable may not be constructed at
  // all: any initializer turns into a guarded dynamic initialization, which
  // the Metal linker has no runtime for.
  HBondSharedMem() {}
#endif
  HBondBlockPairSharedData<Real, TILE, MAX_CONN> m;
  CTA_REAL_REDUCE_T_VARIABLE;
};

template <typename Out, typename Ctx>
TMOL_HOST_DEVICE_FUNC Out hbond_score_weight(TMOL_THREAD Ctx const& ctx) {
#if !TMOL_PORTABLE_METAL
  if (ctx.score_weight) return Out(*ctx.score_weight);
#endif
  return Out(1);
}

namespace detail {
template <typename Real>
TMOL_HOST_DEVICE_FUNC bool within_hbond_cutoff(
    Vec<Real, 3> hydrogen, Vec<Real, 3> acceptor, Real cutoff) {
  return (hydrogen - acceptor).squaredNorm() < cutoff * cutoff;
}

#ifdef __CUDACC__
// A single warp can reject separated residues before loading connectivity,
// atom parameters and derivative data. Larger residues use the tile walker.
template <typename Ctx>
TMOL_DEVICE_FUNC bool has_hbond_contact(
    Ctx const& ctx, common::BlockPair const& p) {
  if (p.block1 == p.block2 || ctx.block_type_n_atoms[p.type1] > TILE_SIZE
      || ctx.block_type_n_atoms[p.type2] > TILE_SIZE)
    return true;
  bool contact = false;
  for_each_hbond_pair<32>(
      threadIdx.x,
      ctx.block_type_tile_n_donH[p.type1][0],
      ctx.block_type_tile_n_acc[p.type1][0],
      ctx.block_type_tile_n_donH[p.type2][0],
      ctx.block_type_tile_n_acc[p.type2][0],
      [&](bool first, int donor, int acceptor) {
        int const h = ctx.rot_coord_offset[first ? p.rot1 : p.rot2]
                      + ctx.block_type_tile_donH_inds[first ? p.type1 : p.type2]
                                                     [0][donor];
        int const a = ctx.rot_coord_offset[first ? p.rot2 : p.rot1]
                      + ctx.block_type_tile_acc_inds[first ? p.type2 : p.type1]
                                                    [0][acceptor];
        contact |= within_hbond_cutoff(
            ctx.rot_coords[h],
            ctx.rot_coords[a],
            ctx.global_params[0].max_ha_dis);
      });
  return __any_sync(0xffffffff, contact);
}
#endif
}  // namespace detail

// Whole poses and sparse rotamers use the same traversal and reduction order.
template <
    PairEvaluationMode Mode,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device Dev,
    TilePairMode PairMode = TilePairMode::InterAndIntra,
    typename Ctx,
    typename Shared>
TMOL_HOST_DEVICE_FUNC void hbond_evaluate_pair(
    TMOL_THREAD Ctx const& ctx,
    TMOL_SHARED_REF(Shared) shared,
    int cta,
    WorkgroupLane<Dev> lane = {}) {
  using Real = typename Ctx::Scalar;
  using Int = typename Ctx::Index;
  constexpr int nt = Shared::nt;
  common::BlockPair pair;
  tmol::portable::array<Real, 1> weights{};
  if constexpr (PairMode == TilePairMode::Intra) {
    int const block = cta % ctx.max_n_blocks;
    if (!pair.load_pose(ctx, cta / ctx.max_n_blocks, block, block)) return;
  } else {
    if (!pair.load<Mode>(ctx, cta, weights)) return;
    if constexpr (PairMode == TilePairMode::Inter) {
      if (pair.block1 == pair.block2) return;
    }
#ifdef __CUDACC__
    if constexpr (Dev == Device::CUDA) {
      static_assert(nt == 32);
      if (!detail::has_hbond_contact(ctx, pair)) {
        if constexpr (Mode != PairEvaluationMode::Backward) {
          if (threadIdx.x == 0) {
            if constexpr (Ctx::is_rotamer)
              ctx.output[0][cta] = Real(0);
            else if (ctx.output_block_pair_energies)
              ctx.output[0][pair.pose][pair.block1][pair.block2] = Real(0);
          }
        }
        return;
      }
    }
#endif
  }

  auto hbond_atom_energy =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          int don_ind,
          int acc_ind,
          int don_tile_ind,
          int acc_tile_ind,
          int don_start,
          int acc_start,
          TMOL_THREAD HBondSingleResData<Real> const& don_dat,
          TMOL_THREAD HBondSingleResData<Real> const& acc_dat,
          TMOL_THREAD HBondRotPairData<Real> const& respair_dat,
          int cp_separation) {
        (void)weights;
        (void)ctx;
        if (cp_separation < 5) return Real(0);
        if constexpr (Mode == PairEvaluationMode::Backward) {
          hbond_atom_derivs<TILE_SIZE, Dev, Real, Int>(
              don_ind,
              acc_ind,
              don_tile_ind,
              acc_tile_ind,
              don_start,
              acc_start,
              don_dat,
              acc_dat,
              respair_dat,
              cp_separation,
              weights[0],
              ctx.rot_coords,
              ctx.derived_coords,
              ctx.derived_atom_inds,
              ctx.pair_params,
              ctx.pair_polynomials,
              ctx.dV_dcoords);
          return Real(0);
        } else if constexpr (Mode == PairEvaluationMode::EnergyAndDerivatives) {
          Real w = hbond_score_weight<Real>(ctx);
          return hbond_atom_energy_and_derivs_full<
              TILE_SIZE,
              Dev,
              Real,
              Int,
              typename Ctx::Gradient>(
              don_ind,
              acc_ind,
              don_tile_ind,
              acc_tile_ind,
              don_start,
              acc_start,
              don_dat,
              acc_dat,
              respair_dat,
              cp_separation,
              ctx.rot_coords,
              ctx.derived_coords,
              ctx.derived_atom_inds,
              ctx.pair_params,
              ctx.pair_polynomials,
              ctx.dV_dcoords,
              w);
        } else {
          return hbond_atom_energy_full<TILE_SIZE, Real, Int>(
              don_ind,
              acc_ind,
              don_tile_ind,
              acc_tile_ind,
              don_start,
              acc_start,
              don_dat,
              acc_dat,
              respair_dat,
              cp_separation,
              ctx.rot_coords,
              ctx.derived_coords,
              ctx.derived_atom_inds,
              ctx.pair_params,
              ctx.pair_polynomials);
        }
      };

  auto score_inter_hbond_atom_pair =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          int don_start,
          int acc_start,
          int don_ind,
          int acc_ind,
          TMOL_THREAD HBondScoringData<Real> const& inter_dat,
          bool donor_first) -> Real {
    int don_tile_ind =
        (donor_first ? inter_dat.r1 : inter_dat.r2).donH_tile_inds[don_ind];
    int acc_tile_ind =
        (donor_first ? inter_dat.r2 : inter_dat.r1).acc_tile_inds[acc_ind];
    TMOL_THREAD HBondSingleResData<Real> const& don_dat =
        donor_first ? inter_dat.r1 : inter_dat.r2;
    TMOL_THREAD HBondSingleResData<Real> const& acc_dat =
        donor_first ? inter_dat.r2 : inter_dat.r1;
    auto const Hxyz = coord_from_shared(don_dat.coords, don_tile_ind);
    auto const Axyz = coord_from_shared(acc_dat.coords, acc_tile_ind);
    Real const cutoff = inter_dat.pair_data.global_params.max_ha_dis;
    if (!detail::within_hbond_cutoff(Hxyz, Axyz, cutoff)) {
      return Real(0);
    }
    int separation = common::count_pair::interres_separation<TILE_SIZE>(
        inter_dat,
        (donor_first ? don_ind : acc_ind),
        (donor_first ? acc_ind : don_ind));
    return hbond_atom_energy(
        don_ind,
        acc_ind,
        don_tile_ind,
        acc_tile_ind,
        don_start,
        acc_start,
        donor_first ? inter_dat.r1 : inter_dat.r2,
        donor_first ? inter_dat.r2 : inter_dat.r1,
        inter_dat.pair_data,
        separation);
  };

  auto score_intra_hbond_atom_pair =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          int don_start,
          int acc_start,
          int don_ind,
          int acc_ind,
          TMOL_THREAD HBondScoringData<Real> const& intra_dat,
          bool donor_first) -> Real {
    int don_tile_ind =
        (donor_first ? intra_dat.r1 : intra_dat.r2).donH_tile_inds[don_ind];
    int acc_tile_ind =
        (donor_first ? intra_dat.r2 : intra_dat.r1).acc_tile_inds[acc_ind];
    int const don_atom_ind = don_start + don_tile_ind;
    int const acc_atom_ind = acc_start + acc_tile_ind;
    int const separation =
        ctx.block_type_path_distance[intra_dat.r1.block_type][don_atom_ind]
                                    [acc_atom_ind];
    return hbond_atom_energy(
        don_ind,
        acc_ind,
        don_tile_ind,
        acc_tile_ind,
        don_start,
        acc_start,
        donor_first ? intra_dat.r1 : intra_dat.r2,
        donor_first ? intra_dat.r2 : intra_dat.r1,
        intra_dat.pair_data,
        separation);
  };

  HBondScoringData<Real> data{};
  common::count_pair::prepare<DeviceDispatch, Dev, nt>(
      ctx, pair, data, shared.m, lane);
  data.pair_data.global_params = ctx.global_params[0];
  data.r1.coords = shared.m.coords1;
  data.r2.coords = shared.m.coords2;
  data.r1.donH_tile_inds = shared.m.don_inds1;
  data.r2.donH_tile_inds = shared.m.don_inds2;
  data.r1.acc_tile_inds = shared.m.acc_inds1;
  data.r2.acc_tile_inds = shared.m.acc_inds2;
  data.r1.donH_type = shared.m.don_type1;
  data.r2.donH_type = shared.m.don_type2;
  data.r1.acc_type = shared.m.acc_type1;
  data.r2.acc_type = shared.m.acc_type2;
  data.r1.acc_hybridization = shared.m.acc_hybridization1;
  data.r2.acc_hybridization = shared.m.acc_hybridization2;
  data.r1.path_dist = shared.m.path_dist1;
  data.r2.path_dist = shared.m.path_dist2;

  auto load_tile = [&](int tile,
                       int start,
                       int count,
                       TMOL_THREAD HBondSingleResData<Real>& res,
                       TMOL_SHARED_PTR(int const) conn_ats) {
    res.n_donH = ctx.block_type_tile_n_donH[res.block_type][tile];
    res.n_acc = ctx.block_type_tile_n_acc[res.block_type][tile];

    DeviceDispatch<Dev>::template copy_contiguous_data<nt, 3>(
        res.coords,
        reinterpret_cast<TMOL_DEVICE_PTR(Real)>(
            &ctx.rot_coords[res.rot_coord_offset + start]),
        count * 3,
        lane);
    DeviceDispatch<Dev>::template copy_contiguous_data_and_cast<nt, 1>(
        res.donH_tile_inds,
        &ctx.block_type_tile_donH_inds[res.block_type][tile][0],
        res.n_donH,
        lane);
    DeviceDispatch<Dev>::template copy_contiguous_data_and_cast<nt, 1>(
        res.acc_tile_inds,
        &ctx.block_type_tile_acc_inds[res.block_type][tile][0],
        res.n_acc,
        lane);
    DeviceDispatch<Dev>::template copy_contiguous_data_and_cast<nt, 1>(
        res.donH_type,
        &ctx.block_type_tile_donor_type[res.block_type][tile][0],
        res.n_donH,
        lane);
    DeviceDispatch<Dev>::template copy_contiguous_data_and_cast<nt, 1>(
        res.acc_type,
        &ctx.block_type_tile_acceptor_type[res.block_type][tile][0],
        res.n_acc,
        lane);
    DeviceDispatch<Dev>::template copy_contiguous_data_and_cast<nt, 1>(
        res.acc_hybridization,
        &ctx.block_type_tile_hybridization[res.block_type][tile][0],
        res.n_acc,
        lane);

    common::count_pair::load_paths<DeviceDispatch, Dev, nt, TILE_SIZE>(
        ctx.block_type_path_distance, res, conn_ats, start, count, lane);
  };

  auto eval_interres_atom_pair_scores =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          TMOL_THREAD HBondScoringData<Real>& inter_dat,
          int start_atom1,
          int start_atom2) {
        eval_don_acc_pair_energies<DeviceDispatch, Dev, nt>(
            inter_dat,
            start_atom1,
            start_atom2,
            false,
            score_inter_hbond_atom_pair,
            lane);
      };

  auto eval_intrares_atom_pair_scores =
      [TMOL_CAPTURE_CTX] TMOL_DEVICE_FUNC(
          TMOL_THREAD HBondScoringData<Real>& intra_dat,
          int start_atom1,
          int start_atom2) {
        eval_don_acc_pair_energies<DeviceDispatch, Dev, nt>(
            intra_dat,
            start_atom1,
            start_atom2,
            start_atom1 == start_atom2,
            score_intra_hbond_atom_pair,
            lane);
      };

  common::tile_evaluate_rot_pair<DeviceDispatch, Dev, TILE_SIZE, PairMode>(
      pair,
      data,
      shared.m,
      load_tile,
      eval_interres_atom_pair_scores,
      eval_intrares_atom_pair_scores,
      lane);

  if constexpr (Mode != PairEvaluationMode::Backward) {
    auto reduce = [&](int tid) {
      Real const total = DeviceDispatch<Dev>::template reduce_in_workgroup<nt>(
          data.pair_data.total_hbond,
          shared,
          tmol::portable::plus_t<Real>(),
          lane);
      if (tid != 0) return;
      if constexpr (Ctx::is_rotamer) {
        ctx.output[0][cta] = total;
      } else {
        int const pose = pair.pose;
        if (ctx.output_block_pair_energies) {
          ctx.output[0][pose][pair.block1][pair.block2] = total;
        } else {
          using Energy = typename Ctx::Energy;
          accumulate<Dev, Energy>::add(
              ctx.output[0][pose][0][0],
              Energy(total) * hbond_score_weight<Energy>(ctx));
        }
      }
    };
    DeviceDispatch<Dev>::template for_each_in_workgroup<nt>(reduce, lane);
  }
}

}  // namespace potentials
}  // namespace hbond
}  // namespace score
}  // namespace tmol
