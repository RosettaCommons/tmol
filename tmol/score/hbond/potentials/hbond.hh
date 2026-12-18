#pragma once

#include <tmol/utility/portable/array.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/portable/metal_view.hh>
#include <tmol/utility/portable/qualifiers.hh>

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/count_pair.hh>
#include <tmol/score/common/data_loading.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/hbond/potentials/params_types.hh>
#include <tmol/score/hbond/potentials/potentials.hh>

// All entry points use the same donor/acceptor traversal and base atoms.
#define TMOL_HBOND_SCORES(V) \
  V(hbond, tmol::score::hbond::potentials::hbond_score, 2)

namespace tmol {
namespace score {
namespace hbond {
namespace potentials {

using tmol::score::common::WorkgroupLane;

using tmol::portable::Vec;

template <typename Real>
class HBondSingleResData {
 public:
  int block_type;
  int rot_coord_offset;
  int n_atoms;
  int n_conn;
  // These point into the workgroup's shared tile buffers, so they carry the
  // shared address space on backends that have one. See metal_view.hh.
  TMOL_SHARED_PTR(Real) coords;
  unsigned char n_donH;
  unsigned char n_acc;
  TMOL_SHARED_PTR(unsigned char) donH_tile_inds;
  TMOL_SHARED_PTR(unsigned char) acc_tile_inds;
  TMOL_SHARED_PTR(int) donH_type;
  TMOL_SHARED_PTR(int) acc_type;
  TMOL_SHARED_PTR(unsigned char) path_dist;
};

template <typename Real>
class HBondScoringData {
 public:
  HBondSingleResData<Real> r1;
  HBondSingleResData<Real> r2;
  int min_separation;
  TMOL_SHARED_PTR(unsigned char) conn_seps;
  HBondGlobalParams<Real> global_params;
  Real total_hbond;
};

template <typename Real, int TILE_SIZE, int MAX_N_CONN>
struct HBondBlockPairSharedData {
  Real coords1[TILE_SIZE * 3];  // 768 bytes for coords
  Real coords2[TILE_SIZE * 3];
  unsigned char don_inds1[TILE_SIZE];  // 320 bytes for indices
  unsigned char don_inds2[TILE_SIZE];
  unsigned char acc_inds1[TILE_SIZE];
  unsigned char acc_inds2[TILE_SIZE];
  int don_type1[TILE_SIZE];
  int don_type2[TILE_SIZE];
  int acc_type1[TILE_SIZE];
  int acc_type2[TILE_SIZE];

  int conn_ats1[MAX_N_CONN];  // Full residue atom indices
  int conn_ats2[MAX_N_CONN];
  unsigned char path_dist1[MAX_N_CONN * TILE_SIZE];  // 384 bytes
  unsigned char path_dist2[MAX_N_CONN * TILE_SIZE];
  unsigned char conn_seps[MAX_N_CONN * MAX_N_CONN];  // 144 bytes
};

namespace detail {

using common::PairEvaluationMode;

template <typename Out, typename Ctx>
TMOL_HOST_DEVICE_FUNC Out hbond_score_weight(TMOL_THREAD Ctx const& ctx) {
#if !TMOL_PORTABLE_METAL
  if (ctx.score_weight) return Out(*ctx.score_weight);
#endif
  return Out(1);
}

template <typename Real>
TMOL_HOST_DEVICE_FUNC bool within_hbond_cutoff(
    Vec<Real, 3> hydrogen, Vec<Real, 3> acceptor, Real cutoff) {
  return (hydrogen - acceptor).squaredNorm() < cutoff * cutoff;
}

template <typename Real, typename CoordsView, typename DerivedCoordsView>
TMOL_DEVICE_FUNC tmol::portable::Vec<Real, 3> hbond_load_base_coord(
    CoordsView rot_coords,
    DerivedCoordsView derived_coords,
    int atom_ind,
    int slot,
    int source_ind) {
  using Real3 = tmol::portable::Vec<Real, 3>;
  if (derived_coords.size(0) == 0) {
    if (source_ind >= 0) return rot_coords[source_ind];
    if (source_ind == -2) return Real3{Real(0), Real(0), Real(0)};
    Real qnan = tmol::portable::math::quiet_nan<Real>();
    return Real3{qnan, qnan, qnan};
  }
  return derived_coords[atom_ind][slot];
}

// Enumerate both donor directions in the same order for screening and
// scoring. On the diagonal the two tiles alias, so the second direction is
// omitted.
template <int nt, typename Func>
TMOL_DEVICE_FUNC void for_each_hbond_pair(
    int tid,
    int donors1,
    int acceptors1,
    int donors2,
    int acceptors2,
    Func visit) {
  int const forward = donors1 * acceptors2;
  int const total = forward + donors2 * acceptors1;
  for (int i = tid; i < total; i += nt) {
    bool const first = i < forward;
    int const k = first ? i : i - forward;
    int const count = first ? acceptors2 : acceptors1;
    visit(first, k / count, k % count);
  }
}

// The donor heavy atom D and acceptor bases B and B0 are indexed by
// global atom number. Skip missing D/B before evaluating derivatives.
template <
    class Score,
    PairEvaluationMode Mode,
    Device Dev,
    typename Ctx,
    typename Real>
TMOL_DEVICE_FUNC Real score_hbond(
    TMOL_THREAD Ctx const& ctx,
    TMOL_THREAD HBondGlobalParams<Real> const& params,
    int hydrogen,
    int acceptor,
    Vec<Real, 3> H,
    Vec<Real, 3> A,
    int donor_type,
    int acceptor_type,
    Real upstream) {
  int const donor = ctx.derived_atom_inds[hydrogen][0];
  int const base = ctx.derived_atom_inds[acceptor][1];
  if (donor < 0 || base < 0) return Real(0);
  int const base0 = ctx.derived_atom_inds[acceptor][2];
  auto const D = hbond_load_base_coord<Real>(
      ctx.rot_coords, ctx.derived_coords, hydrogen, 0, donor);
  auto const B = hbond_load_base_coord<Real>(
      ctx.rot_coords, ctx.derived_coords, acceptor, 1, base);
  auto const B0 = hbond_load_base_coord<Real>(
      ctx.rot_coords, ctx.derived_coords, acceptor, 2, base0);
  TMOL_DEVICE_REF(auto const) pair = ctx.pair_params[donor_type][acceptor_type];
  TMOL_DEVICE_REF(auto const)
  poly = ctx.pair_polynomials[donor_type][acceptor_type];
  if constexpr (Mode == PairEvaluationMode::Energy) {
    return Score::V(D, H, A, B, B0, pair, poly, params);
  } else {
    auto const result = Score::V_dV(D, H, A, B, B0, pair, poly, params);
    using Grad = typename Ctx::Gradient;
    Real const weight = Mode == PairEvaluationMode::Backward
                            ? upstream
                            : hbond_score_weight<Real>(ctx);
    auto add = [&] TMOL_DEVICE_FUNC(int atom, Vec<Real, 3> grad) {
      if (atom < 0) return;
      for (int j = 0; j < 3; ++j) {
        if (grad[j] == 0) continue;
        if constexpr (Mode == PairEvaluationMode::Backward) {
          common::accumulate<Dev, Real>::add(
              ctx.dV_dcoords[atom][j], weight * grad[j]);
        } else {
          common::accumulate<Dev, Grad>::add(
              ctx.dV_dcoords[0][atom][j], Grad(grad[j]) * Grad(weight));
        }
      }
    };
    add(donor, result.dV_dD);
    add(hydrogen, result.dV_dH);
    add(acceptor, result.dV_dA);
    add(base, result.dV_dB);
    add(base0, result.dV_dB0);
    return Mode == PairEvaluationMode::Backward ? Real(0) : result.V;
  }
}

template <
    class Score,
    bool Intra,
    PairEvaluationMode Mode,
    template <Device> class Dispatch,
    Device Dev,
    int nt,
    int Tile,
    typename Ctx,
    typename Real>
TMOL_DEVICE_FUNC void eval_hbond_tile(
    TMOL_THREAD Ctx const& ctx,
    TMOL_THREAD HBondScoringData<Real>& data,
    int start1,
    int start2,
    Real upstream,
    WorkgroupLane<Dev> lane) {
  bool const diagonal = Intra && start1 == start2;
  Dispatch<Dev>::template for_each_in_workgroup<nt>(
      [&](int tid) {
        for_each_hbond_pair<nt>(
            tid,
            data.r1.n_donH,
            data.r1.n_acc,
            diagonal ? 0 : data.r2.n_donH,
            data.r2.n_acc,
            [&](bool first, int donor, int acceptor) {
              TMOL_THREAD HBondSingleResData<Real> const& don =
                  first ? data.r1 : data.r2;
              TMOL_THREAD HBondSingleResData<Real> const& acc =
                  first ? data.r2 : data.r1;
              int const h = don.donH_tile_inds[donor];
              int const a = acc.acc_tile_inds[acceptor];
              int const h_atom = (first ? start1 : start2) + h;
              int const a_atom = (first ? start2 : start1) + a;
              if constexpr (Intra) {
                if (ctx.block_type_path_distance[don.block_type][h_atom][a_atom]
                    < 5)
                  return;
              }
              auto const H = common::coord_from_shared(don.coords, h);
              auto const A = common::coord_from_shared(acc.coords, a);
              if (!within_hbond_cutoff(H, A, data.global_params.max_ha_dis))
                return;
              if constexpr (!Intra) {
                // Preserve the established inter-residue roster indexing.
                if (common::count_pair::interres_separation<Tile>(
                        data,
                        first ? donor : acceptor,
                        first ? acceptor : donor)
                    < 5)
                  return;
              }
              data.total_hbond += score_hbond<Score, Mode, Dev>(
                  ctx,
                  data.global_params,
                  don.rot_coord_offset + h_atom,
                  acc.rot_coord_offset + a_atom,
                  H,
                  A,
                  don.donH_type[donor],
                  acc.acc_type[acceptor],
                  upstream);
            });
      },
      lane);
}

}  // namespace detail
}  // namespace potentials
}  // namespace hbond
}  // namespace score
}  // namespace tmol
