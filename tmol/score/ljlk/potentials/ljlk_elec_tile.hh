#pragma once

#include <tmol/score/common/count_pair.hh>
#include <tmol/score/common/workgroup_lane.hh>
#include <tmol/score/elec/potentials/elec.hh>
#include <tmol/score/ljlk/potentials/ljlk.hh>
#include <tmol/utility/portable/metal_view.hh>

namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {

// Metal uses short atom types to limit threadgroup storage. The CPU and
// CUDA kernels use int32_t. Both stage the same two path-distance tables.
template <typename Real, typename AtomType>
struct LJLKElecSingleResData {
  int block_type;
  int rot_coord_offset;
  int n_atoms;
  int n_conn;
  TMOL_SHARED_PTR(Real) coords;
  TMOL_SHARED_PTR(AtomType) atom_types;
  TMOL_SHARED_PTR(Real) charges;
  TMOL_SHARED_PTR(unsigned char) ljlk_path_dist;
  TMOL_SHARED_PTR(unsigned char) elec_path_dist;
};

template <typename Real, int TILE, int MAX_CONN, typename AtomType>
struct LJLKElecSharedData {
  Real coords1[TILE * 3];
  Real coords2[TILE * 3];
  AtomType atom_types1[TILE];
  AtomType atom_types2[TILE];
  Real charges1[TILE];
  Real charges2[TILE];
  int conn_ats1[MAX_CONN];
  int conn_ats2[MAX_CONN];
  unsigned char ljlk_path_dist1[MAX_CONN * TILE];
  unsigned char ljlk_path_dist2[MAX_CONN * TILE];
  unsigned char elec_path_dist1[MAX_CONN * TILE];
  unsigned char elec_path_dist2[MAX_CONN * TILE];
  unsigned char conn_seps[MAX_CONN * MAX_CONN];
};

template <
    template <tmol::Device> class Dispatch,
    tmol::Device D,
    int nt,
    typename Ctx,
    typename Data,
    typename Shared>
TMOL_DEVICE_FUNC void prepare_ljlk_elec_pair(
    TMOL_THREAD Ctx const& ctx,
    TMOL_THREAD common::BlockPair const& pair,
    TMOL_THREAD Data& data,
    TMOL_SHARED_REF(Shared) m,
    common::WorkgroupLane<D> lane) {
  common::count_pair::prepare<Dispatch, D, nt>(ctx, pair, data, m, lane);
  data.crossover_3full = pair.crossover_3full(ctx);
  data.ljlk_global_params = ctx.ljlk_global_params[0];
  data.elec_global_params = ctx.elec_global_params[0];
  data.r1.coords = m.coords1;
  data.r2.coords = m.coords2;
  data.r1.atom_types = m.atom_types1;
  data.r2.atom_types = m.atom_types2;
  data.r1.charges = m.charges1;
  data.r2.charges = m.charges2;
  data.r1.ljlk_path_dist = m.ljlk_path_dist1;
  data.r2.ljlk_path_dist = m.ljlk_path_dist2;
  data.r1.elec_path_dist = m.elec_path_dist1;
  data.r2.elec_path_dist = m.elec_path_dist2;
}

// Stage the types, charges and both bond paths in a single pass.
template <
    template <tmol::Device> class Dispatch,
    tmol::Device D,
    int nt,
    int TILE,
    typename Real,
    typename AtomType,
    typename Ctx>
TMOL_DEVICE_FUNC void load_ljlk_elec_tile(
    TMOL_THREAD Ctx const& ctx,
    TMOL_THREAD LJLKElecSingleResData<Real, AtomType>& res,
    TMOL_SHARED_PTR(int const) conn_ats,
    int start,
    int count,
    common::WorkgroupLane<D> lane = {}) {
#if !TMOL_PORTABLE_METAL
  if constexpr (D == tmol::Device::CPU) {
    // CPU has no workgroup-shared memory to stage into; coordinates, atom
    // types and partial charges are already contiguous per residue/block type.
    res.coords =
        reinterpret_cast<Real*>(&ctx.rot_coords[res.rot_coord_offset + start]);
    res.atom_types = const_cast<AtomType*>(
        &ctx.block_type_atom_types[res.block_type][start]);
    res.charges = const_cast<Real*>(
        &ctx.block_type_partial_charge[res.block_type][start]);
    if (res.n_conn > 0) {
      for (int i = 0; i < count; ++i) {
        int const atom = start + i;
        for (int j = 0; j < res.n_conn; ++j) {
          int const connection = conn_ats[j];
          res.ljlk_path_dist[j * TILE + i] =
              ctx.block_type_ljlk_path_distance[res.block_type][connection]
                                               [atom];
          res.elec_path_dist[j * TILE + i] =
              ctx.block_type_elec_inter_repr_path_distance[res.block_type]
                                                          [connection][atom];
        }
      }
    }
    return;
  }
#endif
  Dispatch<D>::template copy_contiguous_data<nt, 3>(
      res.coords,
      reinterpret_cast<TMOL_DEVICE_PTR(Real)>(
          &ctx.rot_coords[res.rot_coord_offset + start]),
      count * 3,
      lane);
  auto load = [&](int tid) {
    for (int i = tid; i < count; i += nt) {
      int const atom = start + i;
      res.atom_types[i] =
          AtomType(ctx.block_type_atom_types[res.block_type][atom]);
      res.charges[i] = ctx.block_type_partial_charge[res.block_type][atom];
      for (int j = 0; j < res.n_conn; ++j) {
        int const connection = conn_ats[j];
        res.ljlk_path_dist[j * TILE + i] =
            ctx.block_type_ljlk_path_distance[res.block_type][connection][atom];
        res.elec_path_dist[j * TILE + i] =
            ctx.block_type_elec_inter_repr_path_distance[res.block_type]
                                                        [connection][atom];
      }
    }
  };
  Dispatch<D>::template for_each_in_workgroup<nt>(load, lane);
}

template <int TILE, typename Data>
TMOL_HOST_DEVICE_FUNC void ljlk_elec_separations(
    TMOL_THREAD Data const& data,
    int atom1,
    int atom2,
    bool crossover_3full,
    TMOL_THREAD int& lj_sep,
    TMOL_THREAD int& elec_sep) {
  lj_sep = common::count_pair::interres_separation<TILE>(
      data,
      atom1,
      atom2,
      data.r1.ljlk_path_dist,
      data.r2.ljlk_path_dist,
      crossover_3full);
  elec_sep = common::count_pair::interres_separation<TILE>(
      data,
      atom1,
      atom2,
      data.r1.elec_path_dist,
      data.r2.elec_path_dist,
      crossover_3full);
}

// Keep the cutoff in the inner loop before either bond-path lookup.
template <typename Data>
TMOL_DEVICE_FUNC auto ljlk_elec_cutoff2(TMOL_THREAD Data const& data) {
  auto const reach =
      max(data.ljlk_global_params.max_dis, data.elec_global_params.max_dis);
  return reach * reach;
}

// The fused path shares a distance and tile across two different bond
// graphs. Each potential still owns its formula and radial derivatives.
template <
    bool Derivatives,
    int Tile,
    typename Real,
    typename Data,
    typename Ctx>
TMOL_DEVICE_FUNC common::AtomPairResult<Real, 4> evaluate_ljlk_elec_pair(
    int start1,
    int start2,
    int i,
    int j,
    bool intra,
    TMOL_THREAD Data const& data,
    Real dist2,
    Real dist,
    TMOL_THREAD Ctx const& ctx) {
  Real const lj_cutoff = data.ljlk_global_params.max_dis;
  int lj_sep, elec_sep;
  if (intra) {
    int const type = data.r1.block_type;
    lj_sep = ctx.block_type_ljlk_path_distance[type][start1 + i][start2 + j];
    elec_sep = ctx.block_type_elec_intra_repr_path_distance[type][start1 + i]
                                                           [start2 + j];
  } else {
    ljlk_elec_separations<Tile>(
        data, i, j, data.crossover_3full, lj_sep, elec_sep);
  }
  if (lj_sep < 4 && elec_sep < 4) return {};

  int const t1 = data.r1.atom_types[i], t2 = data.r2.atom_types[j];
  common::AtomPairResult<Real, 3> lj{};
  if (t1 >= 0 && t2 >= 0 && dist2 < lj_cutoff * lj_cutoff) {
    lj = LJLKPotential::evaluate<Derivatives, Real>(
        dist,
        lj_sep,
        ctx.ljlk_type_params[t1],
        ctx.ljlk_type_params[t2],
        data.ljlk_global_params);
  }
  auto const elec =
      score::elec::potentials::ElecPotential::evaluate<Derivatives, Real>(
          dist,
          elec_sep,
          data.r1.charges[i],
          data.r2.charges[j],
          data.elec_global_params);
  return {
      {lj.energy[0], lj.energy[1], lj.energy[2], elec.energy[0]},
      {lj.derivative[0],
       lj.derivative[1],
       lj.derivative[2],
       elec.derivative[0]}};
}

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
