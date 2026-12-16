#pragma once

#include <tmol/score/common/count_pair.hh>
#include <tmol/score/common/workgroup_lane.hh>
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

template <typename Data, typename Shared>
TMOL_DEVICE_FUNC void bind_ljlk_elec_tiles(
    TMOL_THREAD Data& data, TMOL_SHARED_REF(Shared) m) {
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
    typename Coords,
    typename Types,
    typename Charges,
    typename LJPaths,
    typename ElecPaths>
TMOL_DEVICE_FUNC void load_ljlk_elec_tile(
    TMOL_THREAD LJLKElecSingleResData<Real, AtomType> const& res,
    TMOL_SHARED_PTR(int const) conn_ats,
    int start,
    int count,
    Coords coords,
    Types types,
    Charges charges,
    LJPaths lj_paths,
    ElecPaths elec_paths,
    common::WorkgroupLane<D> lane = {}) {
  Dispatch<D>::template copy_contiguous_data<nt, 3>(
      res.coords,
      reinterpret_cast<TMOL_DEVICE_PTR(Real)>(
          &coords[res.rot_coord_offset + start]),
      count * 3,
      lane);
  auto load = [&](int tid) {
    for (int i = tid; i < count; i += nt) {
      int const atom = start + i;
      res.atom_types[i] = AtomType(types[res.block_type][atom]);
      res.charges[i] = charges[res.block_type][atom];
      for (int j = 0; j < res.n_conn; ++j) {
        int const connection = conn_ats[j];
        res.ljlk_path_dist[j * TILE + i] =
            lj_paths[res.block_type][connection][atom];
        res.elec_path_dist[j * TILE + i] =
            elec_paths[res.block_type][connection][atom];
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

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
