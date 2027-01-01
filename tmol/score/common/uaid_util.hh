#pragma once

#include <tuple>

#include <tmol/utility/portable/matrix.hh>

#include <tmol/utility/tensor/TensorAccessor.h>

#include <tmol/score/unresolved_atom_types.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/rotamer_correlation.hh>

namespace tmol {
namespace score {
namespace common {

using tmol::portable::Vec;

namespace detail {
// The source is the selected rotamer for local atoms. Across a connection,
// use the neighbor's first rotamer (or its block index for pose scoring).
template <bool Rotamer, typename Int, Device D, typename Connections>
TMOL_DEVICE_FUNC auto resolve_local_atom(
    UnresolvedAtomID<Int> uaid,
    int source,
    int block,
    int pose,
    TView<Int, 2, D> first_rot,
    TView<Int, 2, D> types,
    Connections connections,
    TView<Int, 3, D> downstream) -> std::tuple<Int, Int> {
  if (uaid.atom_id != -1) return {source, uaid.atom_id};
  if (uaid.conn_id == -1) return {-1, -1};
  int const conn = uaid.conn_id;
  int const sep = uaid.n_bonds_from_conn;
  if (conn < 0 || conn >= connections.size(2)) return {-1, -1};
  auto const& edge = connections[pose][block][conn];
  int const neighbor = edge[0];
  if (neighbor == -1) return {-1, -1};
  int const port = edge[1];
  int const index = Rotamer ? first_rot[pose][neighbor] : neighbor;
  int const type = types[pose][neighbor];
  if ((Rotamer && index < 0) || type < 0 || port < 0
      || port >= downstream.size(1) || sep < 0 || sep >= downstream.size(2))
    return {-1, -1};
  int const atom = downstream[type][port][sep];
  if (atom < 0) return {-1, -1};
  return {index, atom};
}
}  // namespace detail

// ConnTView is deduced so callers holding either an Eigen or a
// tmol::portable connection view resolve the same overload.
template <typename Int, tmol::Device D, typename ConnTView>
TMOL_DEVICE_FUNC auto resolve_local_atom_ind_from_uaid(
    UnresolvedAtomID<Int> uaid,
    int block_index,
    int pose_index,
    TView<Int, 2, D> /*pose_stack_block_coord_offset*/,
    TView<Int, 2, D> pose_stack_block_type,
    ConnTView pose_stack_inter_block_connections,
    TView<Int, 3, D> block_type_atom_downstream_of_conn)
    -> std::tuple<Int, Int> {
  return detail::resolve_local_atom<false>(
      uaid,
      block_index,
      block_index,
      pose_index,
      {},
      pose_stack_block_type,
      pose_stack_inter_block_connections,
      block_type_atom_downstream_of_conn);
}

template <typename Int, tmol::Device D, typename ConnTView>
TMOL_DEVICE_FUNC auto resolve_local_rotamer_atom_ind_from_uaid(
    UnresolvedAtomID<Int> uaid,
    int rotamer_index,
    int block_index,
    int pose_index,
    TView<Int, 2, D> first_rot_for_block,
    TView<Int, 2, D> first_rot_block_type,
    ConnTView pose_stack_inter_block_connections,
    TView<Int, 3, D> block_type_atom_downstream_of_conn)
    -> std::tuple<Int, Int> {
  return detail::resolve_local_atom<true>(
      uaid,
      rotamer_index,
      block_index,
      pose_index,
      first_rot_for_block,
      first_rot_block_type,
      pose_stack_inter_block_connections,
      block_type_atom_downstream_of_conn);
}

// ConnTView is deduced so callers holding either an Eigen or a
// tmol::portable connection view resolve the same overload.
template <typename Int, tmol::Device D, typename ConnTView>
TMOL_DEVICE_FUNC int resolve_atom_from_uaid(
    UnresolvedAtomID<Int> uaid,
    int block_index,
    int pose_index,

    TView<Int, 2, D> pose_stack_block_coord_offset,
    TView<Int, 2, D> pose_stack_block_type,
    ConnTView pose_stack_inter_block_connections,
    TView<Int, 3, D> block_type_atom_downstream_of_conn) {
  // Resolve an unresolved atom ID and return its pose-wide index
  auto const [block, atom] = resolve_local_atom_ind_from_uaid(
      uaid,
      block_index,
      pose_index,
      pose_stack_block_coord_offset,
      pose_stack_block_type,
      pose_stack_inter_block_connections,
      block_type_atom_downstream_of_conn);
  if (block == -1 || atom == -1) return -1;
  return int(pose_stack_block_coord_offset[pose_index][block]) + int(atom);
}

template <typename Int, tmol::Device D, typename ConnTView>
TMOL_DEVICE_FUNC int resolve_rotamer_atom_from_uaid(
    UnresolvedAtomID<Int> uaid,
    int rotamer_index,
    int block_index,
    int pose_index,

    TView<Int, 1, D> rot_coord_offset,
    TView<Int, 2, D> first_rot_for_block,
    TView<Int, 2, D> first_rot_block_type,
    ConnTView pose_stack_inter_block_connections,
    TView<Int, 3, D> block_type_atom_downstream_of_conn) {
  // Resolve an unresolved atom ID and return its rotamer-set-wide index
  auto resolved = resolve_local_rotamer_atom_ind_from_uaid(
      uaid,
      rotamer_index,
      block_index,
      pose_index,
      first_rot_for_block,
      first_rot_block_type,
      pose_stack_inter_block_connections,
      block_type_atom_downstream_of_conn);
  int const rotamer = std::get<0>(resolved);
  int const atom = std::get<1>(resolved);
  if (rotamer == -1 || atom == -1) return -1;
  return int(rot_coord_offset[rotamer]) + atom;
}

}  // namespace common
}  // namespace score
}  // namespace tmol
