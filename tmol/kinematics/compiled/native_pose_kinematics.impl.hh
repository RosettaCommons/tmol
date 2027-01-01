#pragma once
// Mature pose topology assembly. Allocation and dispatch belong to the caller;
// chemistry and traversal algorithms are shared by every framework adapter.
#include "kinematics_math.hh"
#include "params_types.hh"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/score/unresolved_atom_types.hh>

#include <vector>
#include <tmol/utility/portable/reduce_ops.hh>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/uaid_util.hh>
#include <tmol/score/common/launch_box_macros.hh>

namespace tmol {
namespace kinematics {
// Pack<T,N,D> owns contiguous storage, exposes .view, and supplies zeros,
// ones and full factories. Returned packs must retain their allocation.
// Context is forwarded unchanged to the caller's typed DeviceDispatch.
template <
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Int,
    template <typename, size_t, tmol::Device> class Pack,
    typename Context>
struct NativeKinForestFromStencil {
 private:
  TMOL_HOST_DEVICE_FUNC static void merge_freedom(Int& current, Int encoded) {
#ifdef __CUDA_ARCH__
    atomicMax(&current, encoded);
#else
    if (encoded > current) current = encoded;
#endif
  }

  TMOL_HOST_DEVICE_FUNC static bool valid_index(Int b, int64_t limit) {
    int64_t const v = static_cast<int64_t>(b);
    return v >= 0 && v < limit;
  }

  static int checked_int_extent(int64_t n) {
    if (n < 0 || n > static_cast<int64_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error("kinematics extent exceeds 32-bit int limit");
    }
    return static_cast<int>(n);
  }

  static int64_t checked_int_product(int64_t a, int64_t b) {
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    if (a < 0 || b < 0 || (a > 0 && b > kMaxInt / a)) {
      throw std::overflow_error(
          "kinematics extent product exceeds 32-bit int limit");
    }
    return a * b;
  }

  TMOL_HOST_DEVICE_FUNC static bool is_nonroot_ff_edge(Int etype) {
    return etype == static_cast<Int>(ff_polymer_edge)
           || etype == static_cast<Int>(ff_jump_edge)
           || etype == static_cast<Int>(ff_chemical_edge);
  }

  TMOL_HOST_DEVICE_FUNC static bool is_known_ff_edge(Int etype) {
    return etype == static_cast<Int>(ff_root_jump_edge)
           || is_nonroot_ff_edge(etype);
  }

  template <typename EdgeRow>
  TMOL_HOST_DEVICE_FUNC static bool load_valid_ff_edge(
      EdgeRow const& row,
      int64_t max_n_blocks,
      Int& etype,
      Int& start,
      Int& end) {
    etype = row[0];
    if (!is_known_ff_edge(etype)) return false;
    end = row[2];
    if (!valid_index(end, max_n_blocks)) return false;
    start = row[1];
    if (etype == static_cast<Int>(ff_root_jump_edge)) {
      return start == Int(-1);
    }
    return valid_index(start, max_n_blocks);
  }

 public:
  // Assemble a validated FoldForest and prepared palette in one native call.
  // CPU mirrors describe the same immutable topology as the device views.
  // Pack::from_cpu supplies the explicit preparation-time transfer policy.
  static auto assemble_pose(
      Context& mgr,
      int64_t max_n_pose_atoms,
      TView<Int, 2, D> block_coord_offset,
      TView<Int, 2, D> block_type,
      TView<Int, 4, D> inter_residue_connections,
      TView<Int, 3, D> ff_edges,
      TView<Int, 1, D> block_type_n_atoms,
      TView<bool, 2, D> block_type_atom_is_real,
      TView<Int, 1, D> block_type_n_conn,
      TView<Int, 2, D> block_type_conn_atom,
      TView<Int, 2, D> block_type_polymeric_conn,
      TView<Int, 1, D> jump_atom,
      TView<Int, 3, D> parents,
      TView<Int, 3, D> dof_type,
      TView<Int, 3, D> n_gens,
      TView<Int, 5, D> conn_info,
      TView<Int, 5, D> nodes_for_gen,
      TView<Int, 4, D> n_scan_path_segs,
      TView<Int, 5, D> scan_path_seg_starts,
      TView<bool, 5, D> scan_path_seg_is_real,
      TView<bool, 5, D> scan_path_seg_is_inter_block,
      TView<Int, 5, D> scan_path_seg_lengths,
      TView<Int, 3, Device::CPU> ff_edges_cpu,
      TView<Int, 2, Device::CPU> block_type_cpu,
      TView<Int, 4, Device::CPU> connections_cpu,
      TView<Int, 5, Device::CPU> conn_info_cpu,
      TView<Int, 2, Device::CPU> polymeric_conn_cpu,
      TView<Int, 1, Device::CPU> n_conn_cpu)
      -> std::tuple<
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<Int, 2, D>,
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<Int, 2, D>,
          Pack<Int, 3, D>,
          Pack<bool, 2, D>,
          Pack<Int, 3, D>,
          Pack<Int, 2, D>> {
    // Fold-edge scheduling is host preparation even for device execution.
    auto
        [dfs_cpu,
         n_edges_cpu,
         unused_edge_parent,
         first_edge_cpu,
         ff_parent_cpu,
         unused_depth,
         first_child_cpu,
         delay_cpu_t,
         toposort_cpu] =
            calculate_ff_edge_delays(
                mgr,
                block_coord_offset,
                block_type,
                ff_edges_cpu,
                conn_info,
                nodes_for_gen,
                scan_path_seg_starts,
                block_type_cpu,
                connections_cpu,
                conn_info_cpu,
                polymeric_conn_cpu,
                n_conn_cpu);
    (void)unused_edge_parent;
    (void)unused_depth;
    auto delay_cpu = delay_cpu_t.view;
    Int max_delay = 0;
    for (int p = 0; p < delay_cpu.size(0); ++p)
      for (int e = 0; e < delay_cpu.size(1); ++e)
        max_delay = std::max(max_delay, delay_cpu[p][e]);
    auto dfs_order = Pack<Int, 2, D>::from_cpu(dfs_cpu);
    auto n_edges = Pack<Int, 1, D>::from_cpu(n_edges_cpu);
    auto first_edge = Pack<Int, 2, D>::from_cpu(first_edge_cpu);
    auto ff_parent = Pack<Int, 2, D>::from_cpu(ff_parent_cpu);
    auto first_child = Pack<Int, 2, D>::from_cpu(first_child_cpu);
    auto delay = Pack<Int, 2, D>::from_cpu(delay_cpu_t);
    auto toposort = Pack<Int, 1, D>::from_cpu(toposort_cpu);
    auto [atom_for_jump, atom_for_root_jump] =
        get_jump_atom_indices(mgr, ff_edges, block_type, jump_atom);
    auto block_in_and_first_out = get_block_parent_connectivity_from_toposort(
        mgr,
        block_type,
        inter_residue_connections,
        ff_parent.view,
        dfs_order.view,
        n_edges.view,
        ff_edges,
        first_edge.view,
        first_child.view,
        delay.view,
        toposort.view,
        block_type_n_conn,
        block_type_polymeric_conn);
    auto [block_offset, mapping, atom_kfo_index] = get_kfo_indices_for_atoms(
        mgr,
        block_coord_offset,
        block_type,
        block_type_n_atoms,
        block_type_atom_is_real);
    auto [parent, grandparents] = get_kfo_atom_parents(
        mgr,
        block_type,
        inter_residue_connections,
        ff_parent.view,
        block_in_and_first_out.view,
        parents,
        mapping.view,
        atom_kfo_index.view,
        jump_atom,
        block_type_n_conn,
        block_type_conn_atom);
    auto [n_children, child_span, children, is_jump] = get_children(
        mgr,
        block_type,
        block_in_and_first_out.view,
        mapping.view,
        parent.view,
        block_type_n_conn);
    auto [id, frame_x, frame_y, frame_z, keep_atom_fixed] =
        get_id_and_frame_xyz(
            mgr,
            max_n_pose_atoms,
            block_coord_offset,
            mapping.view,
            parent.view,
            child_span.view,
            children.view,
            is_jump.view);
    (void)n_gens;
    (void)scan_path_seg_is_real;
    (void)scan_path_seg_is_inter_block;
    auto [nodes_fw, scans_fw, gens_fw, nodes_bw, scans_bw, gens_bw] =
        get_scans2_impl(
            mgr,
            block_type,
            ff_edges,
            max_delay,
            delay.view,
            toposort.view,
            first_edge.view,
            block_in_and_first_out.view,
            atom_kfo_index.view,
            jump_atom,
            block_type_n_conn,
            block_type_polymeric_conn,
            conn_info,
            nodes_for_gen,
            n_scan_path_segs,
            scan_path_seg_starts,
            scan_path_seg_lengths);
    auto doftype = Pack<Int, 1, D>::zeros({id.view.size(0)});
    auto doftype_view = doftype.view;
    auto atom_mapping = mapping.view;
    auto block_inout = block_in_and_first_out.view;
    LAUNCH_BOX_32;
    DeviceDispatch<D>::template forall<launch_t>(
        mgr,
        std::max<int>(0, int(id.view.size(0)) - 1),
        [=] TMOL_DEVICE_FUNC(int index) {
          int const k = index + 1;
          int const pose = atom_mapping[k][0], block = atom_mapping[k][1],
                    atom = atom_mapping[k][2];
          doftype_view[k] = dof_type[block_type[pose][block]]
                                    [block_inout[pose][block][0]][atom];
        });
    return std::make_tuple(
        id,
        doftype,
        parent,
        frame_x,
        frame_y,
        frame_z,
        nodes_fw,
        scans_fw,
        gens_fw,
        nodes_bw,
        scans_bw,
        gens_bw,
        block_in_and_first_out,
        keep_atom_fixed,
        atom_for_jump,
        atom_for_root_jump);
  }

  static auto get_kfo_indices_for_atoms(
      Context& mgr,
      TView<Int, 2, D> pose_stack_block_coord_offset,
      TView<Int, 2, D> pose_stack_block_type,
      TView<Int, 1, D> block_type_n_atoms,
      TView<bool, 2, D> block_type_atom_is_real)
      -> std::tuple<Pack<Int, 2, D>, Pack<Int, 2, D>, Pack<Int, 3, D>> {
    int const n_poses = pose_stack_block_coord_offset.size(0);
    int const max_n_blocks = pose_stack_block_coord_offset.size(1);
    int const max_n_atoms_per_block = block_type_atom_is_real.size(1);
    auto block_n_atoms_tp = Pack<Int, 2, D>::zeros({n_poses, max_n_blocks});
    auto block_kfo_offset_tp = Pack<Int, 2, D>::zeros({n_poses, max_n_blocks});
    auto block_n_atoms = block_n_atoms_tp.view;
    auto block_kfo_offset = block_kfo_offset_tp.view;
    LAUNCH_BOX_32;

    // Count the virtual root with block [0][0] before scanning atom offsets.
    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_poses * max_n_blocks, [=] TMOL_DEVICE_FUNC(int ind) {
          int const pose = ind / max_n_blocks, block = ind % max_n_blocks;
          int const block_type = pose_stack_block_type[pose][block];
          int const root_offset = (pose == 0 && block == 0) ? 1 : 0;
          block_n_atoms[pose][block] =
              (block_type != -1 ? block_type_n_atoms[block_type] : 0)
              + root_offset;
        });
    Int n_kfo_atoms = DeviceDispatch<D>::template scan_and_return_total<
        tmol::portable::scan_type::exclusive>(
        mgr,
        block_n_atoms.data(),
        block_kfo_offset.data(),
        n_poses * max_n_blocks,
        tmol::portable::plus_t<Int>());

    auto kfo_2_orig_mapping_tp = Pack<Int, 2, D>::full({n_kfo_atoms, 3}, -1);
    auto atom_kfo_index_tp = Pack<Int, 3, D>::full(
        {n_poses, max_n_blocks, max_n_atoms_per_block}, -1);
    auto kfo_2_orig_mapping = kfo_2_orig_mapping_tp.view;
    auto atom_kfo_index = atom_kfo_index_tp.view;

    DeviceDispatch<D>::template forall<launch_t>(
        mgr,
        n_poses * max_n_blocks * max_n_atoms_per_block,
        [=] TMOL_DEVICE_FUNC(int ind) {
          int const pose = ind / (max_n_blocks * max_n_atoms_per_block);
          int const rem = ind - pose * (max_n_blocks * max_n_atoms_per_block);
          int const block = rem / max_n_atoms_per_block;
          int const atom = rem % max_n_atoms_per_block;
          int const block_type = pose_stack_block_type[pose][block];
          int kfo_offset = 1;
          if (pose == 0 && block == 0) {
            if (atom == 0) block_kfo_offset[0][0] = 1;
          } else {
            kfo_offset = block_kfo_offset[pose][block];
          }
          if (block_type != -1 && block_type_atom_is_real[block_type][atom]) {
            int const kfo_ind = kfo_offset + atom;
            atom_kfo_index[pose][block][atom] = kfo_ind;
            kfo_2_orig_mapping[kfo_ind][0] = pose;
            kfo_2_orig_mapping[kfo_ind][1] = block;
            kfo_2_orig_mapping[kfo_ind][2] = atom;
          }
        });

    return std::make_tuple(
        block_kfo_offset_tp, kfo_2_orig_mapping_tp, atom_kfo_index_tp);
  }

  // Shape keys: poses P, blocks L, block types T, atoms A, edges E,
  // connections C (input I, output O), generations G, nodes N, segments S.
  static auto get_block_parent_connectivity_from_toposort(
      Context& mgr,
      TView<Int, 2, D> pose_stack_block_type,                 // P x L
      TView<Int, 4, D> pose_stack_inter_residue_connections,  // P x L x C x 2
      TView<Int, 2, D> pose_stack_ff_parent,
      TView<Int, 2, D> /*dfs_order_of_ff_edges*/,
      TView<Int, 1, D> /*n_ff_edges*/,           // P
      TView<Int, 3, D> ff_edges,                 // P x E x 4
      TView<Int, 2, D> first_ff_edge_for_block,  // P x L

      TView<Int, 2, D> first_child_of_ff_edge,        // P x E
      TView<Int, 2, D> /*delay_for_edge*/,            // P x E
      TView<Int, 1, D> /*topo_sort_index_for_edge*/,  // (P*E)
      TView<Int, 1, D> block_type_n_conn,             // T
      TView<Int, 2, D>
          block_type_polymeric_conn_index  // T x 2 - 2 is for "down" and "up"
                                           // connections.
      ) -> Pack<Int, 3, D> {
    using namespace tmol::score::common;
    LAUNCH_BOX_32;
    int const n_poses = pose_stack_block_type.size(0);
    int const max_n_blocks = pose_stack_block_type.size(1);
    int const max_n_ff_edges_per_pose = ff_edges.size(1);

    auto connections_t = Pack<Int, 3, D>::full({n_poses, max_n_blocks, 2}, -1);
    auto connections = connections_t.view;

    // Jumps use n_conn. Roots and leaves use the extra slot n_conn + 1.
    auto output_connection =
        [=] TMOL_DEVICE_FUNC(int pose, int block, int type, int edge) -> Int {
      if (edge == -1) return block_type_n_conn[type] + 1;
      auto const info = ff_edges[pose][edge];
      if (info[0] == ff_polymer_edge)
        return block_type_polymeric_conn_index[type][block < info[2] ? 1 : 0];
      if (info[0] == ff_chemical_edge) return info[3];
      return block_type_n_conn[type];
    };
    auto get_parent_connections = [=] TMOL_DEVICE_FUNC(int i) {
      int const pose = i / max_n_blocks;
      int const block = i % max_n_blocks;
      int const type = pose_stack_block_type[pose][block];
      if (type == -1) return;
      int const edge = first_ff_edge_for_block[pose][block];
      int const parent = pose_stack_ff_parent[pose][block];
      if (parent == -1) {
        connections[pose][block][0] = block_type_n_conn[type] + 1;
        connections[pose][block][1] =
            output_connection(pose, block, type, edge);
        return;
      }
      int const kind = ff_edges[pose][edge][0];
      if (kind != ff_polymer_edge && kind != ff_chemical_edge) {
        connections[pose][block][0] = block_type_n_conn[type];
        return;
      }
      bool const same_edge = first_ff_edge_for_block[pose][parent] == edge;
      if (kind == ff_polymer_edge) {
        connections[pose][block][0] =
            block_type_polymeric_conn_index[type][parent < block ? 0 : 1];
        if (same_edge) {
          int const parent_type = pose_stack_block_type[pose][parent];
          connections[pose][parent][1] =
              block_type_polymeric_conn_index[parent_type]
                                             [parent < block ? 1 : 0];
        }
      } else {
        int const exit = ff_edges[pose][edge][3];
        connections[pose][block][0] =
            pose_stack_inter_residue_connections[pose][parent][exit][1];
        if (same_edge) connections[pose][parent][1] = exit;
      }
    };
    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_poses * max_n_blocks, get_parent_connections);

    // Also handle the first output connection for the end residue of each edge
    auto set_output_conn_for_edge_end = ([=] TMOL_DEVICE_FUNC(int i) {
      int const pose = i / max_n_ff_edges_per_pose;
      int const edge = i % max_n_ff_edges_per_pose;
      Int edge_type, start_raw, end_raw;
      if (!load_valid_ff_edge(
              ff_edges[pose][edge],
              max_n_blocks,
              edge_type,
              start_raw,
              end_raw))
        return;

      int const edge_end_block = static_cast<int>(end_raw);
      int const block_type = pose_stack_block_type[pose][edge_end_block];
      if (block_type == -1) return;
      int const edge_first_child = first_child_of_ff_edge[pose][edge];
      connections[pose][edge_end_block][1] =
          output_connection(pose, edge_end_block, block_type, edge_first_child);
    });
    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_poses * max_n_ff_edges_per_pose, set_output_conn_for_edge_end);

    return connections_t;
  }

  static auto get_kfo_atom_parents(
      Context& mgr,
      TView<Int, 2, D> pose_stack_block_type,                 // P x L
      TView<Int, 4, D> pose_stack_inter_residue_connections,  // P x L x C x 2
      TView<Int, 2, D> pose_stack_ff_parent,                  // P x L
      TView<Int, 3, D> pose_stack_block_in_and_first_out,     // P x L x 2
      TView<Int, 3, D> block_type_parents,                    // T x O x A
      TView<Int, 2, D> kfo_2_orig_mapping,                    // K x 3
      TView<Int, 3, D> atom_kfo_index,                        // P x L x A
      TView<Int, 1, D> block_type_jump_atom,                  // T
      TView<Int, 1, D> block_type_n_conn,                     // T
      TView<Int, 2, D> block_type_conn_atom                   // T x C
      ) -> std::tuple<Pack<Int, 1, D>, Pack<Int, 1, D>> {
    int const n_kfo_atoms = kfo_2_orig_mapping.size(0);
    LAUNCH_BOX_32;

    auto kfo_parent_atoms_t = Pack<Int, 1, D>::zeros({n_kfo_atoms});
    auto kfo_grandparent_atoms_t = Pack<Int, 1, D>::zeros({n_kfo_atoms});
    auto kfo_parent_atoms = kfo_parent_atoms_t.view;
    auto kfo_grandparent_atoms = kfo_grandparent_atoms_t.view;

    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_kfo_atoms, [=] TMOL_DEVICE_FUNC(int i) {
          int const pose = kfo_2_orig_mapping[i][0];
          if (pose == -1) return;
          int const block = kfo_2_orig_mapping[i][1];
          int const atom = kfo_2_orig_mapping[i][2];
          int const block_type = pose_stack_block_type[pose][block];
          int const conn_to_parent =
              pose_stack_block_in_and_first_out[pose][block][0];
          int const bt_parent =
              block_type_parents[block_type][conn_to_parent][atom];
          if (bt_parent >= 0) {
            kfo_parent_atoms[i] = atom_kfo_index[pose][block][bt_parent];
            return;
          }
          int const parent_block = pose_stack_ff_parent[pose][block];
          if (parent_block == -1) {
            kfo_parent_atoms[i] = 0;
            return;
          }
          int const ptype = pose_stack_block_type[pose][parent_block];
          int const patom =
              conn_to_parent == block_type_n_conn[block_type]
                  ? block_type_jump_atom[ptype]
                  : block_type_conn_atom[ptype]
                                        [pose_stack_inter_residue_connections
                                             [pose][block][conn_to_parent][1]];
          kfo_parent_atoms[i] = atom_kfo_index[pose][parent_block][patom];
        });

    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_kfo_atoms, [=] TMOL_DEVICE_FUNC(int i) {
          kfo_grandparent_atoms[i] = kfo_parent_atoms[kfo_parent_atoms[i]];
        });
    return {kfo_parent_atoms_t, kfo_grandparent_atoms_t};
  }

  static auto get_children(
      Context& mgr,
      TView<Int, 2, D> pose_stack_block_type,
      TView<Int, 3, D> pose_stack_block_in_and_first_out,
      TView<Int, 2, D> kfo_2_orig_mapping,
      TView<Int, 1, D> kfo_parent_atoms,
      TView<Int, 1, D> block_type_n_conn)
      -> std::tuple<
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<bool, 1, D>> {
    using namespace tmol::score::common;
    int const n_kfo_atoms = kfo_2_orig_mapping.size(0);
    LAUNCH_BOX_32;

    auto child_list_t = Pack<Int, 1, D>::full({n_kfo_atoms}, -1);
    auto child_list_span_t = Pack<Int, 1, D>::zeros({n_kfo_atoms + 1});
    auto n_children_t = Pack<Int, 1, D>::zeros({n_kfo_atoms + 1});
    auto inserted_t = Pack<Int, 1, D>::zeros({n_kfo_atoms});
    auto is_atom_jump_t = Pack<bool, 1, D>::zeros({n_kfo_atoms});
    auto child_list = child_list_t.view;
    auto child_list_span = child_list_span_t.view;
    auto n_children = n_children_t.view;
    auto inserted = inserted_t.view;
    auto is_atom_jump = is_atom_jump_t.view;

    DeviceDispatch<D>::template forall<
        launch_t>(mgr, n_kfo_atoms, [=] TMOL_DEVICE_FUNC(int i) {
      int const parent = kfo_parent_atoms[i];
      if (parent == i) return;
      accumulate<D, Int>::add(n_children[parent], 1);
      int const pose = kfo_2_orig_mapping[i][0];
      int const block = kfo_2_orig_mapping[i][1];
      is_atom_jump[i] =
          parent == 0
          || (kfo_2_orig_mapping[parent][1] != block
              && pose_stack_block_in_and_first_out[pose][block][0]
                     >= block_type_n_conn[pose_stack_block_type[pose][block]]);
    });

    DeviceDispatch<D>::template scan<tmol::portable::scan_type::exclusive>(
        mgr,
        n_children.data(),
        child_list_span.data(),
        n_kfo_atoms + 1,
        tmol::portable::plus_t<Int>());

    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_kfo_atoms, [=] TMOL_DEVICE_FUNC(int i) {
          int const parent = kfo_parent_atoms[i];
          if (parent == i) return;
          int const offset = accumulate<D, Int>::add(inserted[parent], 1);
          child_list[child_list_span[parent] + offset] = i;
        });

    // GPU insertion order varies. Sort each span by atom index, including
    // jumps. The terminal offset excludes unused storage from the last span.
    DeviceDispatch<D>::segmented_sort(
        mgr,
        child_list.data(),
        n_kfo_atoms,
        child_list_span.data(),
        n_kfo_atoms + 1,
        tmol::portable::less_t<Int>());
    return {n_children_t, child_list_span_t, child_list_t, is_atom_jump_t};
  }

  static auto get_id_and_frame_xyz(
      Context& mgr,
      int64_t const max_n_pose_atoms,
      TView<Int, 2, D> pose_stack_block_coord_offset,
      TView<Int, 2, D> kfo_2_orig_mapping,  // K x 3
      TView<Int, 1, D> parents,             // K
      TView<Int, 1, D> child_list_span,     // K+1
      TView<Int, 1, D> child_list,          // K
      TView<bool, 1, D> is_atom_jump        // K
      )
      -> std::tuple<
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<bool, 2, D>> {
    LAUNCH_BOX_32;
    int const n_kintree_nodes = checked_int_extent(parents.size(0));

    auto id_t = Pack<Int, 1, D>::zeros({n_kintree_nodes});
    auto frame_x_t = Pack<Int, 1, D>::zeros({n_kintree_nodes});
    auto frame_y_t = Pack<Int, 1, D>::zeros({n_kintree_nodes});
    auto frame_z_t = Pack<Int, 1, D>::zeros({n_kintree_nodes});
    auto keep_dof_fixed_t = Pack<bool, 2, D>::zeros({n_kintree_nodes, 9});
    auto id = id_t.view;
    auto frame_x = frame_x_t.view;
    auto frame_y = frame_y_t.view;
    auto frame_z = frame_z_t.view;
    auto keep_dof_fixed = keep_dof_fixed_t.view;

    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_kintree_nodes, [=] TMOL_DEVICE_FUNC(int i) {
          if (i == 0) {
            id[i] = -1;
          } else {
            int const pose = kfo_2_orig_mapping[i][0],
                      block = kfo_2_orig_mapping[i][1],
                      atom = kfo_2_orig_mapping[i][2];
            id[i] = pose * max_n_pose_atoms
                    + pose_stack_block_coord_offset[pose][block] + atom;
          }
          frame_x[i] = i;
          int const parent = parents[i];
          frame_y[i] = parent;
          frame_z[i] = parents[parent];
        });

    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_kintree_nodes, [=] TMOL_DEVICE_FUNC(int i) {
          if (!is_atom_jump[i]) return;
          // Prefer a child and its first bonded child, then two bonded
          // siblings. An incomplete stub inherits the nearest usable ancestor.
          int source = i, c1 = -1, c2 = -1;
          while (true) {
            c1 = -1;
            for (int j = child_list_span[source];
                 j < child_list_span[source + 1];
                 ++j) {
              int const child = child_list[j];
              if (is_atom_jump[child]) continue;
              if (c1 == -1) {
                c1 = child;
              } else {
                c2 = child;
                break;
              }
            }
            if (c1 != -1) {
              for (int j = child_list_span[c1]; j < child_list_span[c1 + 1];
                   ++j) {
                int const child = child_list[j];
                if (!is_atom_jump[child]) {
                  c2 = child;
                  break;
                }
              }
            }
            if (c2 != -1) break;
            if (parents[source] == source) return;
            source = parents[source];
          }
          frame_x[i] = c1;
          frame_y[i] = i;
          frame_z[i] = c2;
          // A root jump always establishes the first child's frame, even when
          // the search reached the virtual root. Other inherited stubs do not.
          bool const local = parents[i] == 0 || source == i;
          if (local) {
            frame_x[c1] = c1;
            frame_y[c1] = i;
            frame_z[c1] = c2;
          }
          for (int j = child_list_span[i] + (local ? 1 : 0);
               j < child_list_span[i + 1];
               ++j) {
            int const child = child_list[j];
            if (is_atom_jump[child] || (local && child == c1)) continue;
            frame_x[child] = local ? child : c1;
            frame_y[child] = i;
            frame_z[child] = local ? c1 : c2;
          }
        });

    // Fix degenerate bonded angles and torsions where the atom also defines
    // its parent or grandparent jump frame.
    int const n_dofs = 9;
    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_kintree_nodes * n_dofs, [=] TMOL_DEVICE_FUNC(int i) {
          int const atom = i / n_dofs, dof = i % n_dofs;
          if (is_atom_jump[atom]) {
            if (atom == 0 || dof >= 6) keep_dof_fixed[atom][dof] = true;
            return;
          }
          int const parent = parents[atom];
          if (is_atom_jump[parent]) {
            if ((frame_y[parent] == atom
                 && (dof == bond_dof_theta || dof == bond_dof_phi_p))
                || (frame_z[parent] == atom && dof == bond_dof_phi_p))
              keep_dof_fixed[atom][dof] = true;
            return;
          }
          int const grandparent = parents[parent];
          if (is_atom_jump[grandparent] && frame_z[grandparent] == atom) {
            // Only the frame-z atom writes its parent's phi_c.
            if (dof == bond_dof_phi_c)
              keep_dof_fixed[parent][dof] = true;
            else if (dof == bond_dof_phi_p)
              keep_dof_fixed[atom][dof] = true;
          }
        });

    return {id_t, frame_x_t, frame_y_t, frame_z_t, keep_dof_fixed_t};
  }

  static auto get_jump_atom_indices(
      Context& mgr,
      TView<Int, 3, D> ff_edges,               // P x E x 4
      TView<Int, 2, D> pose_stack_block_type,  // P x L
      TView<Int, 1, D> block_type_jump_atom    // T
      ) -> std::tuple<Pack<Int, 3, D>, Pack<Int, 2, D>> {
    // Jumps map (pose, edge) to (downstream block, atom). Root jumps map
    // (pose, block) directly to the atom. Both use -1 for absent entries.
    LAUNCH_BOX_32;
    int const n_poses = checked_int_extent(pose_stack_block_type.size(0));
    int64_t const max_n_blocks = pose_stack_block_type.size(1);
    int const max_n_edges = checked_int_extent(ff_edges.size(1));
    checked_int_product(n_poses, max_n_edges);
    assert(ff_edges.size(0) == n_poses);
    assert(pose_stack_block_type.size(1));

    auto atom_for_jump_t = Pack<Int, 3, D>::full({n_poses, max_n_edges, 2}, -1);
    auto atom_for_root_jump_t = Pack<Int, 2, D>::full(
        {static_cast<int64_t>(n_poses), max_n_blocks}, -1);
    auto atom_for_jump = atom_for_jump_t.view;
    auto atom_for_root_jump = atom_for_root_jump_t.view;

    int64_t const n_block_types = block_type_jump_atom.size(0);
    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_poses * max_n_edges, [=] TMOL_DEVICE_FUNC(int i) {
          int const pose = i / max_n_edges, edge = i % max_n_edges;
          Int edge_type, start_raw, end_raw;
          if (!load_valid_ff_edge(
                  ff_edges[pose][edge],
                  max_n_blocks,
                  edge_type,
                  start_raw,
                  end_raw)
              || (edge_type != static_cast<Int>(ff_jump_edge)
                  && edge_type != static_cast<Int>(ff_root_jump_edge)))
            return;
          int64_t const end_block = static_cast<int64_t>(end_raw);
          Int const bt_raw = pose_stack_block_type[pose][end_block];
          if (!valid_index(bt_raw, n_block_types)) return;
          Int const jump_atom =
              block_type_jump_atom[static_cast<int64_t>(bt_raw)];
          if (edge_type == static_cast<Int>(ff_jump_edge)) {
            Int const jump_ind_raw = ff_edges[pose][edge][3];
            if (!valid_index(jump_ind_raw, max_n_edges)) return;
            int const jump_ind = static_cast<int>(jump_ind_raw);
            atom_for_jump[pose][jump_ind][0] = end_raw;
            atom_for_jump[pose][jump_ind][1] = jump_atom;
          } else {
            atom_for_root_jump[pose][end_block] = jump_atom;
          }
        });
    return {atom_for_jump_t, atom_for_root_jump_t};
  }

  static auto calculate_ff_edge_delays(
      Context& /*mgr*/,

      TView<Int, 2, D> /*pose_stack_block_coord_offset*/,  // P x L
      TView<Int, 2, D> pose_stack_block_type,              // x - P x L
      TView<Int, 3, Device::CPU> ff_edges_cpu,  // y - P x E x 4 -- 0: type, 1:
                                                // start, 2: stop, 3: jump ind
      TView<Int, 5, D> block_type_kts_conn_info,  // y - T x I x O x C x 2 -- 2
                                                  // is for gen (0) and scan (1)
      TView<Int, 5, D> block_type_nodes_for_gens,  // y - T x I x O x G x N
      TView<Int, 5, D>
          block_type_scan_path_seg_starts,  // y - T x I x O x G x S
      TView<Int, 2, Device::CPU> pose_stack_block_type_cpu,
      TView<Int, 4, Device::CPU> pose_stack_inter_res_conn_cpu,
      TView<Int, 5, Device::CPU> block_type_kts_conn_info_cpu,
      TView<Int, 2, Device::CPU> block_type_polymeric_conn_index_cpu,
      TView<Int, 1, Device::CPU> block_type_n_conn_cpu)
      -> std::tuple<
          Pack<Int, 2, Device::CPU>,  // dfs_order_of_ff_edges_t
          Pack<Int, 1, Device::CPU>,  // n_ff_edges_t
          Pack<Int, 2, Device::CPU>,  // ff_edge_parent_t
          Pack<Int, 2, Device::CPU>,  // first_ff_edge_for_block_cpu_t
          Pack<Int, 2, Device::CPU>,  // pose_stack_ff_parent_t
          Pack<Int, 2, Device::CPU>,  // max_gen_depth_of_ff_edge_t
          Pack<Int, 2, Device::CPU>,  // first_child_of_ff_edge_t
          Pack<Int, 2, Device::CPU>,  // delay_for_edge_t
          Pack<Int, 1, Device::CPU>   // toposort_order_of_edges_t
          > {
    (void)block_type_kts_conn_info;
    (void)block_type_scan_path_seg_starts;
    int const n_poses = pose_stack_block_type.size(0);
    int const max_n_blocks = pose_stack_block_type.size(1);
    int const max_n_edges_per_ff = ff_edges_cpu.size(1);

    int const max_n_gens_per_bt = block_type_nodes_for_gens.size(3);

    // Traverse each fold tree depth first so parents precede children.
    auto dfs_order_t =
        Pack<Int, 2, Device::CPU>::zeros({n_poses, max_n_edges_per_ff});
    auto ff_edge_parent_t =
        Pack<Int, 2, Device::CPU>::full({n_poses, max_n_edges_per_ff}, -1);
    auto n_ff_edges_t = Pack<Int, 1, Device::CPU>::zeros({n_poses});
    auto first_ff_edge_for_block_cpu_t =
        Pack<Int, 2, Device::CPU>::full({n_poses, max_n_blocks}, -1);
    auto pose_stack_ff_parent_t =
        Pack<Int, 2, Device::CPU>::full({n_poses, max_n_blocks}, -1);
    auto first_child_of_ff_edge_t =
        Pack<Int, 2, Device::CPU>::full({n_poses, max_n_edges_per_ff}, -1);
    auto max_gen_depth_of_ff_edge_t =
        Pack<Int, 2, Device::CPU>::zeros({n_poses, max_n_edges_per_ff});
    auto delay_for_edge_t =
        Pack<Int, 2, Device::CPU>::zeros({n_poses, max_n_edges_per_ff});
    auto topo_sort_index_for_edge_t =
        Pack<Int, 1, Device::CPU>::full({n_poses * max_n_edges_per_ff}, -1);

    auto dfs_order = dfs_order_t.view;
    auto ff_edge_parent = ff_edge_parent_t.view;
    auto n_ff_edges = n_ff_edges_t.view;
    auto first_ff_edge_for_block = first_ff_edge_for_block_cpu_t.view;
    auto pose_stack_ff_parent = pose_stack_ff_parent_t.view;
    auto first_child_of_ff_edge = first_child_of_ff_edge_t.view;
    auto max_gen_depth_of_ff_edge = max_gen_depth_of_ff_edge_t.view;
    auto delay_for_edge = delay_for_edge_t.view;
    auto topo_sort_index_for_edge = topo_sort_index_for_edge_t.view;

    std::vector<std::vector<std::vector<std::pair<int, int>>>> ff_children;
    std::vector<std::vector<int>> edge_parent_for_block;
    ff_children.reserve(n_poses);
    edge_parent_for_block.reserve(n_poses);
    for (int pose = 0; pose < n_poses; ++pose) {
      ff_children.emplace_back(max_n_blocks);
      edge_parent_for_block.emplace_back(max_n_blocks, -1);
    }
    std::vector<std::vector<int>> root_jump_blocks(n_poses);
    std::vector<int> dfs_counts(n_poses, 0);

    constexpr int64_t kIntMax =
        static_cast<int64_t>(std::numeric_limits<Int>::max());

    for (int pose = 0; pose < n_poses; ++pose) {
      int64_t n_non_sentinel = 0;
      for (int edge = 0; edge < max_n_edges_per_ff; ++edge) {
        Int etype, start_raw, end_raw;
        if (!load_valid_ff_edge(
                ff_edges_cpu[pose][edge],
                max_n_blocks,
                etype,
                start_raw,
                end_raw))
          continue;
        if (static_cast<int64_t>(edge) > kIntMax) {
          throw std::overflow_error("ff_edges index exceeds Int numeric limit");
        }
        ++n_non_sentinel;
        int const end = static_cast<int>(end_raw);
        if (etype == static_cast<Int>(ff_root_jump_edge)) {
          edge_parent_for_block[pose][end] = edge;
          root_jump_blocks[pose].push_back(end);
        } else {
          int const start = static_cast<int>(start_raw);
          edge_parent_for_block[pose][end] = edge;
          ff_children[pose][start].push_back({end, edge});
        }
      }
      if (n_non_sentinel > kIntMax) {
        throw std::overflow_error("ff_edges count exceeds Int numeric limit");
      }
      n_ff_edges[pose] = static_cast<Int>(n_non_sentinel);
      for (int edge = 0; edge < max_n_edges_per_ff; ++edge) {
        Int const etype = ff_edges_cpu[pose][edge][0];
        if (is_nonroot_ff_edge(etype)) {
          Int const start_raw = ff_edges_cpu[pose][edge][1],
                    end_raw = ff_edges_cpu[pose][edge][2];
          if (valid_index(start_raw, max_n_blocks)
              && valid_index(end_raw, max_n_blocks))
            ff_edge_parent[pose][edge] =
                edge_parent_for_block[pose][static_cast<int>(start_raw)];
        }
      }

      // Depth-first traversal so parents precede children.
      int count_dfs = 0;
      std::vector<std::pair<int, int>> stack;
      for (int root_block : root_jump_blocks[pose])
        stack.push_back({root_block, edge_parent_for_block[pose][root_block]});
      while (!stack.empty()) {
        auto const [block, edge] = stack.back();
        stack.pop_back();
        dfs_order[pose][count_dfs++] = edge;
        for (auto const& child : ff_children[pose][block])
          stack.push_back(child);
      }
      dfs_counts[pose] = count_dfs;

      // An edge builds its end block and any interior polymer blocks.
      for (int k = 0; k < count_dfs; ++k) {
        int const edge = dfs_order[pose][k];
        if (edge == -1) break;
        Int etype, start_raw, end_raw;
        if (!load_valid_ff_edge(
                ff_edges_cpu[pose][edge],
                max_n_blocks,
                etype,
                start_raw,
                end_raw))
          continue;
        int const end = static_cast<int>(end_raw);
        if (etype == static_cast<Int>(ff_polymer_edge)) {
          int const start = static_cast<int>(start_raw);
          int const inc = (start < end) ? 1 : -1;
          for (int b = start + inc, prev = start; b != end + inc;
               prev = b, b += inc) {
            first_ff_edge_for_block[pose][b] = edge;
            pose_stack_ff_parent[pose][b] = prev;
          }
        } else if (
            etype == static_cast<Int>(ff_jump_edge)
            || etype == static_cast<Int>(ff_chemical_edge)) {
          int const start = static_cast<int>(start_raw);
          first_ff_edge_for_block[pose][end] = edge;
          pose_stack_ff_parent[pose][end] = start;
        } else if (etype == static_cast<Int>(ff_root_jump_edge)) {
          first_ff_edge_for_block[pose][end] = edge;
          pose_stack_ff_parent[pose][end] = -1;
        }
      }
    }

    // Departure generation of a child edge is a property of the parent block's
    // atom tree. The first child continues the parent's path at generation 0.
    auto conn_to_parent_of_block = [&](int pose, int block, int edge) -> int {
      Int const etype = ff_edges_cpu[pose][edge][0];
      Int const estart = ff_edges_cpu[pose][edge][1];
      int const bt = pose_stack_block_type_cpu[pose][block];
      if (etype == static_cast<Int>(ff_polymer_edge))
        return block_type_polymeric_conn_index_cpu
            [bt]
            [static_cast<int64_t>(estart) < static_cast<int64_t>(block) ? 0
                                                                        : 1];
      if (etype == static_cast<Int>(ff_chemical_edge))
        return pose_stack_inter_res_conn_cpu[pose][estart]
                                            [ff_edges_cpu[pose][edge][3]][1];
      return block_type_n_conn_cpu[bt]
             + (etype == static_cast<Int>(ff_root_jump_edge) ? 1 : 0);
    };
    auto conn_toward_child = [&](int pose, int block, int child_edge) -> int {
      Int const etype = ff_edges_cpu[pose][child_edge][0];
      Int const eend = ff_edges_cpu[pose][child_edge][2];
      int const bt = pose_stack_block_type_cpu[pose][block];
      if (etype == static_cast<Int>(ff_polymer_edge))
        return block_type_polymeric_conn_index_cpu
            [bt]
            [static_cast<int64_t>(block) < static_cast<int64_t>(eend) ? 1 : 0];
      if (etype == static_cast<Int>(ff_chemical_edge))
        return ff_edges_cpu[pose][child_edge][3];
      return block_type_n_conn_cpu[bt];
    };
    auto departure_gen = [&](int pose,
                             int block,
                             int edge,
                             int first_child,
                             int child_edge) -> int {
      if (child_edge == first_child) return 0;
      int const bt = pose_stack_block_type_cpu[pose][block];
      int const n_conn = block_type_n_conn_cpu[bt];
      int const child_conn = conn_toward_child(pose, block, child_edge);
      if (child_conn < 0 || child_conn >= n_conn) return 1;
      int const in_conn = conn_to_parent_of_block(pose, block, edge);
      int const out_conn = first_child == -1
                               ? n_conn + 1
                               : conn_toward_child(pose, block, first_child);
      int const gen =
          block_type_kts_conn_info_cpu[bt][in_conn][out_conn][child_conn][0];
      return gen < 0 ? 1 : gen;
    };

    // Reverse DFS: pick deepest first child and compute subtree gen depth.
    // Forward DFS: propagate delays from root (0) to children.
    int max_delay = 0;
    for (int pose = 0; pose < n_poses; ++pose) {
      int const n_dfs = dfs_counts[pose];
      for (int k = n_dfs - 1; k >= 0; --k) {
        int const edge = dfs_order[pose][k];
        if (edge < 0) continue;
        Int const end_raw = ff_edges_cpu[pose][edge][2];
        if (!valid_index(end_raw, max_n_blocks)) continue;
        int const end = static_cast<int>(end_raw);
        int max_child_depth = -1, first_child = -1;
        for (auto const& child : ff_children[pose][end]) {
          int const d = max_gen_depth_of_ff_edge[pose][child.second];
          if (d > max_child_depth) {
            max_child_depth = d;
            first_child = child.second;
          }
        }
        first_child_of_ff_edge[pose][edge] = first_child;

        int edge_gen_depth = max_n_gens_per_bt;
        for (auto const& child : ff_children[pose][end]) {
          int const dep =
              departure_gen(pose, end, edge, first_child, child.second);
          edge_gen_depth = std::max(
              edge_gen_depth,
              int(max_gen_depth_of_ff_edge[pose][child.second]) + dep);
        }
        max_gen_depth_of_ff_edge[pose][edge] = edge_gen_depth;
      }
      for (int k = 0; k < n_dfs; ++k) {
        int const edge = dfs_order[pose][k];
        if (edge < 0) continue;
        Int const end_raw = ff_edges_cpu[pose][edge][2];
        if (!valid_index(end_raw, max_n_blocks)) continue;
        int const end = static_cast<int>(end_raw);
        int const first_child = first_child_of_ff_edge[pose][edge];
        int const edge_delay = delay_for_edge[pose][edge];
        for (auto const& child : ff_children[pose][end]) {
          int const d =
              edge_delay
              + departure_gen(pose, end, edge, first_child, child.second);
          delay_for_edge[pose][child.second] = d;
          max_delay = std::max(max_delay, d);
        }
      }
    }

    // Order paths by delay, then breadth-first by path root, following each
    // first-child chain before moving on to the next path.
    std::vector<std::vector<int>> roots_by_gen(max_delay + 1);
    for (int pose = 0; pose < n_poses; ++pose)
      for (int root_block : root_jump_blocks[pose])
        roots_by_gen[0].push_back(
            pose * max_n_edges_per_ff
            + first_ff_edge_for_block[pose][root_block]);

    int64_t topo_sort_ind = 0;
    for (size_t delay = 0; delay < roots_by_gen.size(); ++delay) {
      auto roots = std::move(roots_by_gen[delay]);
      for (int root_edge : roots) {
        int const pose = root_edge / max_n_edges_per_ff;
        for (int cur = root_edge % max_n_edges_per_ff; cur != -1;
             cur = first_child_of_ff_edge[pose][cur]) {
          if (topo_sort_ind > kIntMax) {
            throw std::overflow_error(
                "toposort edge index exceeds Int numeric limit");
          }
          topo_sort_index_for_edge[pose * max_n_edges_per_ff + cur] =
              static_cast<Int>(topo_sort_ind++);
          int const first_child = first_child_of_ff_edge[pose][cur];
          for (auto const& child :
               ff_children[pose][ff_edges_cpu[pose][cur][2]]) {
            if (child.second != first_child) {
              if (delay + 1 >= roots_by_gen.size())
                roots_by_gen.resize(delay + 2);
              roots_by_gen[delay + 1].push_back(
                  pose * max_n_edges_per_ff + child.second);
            }
          }
        }
      }
    }

    return {
        dfs_order_t,
        n_ff_edges_t,
        ff_edge_parent_t,
        first_ff_edge_for_block_cpu_t,
        pose_stack_ff_parent_t,
        max_gen_depth_of_ff_edge_t,
        first_child_of_ff_edge_t,
        delay_for_edge_t,
        topo_sort_index_for_edge_t};
  }

  struct SegmentLoc {
    bool valid = false;
    int pose = 0, block = 0, block_type = -1, input_conn = 0,
        first_out_conn = 0, gen = 0, segment = 0;
    int local_edge = 0, nonjump_edge = -1, jump_edge = -1;
    int ff_edge_gen = 0, ff_edge_gen_bw = 0;
    int segment_index = 0, segment_index_bw = 0, segment_length = 0,
        extra_atom_count = 0;
    bool is_edge_ft_root = false;
  };

  struct SegmentLocator {
    int n_poses, max_n_blocks, max_edges, max_generations, n_gens_total,
        max_segments;
    TView<Int, 2, D> block_types;
    TView<Int, 3, D> ff_edges;
    TView<Int, 2, D> delay_for_edge;
    TView<Int, 1, D> topo_sort_index_for_edge;
    TView<Int, 2, D> first_edges;
    TView<Int, 3, D> block_connections;
    TView<Int, 4, D> segment_counts;
    TView<Int, 5, D> segment_lengths;
    TView<bool, 2, D> edge_starts_path;
    TView<bool, 2, D> tree_root;
    TView<Int, 4, D> nonjump_edges;
    TView<Int, 4, D> jump_edges;
    TView<Int, 1, D> block_offsets;
    TView<Int, 1, D> block_offsets_bw;

    TMOL_DEVICE_FUNC SegmentLoc operator()(int ind) const {
      SegmentLoc s;
      if (n_poses <= 0 || max_n_blocks <= 0 || max_edges <= 0
          || max_generations <= 0 || max_segments <= 0)
        return s;
      int const pose = ind / (max_n_blocks * max_generations * max_segments);
      if (pose >= n_poses) return s;
      int rem = ind - pose * max_n_blocks * max_generations * max_segments;
      int const block = rem / (max_generations * max_segments);
      rem -= block * max_generations * max_segments;
      int const gen = rem / max_segments, segment = rem % max_segments;
      int const bt = block_types[pose][block];
      if (bt == -1) return s;
      int const in_c = block_connections[pose][block][0];
      int const out_c = block_connections[pose][block][1];
      assert(in_c >= 0 && static_cast<int64_t>(in_c) < segment_counts.size(1));
      assert(
          out_c >= 0 && static_cast<int64_t>(out_c) < segment_counts.size(2));
      int local_edge = first_edges[pose][block];
      if (local_edge < 0 || segment >= segment_counts[bt][in_c][out_c][gen])
        return s;

      // Keep the building edge's delay even when another edge starts here.
      int const edge_delay = delay_for_edge[pose][local_edge];
      int const nj = nonjump_edges[pose][block][gen][segment];
      int extra = 0;
      bool is_ft_root = false;
      if (nj != -1) {
        local_edge = nj;
        is_ft_root = tree_root[pose][local_edge];
        if (is_ft_root) extra = 1;
      }
      int const etype = ff_edges[pose][local_edge][0];
      int je = -1;
      if (etype == ff_jump_edge || etype == ff_root_jump_edge) {
        je = jump_edges[pose][block][gen][segment];
        if (je != -1) {
          local_edge = je;
          is_ft_root = tree_root[pose][local_edge];
          assert(is_ft_root == (etype == ff_root_jump_edge));
          if (edge_starts_path[pose][local_edge]) extra = 1;
        }
      }
      int const ff_gen = gen + edge_delay;
      int const ff_gen_bw = (n_gens_total - 1) - ff_gen;
      int const start = ff_edges[pose][local_edge][1];
      int const end = ff_edges[pose][local_edge][2];
      int rank_fw, rank_bw;
      if (etype != ff_polymer_edge) {
        rank_fw = block == start ? 0 : 1;
        rank_bw = 1 - rank_fw;
      } else {
        rank_fw = start < end ? block - start : start - block;
        rank_bw = start < end ? end - block : block - end;
      }
      int const erank = topo_sort_index_for_edge[pose * max_edges + local_edge];
      int const erank_bw = n_poses * max_edges - 1 - erank;
      int const base_fw = block_offsets[ff_gen * n_poses * max_edges + erank];
      int const base_bw =
          block_offsets_bw[ff_gen_bw * n_poses * max_edges + erank_bw];

      s.valid = true;
      s.pose = pose;
      s.block = block;
      s.block_type = bt;
      s.input_conn = in_c;
      s.first_out_conn = out_c;
      s.gen = gen;
      s.segment = segment;
      s.local_edge = local_edge;
      s.nonjump_edge = nj;
      s.jump_edge = je;
      s.ff_edge_gen = ff_gen;
      s.ff_edge_gen_bw = ff_gen_bw;
      s.segment_index = (rank_fw + base_fw) * max_segments + segment;
      s.segment_index_bw = (rank_bw + base_bw) * max_segments + segment;
      s.segment_length = segment_lengths[bt][in_c][out_c][gen][segment];
      s.extra_atom_count = extra;
      s.is_edge_ft_root = is_ft_root;
      return s;
    }
  };

  static auto get_scans2(
      Context& mgr,
      int64_t const /*max_n_atoms_per_pose*/,
      TView<Int, 2, D> /*pose_stack_block_coord_offset*/,
      TView<Int, 2, D> block_types,
      TView<Int, 4, D> /*pose_stack_inter_residue_connections*/,
      TView<Int, 3, D> ff_edges,
      int64_t const max_delay,
      TView<Int, 2, D> delay_for_edge,
      TView<Int, 1, D> topo_sort_index_for_edge,
      TView<Int, 2, D> first_edges,
      TView<Int, 2, D> /*pose_stack_ff_parent*/,
      TView<Int, 3, D> block_connections,
      TView<Int, 3, D> /*block_type_parents*/,
      TView<Int, 2, D> /*kfo_2_orig_mapping*/,
      TView<Int, 3, D> atom_kfo_index,
      TView<Int, 1, D> block_type_jump_atom,
      TView<Int, 1, D> block_type_n_conn,
      TView<Int, 2, D> block_type_polymeric_conn_index,
      TView<Int, 3, D> /*block_type_n_gens*/,
      TView<Int, 5, D> conn_info,
      TView<Int, 5, D> stencil_nodes,
      TView<Int, 4, D> segment_counts,
      TView<Int, 5, D> segment_starts,
      TView<bool, 5, D> /*block_type_scan_path_seg_is_real*/,
      TView<bool, 5, D> /*block_type_scan_path_seg_is_inter_block*/,
      TView<Int, 5, D> segment_lengths)
      -> std::tuple<
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<Int, 2, D>,
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<Int, 2, D>> {
    return get_scans2_impl(
        mgr,
        block_types,
        ff_edges,
        max_delay,
        delay_for_edge,
        topo_sort_index_for_edge,
        first_edges,
        block_connections,
        atom_kfo_index,
        block_type_jump_atom,
        block_type_n_conn,
        block_type_polymeric_conn_index,
        conn_info,
        stencil_nodes,
        segment_counts,
        segment_starts,
        segment_lengths);
  }

  static auto get_scans2_impl(
      Context& mgr,
      TView<Int, 2, D> block_types,  // P x L
      TView<Int, 3, D> ff_edges,     // P x E x 4
      int64_t const max_delay,
      TView<Int, 2, D> delay_for_edge,                   // P x E
      TView<Int, 1, D> topo_sort_index_for_edge,         // (P*E)
      TView<Int, 2, D> first_edges,                      // P x L
      TView<Int, 3, D> block_connections,                // P x L x 2
      TView<Int, 3, D> atom_kfo_index,                   // P x L x A
      TView<Int, 1, D> block_type_jump_atom,             // T
      TView<Int, 1, D> block_type_n_conn,                // T
      TView<Int, 2, D> block_type_polymeric_conn_index,  // T x 2
      TView<Int, 5, D> conn_info,                        // T x I x O x C x 2
      TView<Int, 5, D> stencil_nodes,                    // T x I x O x G x N
      TView<Int, 4, D> segment_counts,                   // T x I x O x G
      TView<Int, 5, D> segment_starts,                   // T x I x O x G x S
      TView<Int, 5, D> segment_lengths                   // T x I x O x G x S
      )
      -> std::tuple<
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<Int, 2, D>,
          Pack<Int, 1, D>,
          Pack<Int, 1, D>,
          Pack<Int, 2, D>> {
    // A segment is the part of a scan path within one block. Lay out segments
    // by generation, topologically sorted edge, block on edge, then segment.
    // Prefix sums of segment lengths and root flags locate nodes and scans.
    // Reverse both generation and edge order for the backward pass.
    using namespace score::common;
    LAUNCH_BOX_32;

    int64_t const n_poses_64 = block_types.size(0);
    int64_t const max_n_blocks_64 = block_types.size(1);
    int64_t const max_edges_64 = ff_edges.size(1);
    int const max_generations = checked_int_extent(stencil_nodes.size(3));
    int64_t const max_segments_64 = segment_starts.size(4);
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    if (max_delay < 0
        || static_cast<int64_t>(max_delay)
               > kMaxInt - static_cast<int64_t>(max_generations) - 2) {
      throw std::overflow_error(
          "get_scans2 max_delay exceeds 32-bit int limit");
    }
    int const n_gens_total = static_cast<int>(
        static_cast<int64_t>(max_generations) + static_cast<int64_t>(max_delay)
        + 1);

    if (n_poses_64 == 0 || max_n_blocks_64 == 0 || max_edges_64 == 0
        || max_generations == 0 || max_segments_64 == 0) {
      return {
          Pack<Int, 1, D>::zeros({0}),
          Pack<Int, 1, D>::zeros({0}),
          Pack<Int, 2, D>::zeros({n_gens_total + 1, 2}),
          Pack<Int, 1, D>::zeros({0}),
          Pack<Int, 1, D>::zeros({0}),
          Pack<Int, 2, D>::zeros({n_gens_total + 1, 2})};
    }

    int const n_poses = checked_int_extent(n_poses_64);
    int const max_n_blocks = checked_int_extent(max_n_blocks_64);
    int const max_edges = checked_int_extent(max_edges_64);
    int const max_segments = checked_int_extent(max_segments_64);
    checked_int_product(checked_int_product(n_poses, max_edges), n_gens_total);
    checked_int_product(
        checked_int_product(
            checked_int_product(n_poses, max_n_blocks), max_generations),
        max_segments);

    // A child at the same delay continues its parent's forward path and
    // clears the parent's backward root. Delayed children start new paths.
    auto segment_ends_path_t = Pack<Int, 4, D>::zeros(
        {n_poses, max_n_blocks, max_generations, max_segments});
    auto segment_ends_path = segment_ends_path_t.view;
    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_poses * max_edges, [=] TMOL_DEVICE_FUNC(int i) {
          int const pose = i / max_edges, edge = i % max_edges;
          Int etype, start_raw, end_raw;
          if (!load_valid_ff_edge(
                  ff_edges[pose][edge], max_n_blocks, etype, start_raw, end_raw)
              || topo_sort_index_for_edge[pose * max_edges + edge] < 0)
            return;
          int const end = static_cast<int>(end_raw);
          int const bt = block_types[pose][end];
          int const in_c = block_connections[pose][end][0];
          int const out_c = block_connections[pose][end][1];
          int const n_conn = block_type_n_conn[bt];
          for (int j = 0; j < n_conn; ++j) {
            if (j == in_c || j == out_c) continue;
            int const j_gen = conn_info[bt][in_c][out_c][j][0];
            if (j_gen != -1)
              segment_ends_path[pose][end][j_gen]
                               [conn_info[bt][in_c][out_c][j][1]] = true;
          }
        });

    auto edge_starts_path_t = Pack<bool, 2, D>::zeros({n_poses, max_edges});
    auto tree_root_t = Pack<bool, 2, D>::zeros({n_poses, max_edges});
    auto edge_starts_path_bw_t = Pack<bool, 2, D>::ones({n_poses, max_edges});
    auto nonjump_edges_t = Pack<Int, 4, D>::full(
        {n_poses, max_n_blocks, max_generations, max_segments}, -1);
    auto nonjump_edges_bw_t = Pack<Int, 4, D>::full(
        {n_poses, max_n_blocks, max_generations, max_segments}, -1);
    auto jump_edges_t = Pack<Int, 4, D>::full(
        {n_poses, max_n_blocks, max_generations, max_segments}, -1);
    auto edge_starts_path = edge_starts_path_t.view;
    auto tree_root = tree_root_t.view;
    auto edge_starts_path_bw = edge_starts_path_bw_t.view;
    auto nonjump_edges = nonjump_edges_t.view;
    auto nonjump_edges_bw = nonjump_edges_bw_t.view;
    auto jump_edges = jump_edges_t.view;

    // Mark path roots and map each root segment to its pose-local edge index.
    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_poses * max_edges, [=] TMOL_DEVICE_FUNC(int i) {
          int const pose = i / max_edges, edge = i % max_edges;
          Int etype, start_raw, end_raw;
          if (!load_valid_ff_edge(
                  ff_edges[pose][edge], max_n_blocks, etype, start_raw, end_raw)
              || topo_sort_index_for_edge[pose * max_edges + edge] < 0)
            return;
          int const start = static_cast<int>(start_raw);
          int const end = static_cast<int>(end_raw);
          if (etype == static_cast<Int>(ff_root_jump_edge)) {
            tree_root[pose][edge] = true;
            edge_starts_path[pose][edge] = true;
            jump_edges[pose][end][0][0] = edge;
            return;
          }
          int const first_start = first_edges[pose][start];
          if (delay_for_edge[pose][edge] != delay_for_edge[pose][first_start])
            edge_starts_path[pose][edge] = true;
          else
            edge_starts_path_bw[pose][first_start] = false;

          if (etype == static_cast<Int>(ff_jump_edge)) {
            jump_edges[pose][end][0][0] = edge;
            return;
          }
          int const start_bt = block_types[pose][start];
          int const in_c = block_connections[pose][start][0];
          int const out_c = block_connections[pose][start][1];
          int const clear_conn = etype == static_cast<Int>(ff_chemical_edge)
                                     ? ff_edges[pose][edge][3]
                                     : (start < end ? 1 : 0);
          int const cgen = conn_info[start_bt][in_c][out_c][clear_conn][0];
          if (cgen != -1)
            segment_ends_path[pose][start][cgen]
                             [conn_info[start_bt][in_c][out_c][clear_conn][1]] =
                                 false;

          int const out_conn =
              etype == static_cast<Int>(ff_chemical_edge)
                  ? ff_edges[pose][edge][3]
                  : block_type_polymeric_conn_index[start_bt]
                                                   [start < end ? 1 : 0];
          int const exit_gen = conn_info[start_bt][in_c][out_c][out_conn][0];
          int const exit_seg = conn_info[start_bt][in_c][out_c][out_conn][1];
          if (exit_gen != 0) {
            nonjump_edges[pose][start][exit_gen][exit_seg] = edge;
          } else {
            int const next_res = etype == static_cast<Int>(ff_chemical_edge)
                                     ? end
                                     : start + (start < end ? 1 : -1);
            nonjump_edges[pose][next_res][0][0] = edge;
          }
          nonjump_edges_bw[pose][end][0][0] = edge;
        });

    // Count blocks per generation and topologically sorted edge.
    int const n_gens_x_n_edges = n_gens_total * n_poses * max_edges;
    auto block_counts_tp = Pack<Int, 1, D>::zeros({n_gens_x_n_edges});
    auto block_counts_bw_tp = Pack<Int, 1, D>::zeros({n_gens_x_n_edges});
    auto block_offsets_tp = Pack<Int, 1, D>::zeros({n_gens_x_n_edges});
    auto block_offsets_bw_tp = Pack<Int, 1, D>::zeros({n_gens_x_n_edges});
    auto block_counts = block_counts_tp.view;
    auto block_counts_bw = block_counts_bw_tp.view;
    auto block_offsets = block_offsets_tp.view;
    auto block_offsets_bw = block_offsets_bw_tp.view;

    DeviceDispatch<D>::template forall<launch_t>(
        mgr,
        n_poses * max_edges * max_generations,
        [=] TMOL_DEVICE_FUNC(int i) {
          int const pose = i / (max_generations * max_edges);
          int const rem = i - pose * (max_generations * max_edges);
          int const edge = rem / max_generations, gen = rem % max_generations;
          Int etype, start_raw, end_raw;
          if (!load_valid_ff_edge(
                  ff_edges[pose][edge],
                  max_n_blocks,
                  etype,
                  start_raw,
                  end_raw))
            return;
          int const erank = topo_sort_index_for_edge[pose * max_edges + edge];
          if (erank < 0) return;
          int const start = static_cast<int>(start_raw);
          int const end = static_cast<int>(end_raw);
          int const n_blocks =
              etype == static_cast<Int>(ff_polymer_edge)
                  ? (end > start ? end - start + 1 : start - end + 1)
                  : 2;
          int const ff_gen = gen + delay_for_edge[pose][edge];
          int const ff_gen_bw = (n_gens_total - 1) - ff_gen;
          int const erank_bw = n_poses * max_edges - 1 - erank;
          block_counts[ff_gen * n_poses * max_edges + erank] = n_blocks;
          block_counts_bw[ff_gen_bw * n_poses * max_edges + erank_bw] =
              n_blocks;
        });

    // Forward and backward counts have the same total. Only read it once.
    auto scan_pair = [&](auto counts,
                         auto reverse_counts,
                         auto offsets,
                         auto reverse_offsets,
                         int size) {
      using namespace tmol::portable;
      int total = DeviceDispatch<D>::template scan_and_return_total<
          scan_type::exclusive>(
          mgr, counts.data(), offsets.data(), size, plus_t<Int>());
      DeviceDispatch<D>::template scan<scan_type::exclusive>(
          mgr,
          reverse_counts.data(),
          reverse_offsets.data(),
          size,
          plus_t<Int>());
      return total;
    };
    int const total_blocks = scan_pair(
        block_counts,
        block_counts_bw,
        block_offsets,
        block_offsets_bw,
        n_gens_x_n_edges);
    if (total_blocks < 0) {
      throw std::overflow_error("get_scans2 total_blocks overflow");
    }
    int const n_segments =
        static_cast<int>(checked_int_product(total_blocks, max_segments));

    SegmentLocator const locate_segment{
        n_poses,          max_n_blocks,
        max_edges,        max_generations,
        n_gens_total,     max_segments,
        block_types,      ff_edges,
        delay_for_edge,   topo_sort_index_for_edge,
        first_edges,      block_connections,
        segment_counts,   segment_lengths,
        edge_starts_path, tree_root,
        nonjump_edges,    jump_edges,
        block_offsets,    block_offsets_bw};

    auto root_flags_t = Pack<Int, 1, D>::zeros({n_segments});
    auto root_flags_bw_t = Pack<Int, 1, D>::zeros({n_segments});
    auto node_counts_t = Pack<Int, 1, D>::zeros({n_segments});
    auto node_counts_bw_t = Pack<Int, 1, D>::zeros({n_segments});
    auto root_flags = root_flags_t.view;
    auto root_flags_bw = root_flags_bw_t.view;
    auto node_counts = node_counts_t.view;
    auto node_counts_bw = node_counts_bw_t.view;

    DeviceDispatch<D>::template forall<launch_t>(
        mgr,
        n_poses * max_n_blocks * max_generations * max_segments,
        [=] TMOL_DEVICE_FUNC(int ind) {
          SegmentLoc const s = locate_segment(ind);
          if (!s.valid) return;
          bool is_root_fw = (s.gen != 0 || s.segment != 0);
          bool is_root_bw = is_root_fw;
          if (s.nonjump_edge != -1) {
            if (edge_starts_path[s.pose][s.local_edge]) is_root_fw = true;
            if (!segment_ends_path[s.pose][s.block][s.gen][s.segment])
              is_root_bw = false;
          }
          int const nj_bw = nonjump_edges_bw[s.pose][s.block][s.gen][s.segment];
          if (nj_bw != -1) {
            assert(s.local_edge == nj_bw);
            if (edge_starts_path_bw[s.pose][s.local_edge]) is_root_bw = true;
          }
          if (s.jump_edge != -1) {
            if (edge_starts_path[s.pose][s.local_edge]) is_root_fw = true;
            if (edge_starts_path_bw[s.pose][s.local_edge]) is_root_bw = true;
          }
          int const count = s.segment_length + s.extra_atom_count;
          node_counts[s.segment_index] = count;
          node_counts_bw[s.segment_index_bw] = count;
          if (is_root_fw) root_flags[s.segment_index] = 1;
          if (is_root_bw) root_flags_bw[s.segment_index_bw] = 1;
        });

    auto node_offsets_tp = Pack<Int, 1, D>::zeros({n_segments});
    auto node_offsets_bw_tp = Pack<Int, 1, D>::zeros({n_segments});
    auto root_offsets_tp = Pack<Int, 1, D>::zeros({n_segments});
    auto root_offsets_bw_tp = Pack<Int, 1, D>::zeros({n_segments});
    auto node_offsets = node_offsets_tp.view;
    auto node_offsets_bw = node_offsets_bw_tp.view;
    auto root_offsets = root_offsets_tp.view;
    auto root_offsets_bw = root_offsets_bw_tp.view;

    int const n_nodes_total = scan_pair(
        node_counts, node_counts_bw, node_offsets, node_offsets_bw, n_segments);
    int const total_roots = scan_pair(
        root_flags, root_flags_bw, root_offsets, root_offsets_bw, n_segments);

    auto nodes_fw_t = Pack<Int, 1, D>::full(n_nodes_total, -1);
    auto scans_fw_t = Pack<Int, 1, D>::full({total_roots}, -1);
    auto gens_fw_t = Pack<Int, 2, D>::full({n_gens_total + 1, 2}, -1);
    auto nodes_bw_t = Pack<Int, 1, D>::full(n_nodes_total, -1);
    auto scans_bw_t = Pack<Int, 1, D>::full({total_roots}, -1);
    auto gens_bw_t = Pack<Int, 2, D>::full({n_gens_total + 1, 2}, -1);
    auto nodes_fw = nodes_fw_t.view, scans_fw = scans_fw_t.view;
    auto gens_fw = gens_fw_t.view;
    auto nodes_bw = nodes_bw_t.view, scans_bw = scans_bw_t.view;
    auto gens_bw = gens_bw_t.view;

    int const fill_count = std::max(
        n_poses * max_n_blocks * max_generations * max_segments,
        n_gens_total + 1);
    DeviceDispatch<D>::template forall<
        launch_t>(mgr, fill_count, [=] TMOL_DEVICE_FUNC(int ind) {
      // Generation entries are written concurrently, so derive offsets from
      // the completed prefix sums instead of reading gens_fw or gens_bw.
      auto gen_first_seg = [&](int g, auto const& blocks) {
        if (n_poses <= 0 || max_edges <= 0 || max_segments <= 0
            || total_blocks <= 0 || g >= n_gens_total)
          return -1;
        int const first = blocks[g * n_poses * max_edges];
        return first < total_blocks ? first * max_segments : -1;
      };
      if (ind <= n_gens_total) {
        auto write_gen = [&](int g,
                             auto const& blocks,
                             auto const& nodes,
                             auto const& roots,
                             auto& gens) {
          int const seg = gen_first_seg(g, blocks);
          gens[g][0] = seg >= 0 ? int(nodes[seg]) : n_nodes_total;
          gens[g][1] = seg >= 0 ? int(roots[seg]) : total_roots;
        };
        write_gen(ind, block_offsets, node_offsets, root_offsets, gens_fw);
        write_gen(
            n_gens_total - ind,
            block_offsets_bw,
            node_offsets_bw,
            root_offsets_bw,
            gens_bw);
      }

      SegmentLoc const s = locate_segment(ind);
      if (!s.valid) return;
      int const off_fw = node_offsets[s.segment_index];
      int const off_bw = node_offsets_bw[s.segment_index_bw];
      if (s.extra_atom_count == 1) {
        int parent_atom = 0;
        if (!s.is_edge_ft_root) {
          int const pblock = ff_edges[s.pose][s.local_edge][1];
          int const pbt = block_types[s.pose][pblock];
          parent_atom =
              atom_kfo_index[s.pose][pblock][block_type_jump_atom[pbt]];
        }
        nodes_fw[off_fw] = parent_atom;
        nodes_bw[off_bw + s.segment_length] = parent_atom;
      }
      int const sstart = segment_starts[s.block_type][s.input_conn]
                                       [s.first_out_conn][s.gen][s.segment];
      for (int j = 0; j < s.segment_length; ++j) {
        int const atom_ind =
            atom_kfo_index[s.pose][s.block]
                          [stencil_nodes[s.block_type][s.input_conn]
                                        [s.first_out_conn][s.gen][sstart + j]];
        nodes_fw[off_fw + j + s.extra_atom_count] = atom_ind;
        nodes_bw[off_bw + s.segment_length - 1 - j] = atom_ind;
      }
      if (root_flags[s.segment_index]) {
        int const seg0 = gen_first_seg(s.ff_edge_gen, block_offsets);
        scans_fw[root_offsets[s.segment_index]] =
            off_fw - (seg0 >= 0 ? int(node_offsets[seg0]) : n_nodes_total);
      }
      if (root_flags_bw[s.segment_index_bw]) {
        int const seg0 = gen_first_seg(s.ff_edge_gen_bw, block_offsets_bw);
        scans_bw[root_offsets_bw[s.segment_index_bw]] =
            off_bw - (seg0 >= 0 ? int(node_offsets_bw[seg0]) : n_nodes_total);
      }
    });

    return {
        nodes_fw_t, scans_fw_t, gens_fw_t, nodes_bw_t, scans_bw_t, gens_bw_t};
  }

  static auto create_minimizer_map(
      Context& mgr,
      TView<Int, 1, D> kinforest_id,       // K
      TView<Int, 1, D> kinforest_parent,   // K
      TView<Int, 1, D> kinforest_doftype,  // K
      int64_t max_n_atoms_per_pose_in,
      TView<Int, 2, D> pose_stack_block_coord_offset,
      TView<Int, 2, D> pose_stack_block_type,
      TView<Vec<Int, 2>, 3, D> pose_stack_inter_block_connections,
      TView<Int, 3, D> pose_stack_atom_for_jump,       // P x E x 2
      TView<Int, 2, D> pose_stack_atom_for_root_jump,  // P x L
      TView<bool, 2, D> keep_dof_fixed,                // K x 9
      TView<Int, 1, D> bt_n_atoms,
      TView<Int, 1, D> bt_n_named_torsions,
      TView<UnresolvedAtomID<Int>, 3, D> bt_torsion_uaids,
      TView<bool, 2, D> bt_named_torsion_is_mc,
      TView<Int, 2, D> bt_which_mcsc_torsion_for_named_torsion,
      TView<Int, 3, D> bt_atom_downstream_of_conn,
      bool move_all_jumps,
      bool move_all_root_jumps,
      bool move_all_mcs,
      bool move_all_scs,
      bool move_all_named_torsions,
      bool non_ideal,
      TView<bool, 2, D> move_jumps,
      TView<bool, 2, D> move_jumps_mask,
      TView<bool, 2, D> move_root_jumps,
      TView<bool, 2, D> move_root_jumps_mask,
      TView<bool, 2, D> move_mcs,
      TView<bool, 2, D> move_mcs_mask,
      TView<bool, 2, D> move_scs,
      TView<bool, 2, D> move_scs_mask,
      TView<bool, 2, D> move_named_torsions,
      TView<bool, 2, D> move_named_torsions_mask,
      TView<bool, 3, D> move_jump_dof,
      TView<bool, 3, D> move_jump_dof_mask,
      TView<bool, 3, D> move_root_jump_dof,
      TView<bool, 3, D> move_root_jump_dof_mask,
      TView<bool, 3, D> move_mc,
      TView<bool, 3, D> move_mc_mask,
      TView<bool, 3, D> move_sc,
      TView<bool, 3, D> move_sc_mask,
      TView<bool, 3, D> move_named_torsion,
      TView<bool, 3, D> move_named_torsion_mask,
      TView<bool, 4, D> move_atom_dof,
      TView<bool, 4, D> move_atom_dof_mask) -> Pack<bool, 2, D> {
    using namespace score::common;
    LAUNCH_BOX_32;

    int const n_poses = pose_stack_block_type.size(0);
    int const n_blocks = pose_stack_block_type.size(1);
    int const n_kinforest_atoms = kinforest_id.size(0);
    int const max_n_jumps_per_pose = pose_stack_atom_for_jump.size(1);
    int const max_n_torsions = bt_torsion_uaids.size(1);
    int const max_n_atoms_per_block = move_atom_dof.size(2);
    using score::common::checked_dispatch_product;
    int const max_n_atoms_per_pose = score::common::checked_dispatch_size(
        max_n_atoms_per_pose_in, "minimizer map pose width");
    int const n_pose_atoms = checked_dispatch_product(
        n_poses, max_n_atoms_per_pose, "minimizer map atoms");
    int const n_pose_blocks =
        checked_dispatch_product(n_poses, n_blocks, "minimizer map blocks");
    int const n_torsions_total = checked_dispatch_product(
        n_pose_blocks, max_n_torsions, "minimizer map torsions");
    int const n_jumps = checked_dispatch_product(
        n_poses, max_n_jumps_per_pose, "minimizer map jumps");
    int const n_block_atoms = checked_dispatch_product(
        n_pose_blocks, max_n_atoms_per_block, "minimizer map block atoms");

    auto pose_atom_ordered_minimizer_map_t =
        Pack<bool, 2, D>::zeros({n_pose_atoms, 9});
    auto pose_atom_ordered_minimizer_map =
        pose_atom_ordered_minimizer_map_t.view;
    auto minimizer_map_t = Pack<bool, 2, D>::zeros({n_kinforest_atoms, 9});
    auto minimizer_map = minimizer_map_t.view;

    // Map pose atoms to their KinForest node so each named torsion can check
    // whether its central bond (uaids 1 and 2) is an actual BOND edge.
    auto kfo_for_atom_t = Pack<Int, 1, D>::full({n_pose_atoms}, -1);
    auto kfo_for_atom = kfo_for_atom_t.view;
    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_kinforest_atoms, [=] TMOL_DEVICE_FUNC(int i) {
          if (i > 0) {
            int const pose_atom = kinforest_id[i];
            if (pose_atom >= 0 && pose_atom < n_pose_atoms)
              kfo_for_atom[pose_atom] = i;
          }
        });

    // Resolve each named torsion's central bond directly against the KinForest
    // topology and merge aliased torsions deterministically by MoveMap rule
    // specificity: (level << 1) | value, where higher level wins and ties
    // resolve to True. Explicit atom choices override torsions and jumps.
    // Fixed DOFs win during reindexing.
    auto torsion_freedom_t = Pack<Int, 1, D>::zeros({n_pose_atoms});
    auto torsion_freedom = torsion_freedom_t.view;

    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_torsions_total, [=] TMOL_DEVICE_FUNC(int i) {
          int const pose = i / (n_blocks * max_n_torsions);
          int const rem = i - pose * n_blocks * max_n_torsions;
          int const block = rem / max_n_torsions;
          int const torsion = rem % max_n_torsions;
          int const block_type = pose_stack_block_type[pose][block];
          if (block_type < 0 || torsion >= bt_n_named_torsions[block_type])
            return;

          auto resolve_pose_atom = [&](int slot) -> int {
            auto const [res_block, res_atom] =
                score::common::resolve_local_atom_ind_from_uaid(
                    bt_torsion_uaids[block_type][torsion][slot],
                    block,
                    pose,
                    pose_stack_block_coord_offset,
                    pose_stack_block_type,
                    pose_stack_inter_block_connections,
                    bt_atom_downstream_of_conn);
            if (res_block < 0 || res_atom < 0) return -1;
            int const block_offset =
                pose_stack_block_coord_offset[pose][res_block];
            if (block_offset < 0
                || block_offset + res_atom >= max_n_atoms_per_pose)
              return -1;
            return pose * max_n_atoms_per_pose + block_offset + res_atom;
          };

          int const pose_atom_b = resolve_pose_atom(1);
          int const pose_atom_c = resolve_pose_atom(2);
          if (pose_atom_b < 0 || pose_atom_c < 0) return;
          int const node_b = kfo_for_atom[pose_atom_b];
          int const node_c = kfo_for_atom[pose_atom_c];
          if (node_b <= 0 || node_c <= 0) return;

          int tor_atom_global_index = -1;
          if (kinforest_parent[node_c] == node_b
              && kinforest_doftype[node_c] == BOND)
            tor_atom_global_index = pose_atom_c;
          else if (
              kinforest_parent[node_b] == node_c
              && kinforest_doftype[node_b] == BOND)
            tor_atom_global_index = pose_atom_b;
          else
            return;

          int const which_mcsc =
              bt_which_mcsc_torsion_for_named_torsion[block_type][torsion];
          auto apply_hierarchy = [&](auto const& mcsc_tor_mask,
                                     auto const& mcsc_tor,
                                     auto const& mcs_scs_mask,
                                     auto const& mcs_scs,
                                     bool all_mcs_scs) {
            int level = 1;
            bool setting = all_mcs_scs || move_all_named_torsions;
            if (move_named_torsion_mask[pose][block][torsion]) {
              level = 5;
              setting = move_named_torsion[pose][block][torsion];
            } else if (mcsc_tor_mask[pose][block][which_mcsc]) {
              level = 4;
              setting = mcsc_tor[pose][block][which_mcsc];
            } else if (mcs_scs_mask[pose][block]) {
              level = 3;
              setting = mcs_scs[pose][block];
            } else if (move_named_torsions_mask[pose][block]) {
              level = 2;
              setting = move_named_torsions[pose][block];
            }
            merge_freedom(
                torsion_freedom[tor_atom_global_index],
                Int((level << 1) | (setting ? 1 : 0)));
          };
          if (bt_named_torsion_is_mc[block_type][torsion])
            apply_hierarchy(
                move_mc_mask, move_mc, move_mcs_mask, move_mcs, move_all_mcs);
          else
            apply_hierarchy(
                move_sc_mask, move_sc, move_scs_mask, move_scs, move_all_scs);
        });

    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_pose_atoms, [=] TMOL_DEVICE_FUNC(int atom) {
          Int const best = torsion_freedom[atom];
          if (best <= 0) return;
          bool const setting = (best & 1) != 0;
          pose_atom_ordered_minimizer_map[atom][bond_dof_phi_c] = setting;
          if (non_ideal)
            for (int j = 0; j < 3; ++j)
              pose_atom_ordered_minimizer_map[atom][j] = setting;
        });

    // Individual DOFs override the jump setting, then the global default.
    auto apply_jump = [=] TMOL_DEVICE_FUNC(
                          int pose,
                          int block,
                          int atom,
                          int jump,
                          TView<bool, 3, D> const& dof_mask,
                          TView<bool, 3, D> const& dofs,
                          TView<bool, 2, D> const& mask,
                          TView<bool, 2, D> const& jumps,
                          bool all) {
      int const index = pose * max_n_atoms_per_pose
                        + pose_stack_block_coord_offset[pose][block] + atom;
      for (int j = 0; j < 6; ++j)
        pose_atom_ordered_minimizer_map[index][j] =
            dof_mask[pose][jump][j] ? dofs[pose][jump][j]
            : mask[pose][jump]      ? jumps[pose][jump]
                                    : all;
    };
    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_jumps, [=] TMOL_DEVICE_FUNC(int i) {
          int const pose = i / max_n_jumps_per_pose;
          int const jump = i % max_n_jumps_per_pose;
          int const block = pose_stack_atom_for_jump[pose][jump][0];
          if (block != -1)
            apply_jump(
                pose,
                block,
                pose_stack_atom_for_jump[pose][jump][1],
                jump,
                move_jump_dof_mask,
                move_jump_dof,
                move_jumps_mask,
                move_jumps,
                move_all_jumps);
        });

    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_pose_blocks, [=] TMOL_DEVICE_FUNC(int i) {
          int const pose = i / n_blocks, block = i % n_blocks;
          int const atom = pose_stack_atom_for_root_jump[pose][block];
          if (atom != -1)
            apply_jump(
                pose,
                block,
                atom,
                block,
                move_root_jump_dof_mask,
                move_root_jump_dof,
                move_root_jumps_mask,
                move_root_jumps,
                move_all_root_jumps);
        });

    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_block_atoms, [=] TMOL_DEVICE_FUNC(int i) {
          int const pose = i / (n_blocks * max_n_atoms_per_block);
          int const rem = i - pose * n_blocks * max_n_atoms_per_block;
          int const block = rem / max_n_atoms_per_block;
          int const atom = rem % max_n_atoms_per_block;
          int const block_type = pose_stack_block_type[pose][block];
          if (block_type < 0 || atom >= bt_n_atoms[block_type]) return;
          int const block_offset = pose_stack_block_coord_offset[pose][block];
          if (block_offset < 0 || block_offset + atom >= max_n_atoms_per_pose)
            return;
          int const pose_atom =
              pose * max_n_atoms_per_pose + block_offset + atom;
          for (int dof = 0; dof < bond_dof_n_movable_dofs; ++dof)
            if (move_atom_dof_mask[pose][block][atom][dof])
              pose_atom_ordered_minimizer_map[pose_atom][dof] =
                  move_atom_dof[pose][block][atom][dof];
        });

    DeviceDispatch<D>::template forall<launch_t>(
        mgr, n_kinforest_atoms, [=] TMOL_DEVICE_FUNC(int i) {
          if (i == 0) return;
          int const pose_atom = kinforest_id[i];
          for (int dof = 0; dof < 9; ++dof)
            minimizer_map[i][dof] =
                keep_dof_fixed[i][dof]
                    ? false
                    : pose_atom_ordered_minimizer_map[pose_atom][dof];
        });

    return minimizer_map_t;
  }
};
}  // namespace kinematics
}  // namespace tmol
