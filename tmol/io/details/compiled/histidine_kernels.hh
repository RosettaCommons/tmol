#pragma once
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/io/details/compiled/params_types.hh>

namespace tmol::io::details::compiled {
using tmol::portable::Vec;
template <typename Real, typename Int, Device D>
struct HisTautContext {
  TView<Vec<Real, 3>, 3, D> coords;
  TView<Int, 2, D> res_types, res_type_variants;
  TView<int64_t, 1, D> his_pose_ind, his_res_ind;
  TView<bool, 3, D> atom_is_present;
  TView<HisAtomIndsInCanonicalOrdering<Int>, 1, D> his_atom_inds;
  TView<int64_t, 3, D> his_remapping_dst_index;
  TView<int64_t, 2, D> his_taut;
};
// Caller initializes the remapping to identity and state output to zero. Only
// selected histidines change variants/remapping; coordinates remain borrowed.
template <
    template <Device> class DeviceOps,
    Device Dev,
    typename Real,
    typename Int,
    class Context>
void launch_resolve_his_taut(Context& mgr, HisTautContext<Real, Int, Dev> c) {
  int const n_poses = c.coords.size(0);
  int const max_n_blocks = c.coords.size(1);
  int const max_n_block_atoms = c.coords.size(2);
  int const n_his = score::common::checked_dispatch_size(
      c.his_pose_ind.size(0), "histidine resolution");

  assert(c.res_types.size(0) == n_poses);
  assert(c.res_types.size(1) == max_n_blocks);
  assert(c.res_type_variants.size(0) == n_poses);
  assert(c.res_type_variants.size(1) == max_n_blocks);
  assert(c.his_res_ind.size(0) == n_his);
  assert(c.his_atom_inds.size(0) >= 1);
  assert(c.his_remapping_dst_index.size(0) == n_poses);
  assert(c.his_remapping_dst_index.size(1) == max_n_blocks);
  assert(c.his_remapping_dst_index.size(2) == max_n_block_atoms);

  for (int d = 0; d < 3; ++d)
    assert(c.atom_is_present.size(d) == c.coords.size(d));
  assert(c.his_taut.size(0) == n_poses && c.his_taut.size(1) == max_n_blocks);

  LAUNCH_BOX_32;

  auto f_his_resolver = ([=] TMOL_DEVICE_FUNC(int ind) {
    int const ip = c.his_pose_ind[ind];
    int const ir = c.his_res_ind[ind];
    if (ip < 0 || ip >= n_poses || ir < 0 || ir >= max_n_blocks) return;
    auto row = c.his_atom_inds.size(0) == 1 ? 0 : c.res_types[ip][ir];
    if (row < 0 || row >= c.his_atom_inds.size(0)) return;
    auto const [nd1, ne2, hd1, he2, hn, nh, nn, cg] = c.his_atom_inds[row];
    Int const slots[] = {nd1, ne2, hd1, he2, hn, nh, nn, cg};
    for (auto slot : slots)
      if (slot < 0 || slot >= max_n_block_atoms) return;
    auto const present = c.atom_is_present[ip][ir];
    bool const has_hd1 = present[hd1], has_he2 = present[he2],
               has_hn = present[hn];
    int state = his_taut_unresolved;
    int variant = his_taut_variant_unresolved;

    if (has_hd1 != has_he2) {
      state = has_hd1 ? his_taut_HD1 : his_taut_HE2;
      variant = has_hd1 ? his_taut_variant_ND1_protonated
                        : his_taut_variant_NE2_protonated;
    } else if (has_hn && !has_hd1 && !has_he2 && present[nd1] && present[ne2]) {
      auto xyz = c.coords[ip][ir];
      Real const d1 = (xyz[nd1] - xyz[hn]).squaredNorm();
      Real const d2 = (xyz[ne2] - xyz[hn]).squaredNorm();
      bool const delta = d1 < d2;
      state = delta ? his_taut_HD1 : his_taut_HE2;
      variant = delta ? his_taut_variant_ND1_protonated
                      : his_taut_variant_NE2_protonated;
      c.his_remapping_dst_index[ip][ir][delta ? hd1 : he2] = hn;
    } else if (present[nh] && present[nn] && has_hn && present[cg]) {
      auto xyz = c.coords[ip][ir];
      Real const d1 = (xyz[nh] - xyz[cg]).squaredNorm();
      Real const d2 = (xyz[nn] - xyz[cg]).squaredNorm();
      bool const delta = d1 < d2;
      state = delta ? his_taut_NH_is_ND1 : his_taut_NN_is_ND1;
      auto&& remap = c.his_remapping_dst_index[ip][ir];
      remap[nd1] = delta ? nh : nn;
      remap[delta ? hd1 : he2] = hn;
      remap[ne2] = delta ? nn : nh;
      variant = delta ? his_taut_variant_ND1_protonated
                      : his_taut_variant_NE2_protonated;
    } else if (!has_hd1 && !has_he2 && !has_hn) {
      // arbitrary choice: go with his_taut_HE2
      state = his_taut_HE2;
      variant = his_taut_variant_NE2_protonated;
    } else if (has_hd1 && has_he2) {
      state = his_taut_HD1_HE2;
      variant = his_taut_variant_both_ND1_and_NE2_protonated;
    }
    c.his_taut[ip][ir] = state;
    c.res_type_variants[ip][ir] = variant;
  });

  DeviceOps<Dev>::template forall<launch_t>(mgr, n_his, f_his_resolver);
}
}  // namespace tmol::io::details::compiled
