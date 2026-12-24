#pragma once

#include <tmol/score/common/block_pair.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <cstdint>
#include <tmol/utility/tensor/context_manager.hh>

namespace tmol::score::common::detail {

TMOL_HOST_DEVICE_FUNC bool same_rotamer_row(BlockPair a, BlockPair b) {
  return a.pose == b.pose && a.rot1 == b.rot1 && a.block2 == b.block2
         && a.type2 == b.type2;
}

// Use the actual mean rotamer size. Padded atom tables also include
// unused block types and can be much wider than a typical input.
template <typename Ctx>
bool multi_tile_rotamers(Ctx const& c) {
  return c.rot_coords.size(0)
         > int64_t(atom_pair_tile_size) * c.rot_coord_offset.size(0);
}

template <typename Vec>
TMOL_HOST_DEVICE_FUNC bool same_xyz(Vec const& a, Vec const& b) {
  return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
}

// For multi-tile pairs, changes outside the cutoff leave every summand
// unchanged. Test both positions so moving out of range also invalidates the
// score. Each worker only reuses the preceding result in its own range.
template <typename Ctx, typename Real, typename Changed>
TMOL_DEVICE_FUNC bool unchanged_interactions(
    Ctx const& c, int candidate, Real reach, Changed changed_column) {
  BlockPair pair, prev;
  if (!pair.load_sparse(c, candidate) || pair.block1 == pair.block2
      || !prev.load_sparse(c, candidate - 1) || !same_rotamer_row(prev, pair))
    return false;
  Real const cutoff2 = reach * reach;
  int const left = c.rot_coord_offset[pair.rot1];
  int const old = c.rot_coord_offset[prev.rot2];
  int const now = c.rot_coord_offset[pair.rot2];
  int const n1 = c.block_type_n_atoms[pair.type1];
  int const n2 = c.block_type_n_atoms[pair.type2];
  if (n1 <= atom_pair_tile_size && n2 <= atom_pair_tile_size) return false;
#ifdef __CUDACC__
  // Each warp of a multi-warp CTA evaluates its own candidate.
  int const lane = threadIdx.x & 31u;
  constexpr int stride = atom_pair_tile_size;
#else
  constexpr int lane = 0, stride = 1;
#endif
  // CUDA ballots identify the changed columns. The whole warp then
  // checks each of those columns against the first rotamer.
  for (int start = 0; start < n2; start += stride) {
    int const j = start + lane < n2
                      ? changed_column(pair.type2, old, now, start + lane)
                      : -1;
#ifdef __CUDACC__
    unsigned mask = __ballot_sync(0xffffffff, j >= 0);
    while (mask) {
      int const col = __shfl_sync(0xffffffff, j, __ffs(mask) - 1);
      mask &= mask - 1;
#else
    if (j >= 0) {
      int const col = j;
#endif
      auto const a = c.rot_coords[old + col];
      auto const b = c.rot_coords[now + col];
      bool touches = false;
      for (int i = lane; i < n1; i += stride) {
        auto const x = c.rot_coords[left + i];
        if (!((x - a).squaredNorm() >= cutoff2
              && (x - b).squaredNorm() >= cutoff2)) {
          touches = true;
          break;
        }
      }
#ifdef __CUDACC__
      touches = __any_sync(0xffffffff, touches);
#endif
      if (touches) return false;
    }
  }
  return true;
}

#ifdef __NVCC__
template <
    template <Device> class Ops,
    Device D,
    class Launch,
    class Eval,
    class Reuse>
void launch_rotamer_pairs(
    ContextManager& mgr, int n, bool wide, Eval eval, Reuse reuse) {
  if (!wide || !n) {
    Ops<D>::template foreach_independent_warp_workgroup<Launch>(mgr, n, eval);
    return;
  }
  constexpr int batch = atom_pair_tile_size;
  auto eval_range = [=] TMOL_DEVICE_FUNC(int group) {
    int const begin = group * batch;
    int const end = begin + min(batch, n - begin);
    for (int i = begin; i < end; ++i)
      if (i == begin || !reuse(i)) eval(i);
  };
  Ops<D>::template foreach_independent_warp_workgroup<Launch>(
      mgr, (n - 1) / batch + 1, eval_range);
}
#endif

}  // namespace tmol::score::common::detail
