#pragma once

#include <tmol/utility/portable/qualifiers.hh>
#if !TMOL_PORTABLE_METAL
#include <cstdint>
#endif

namespace tmol::pack::compiled {

// Locate an existing directed edge in a sorted CSR row.
template <typename Rows, typename Blocks>
TMOL_HOST_DEVICE_FUNC int64_t ig_find_edge(
    TMOL_THREAD Rows const& rows,
    TMOL_THREAD Blocks const& blocks,
    int row,
    int neighbor) {
  int64_t lower = rows[row], upper = rows[row + 1];
  while (lower < upper) {
    int64_t const middle = lower + (upper - lower) / 2;
    if (blocks[middle] < neighbor)
      lower = middle + 1;
    else
      upper = middle;
  }
  return lower;
}

// A block's last chunk may be shorter. Edges and their transposes
// use the same chunk numbering and row-major cell layout.
struct IgChunk {
  int index, count, offset, size;

  TMOL_HOST_DEVICE_FUNC int64_t pair(IgChunk other) const {
    return int64_t(index) * other.count + other.index;
  }
  TMOL_HOST_DEVICE_FUNC int64_t entry(IgChunk other) const {
    return int64_t(offset) * other.size + other.offset;
  }
};

TMOL_HOST_DEVICE_FUNC IgChunk ig_chunk(int local, int count, int width) {
  int const index = local / width;
  int const start = index * width;
  int const remaining = count - start;
  return {
      index,
      (count - 1) / width + 1,
      local - start,
      remaining < width ? remaining : width};
}

template <int ChunkSize>
TMOL_HOST_DEVICE_FUNC IgChunk ig_chunk_fast(int local, int count, int width) {
  if constexpr (ChunkSize == 16 || ChunkSize == 32) {
    int const index = int(unsigned(local) / ChunkSize);
    int const start = index * ChunkSize;
    int const remaining = count - start;
    return {
        index,
        int(unsigned(count - 1) / ChunkSize) + 1,
        local & (ChunkSize - 1),
        remaining < ChunkSize ? remaining : ChunkSize};
  } else {
    return ig_chunk(local, count, width);
  }
}

struct IgChunkPos {
  int index, offset;
};

template <int ChunkSize>
TMOL_HOST_DEVICE_FUNC IgChunkPos ig_chunk_pos(int local, int width) {
  if constexpr (ChunkSize == 16 || ChunkSize == 32) {
    return {int(unsigned(local) / ChunkSize), local & (ChunkSize - 1)};
  } else {
    int const index = local / width;
    return {index, local - index * width};
  }
}

// Keep a single stateful visitor as it advances through host/Metal bindings.
template <class F, class First, class... Rest>
TMOL_HOST_DEVICE_FUNC void ig_visit_fields(
    TMOL_THREAD F& f, TMOL_THREAD First& first, TMOL_THREAD Rest&... rest) {
  f(first);
  if constexpr (sizeof...(Rest)) ig_visit_fields(f, rest...);
}

// Missing chunks carry offset -1 and contribute zero.
template <typename Energies>
TMOL_HOST_DEVICE_FUNC float ig_pair_energy(
    TMOL_THREAD Energies const& energies,
    int64_t offset,
    IgChunk row,
    IgChunk col) {
  return offset < 0 ? 0.f : energies[offset + row.entry(col)];
}

// Rank assignments in residue order, counting each directed pair only once.
// CPU uses one lane and also permits a placeholder rotamer on an empty row.
template <class Real, bool CheckEmpty, class Graph, class Assignment>
TMOL_HOST_DEVICE_FUNC Real ig_assignment_energy(
    TMOL_THREAD Graph const& g,
    TMOL_THREAD Assignment const& assignment,
    int pose,
    int n_res,
    int width,
    int lane,
    int stride) {
  auto counts = g.n_rotamers_for_res[pose];
  Real sum = 0;
  for (int i = lane; i < n_res; i += stride) {
    int const rot = assignment[i];
    if (rot < 0 || (CheckEmpty && counts[i] == 0)) continue;
    sum += g.energy1b[g.oneb_offsets[pose][i] + rot];
    auto const a = ig_chunk(rot, counts[i], g.chunk_size);
    int const row = pose * width + i;
    for (int64_t edge = g.neighbor_row_offsets[row];
         edge < g.neighbor_row_offsets[row + 1];
         ++edge) {
      int const j = g.neighbor_blocks[edge];
      if (j <= i || assignment[j] < 0) continue;
      auto const b = ig_chunk(assignment[j], counts[j], g.chunk_size);
      int64_t const offset =
          g.chunk_offsets[g.neighbor_chunk_offset_offsets[edge] + a.pair(b)];
      sum += ig_pair_energy(g.energy2b, offset, a, b);
    }
  }
  return sum;
}

struct IgMoveEnergies {
  float proposed, previous;
};

// Moves read the reverse edge [neighbor][moved residue]. Both rotamers
// often lie in the same chunk, so load that sparse offset only once.
template <typename Offsets, typename Energies>
TMOL_HOST_DEVICE_FUNC IgMoveEnergies ig_move_energies(
    TMOL_THREAD Offsets const& offsets,
    TMOL_THREAD Energies const& energies,
    int64_t edge_start,
    IgChunk neighbor,
    IgChunk proposed,
    IgChunk previous) {
  int64_t const next = offsets[edge_start + neighbor.pair(proposed)];
  int64_t const prev = proposed.index == previous.index
                           ? next
                           : offsets[edge_start + neighbor.pair(previous)];
  return {
      ig_pair_energy(energies, next, neighbor, proposed),
      ig_pair_energy(energies, prev, neighbor, previous)};
}

}  // namespace tmol::pack::compiled
