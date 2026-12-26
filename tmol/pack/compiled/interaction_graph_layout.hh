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
  if constexpr (ChunkSize == 16) {
    int const index = static_cast<int>(static_cast<unsigned int>(local) >> 4);
    int const start = index << 4;
    int const remaining = count - start;
    return {
        index,
        static_cast<int>(static_cast<unsigned int>(count - 1) >> 4) + 1,
        local & 15,
        remaining < 16 ? remaining : 16};
  } else if constexpr (ChunkSize == 32) {
    int const index = static_cast<int>(static_cast<unsigned int>(local) >> 5);
    int const start = index << 5;
    int const remaining = count - start;
    return {
        index,
        static_cast<int>(static_cast<unsigned int>(count - 1) >> 5) + 1,
        local & 31,
        remaining < 32 ? remaining : 32};
  } else {
    return ig_chunk(local, count, width);
  }
}

struct IgChunkPos {
  int index, offset;
};

template <int ChunkSize>
TMOL_HOST_DEVICE_FUNC IgChunkPos ig_chunk_pos(int local, int width) {
  if constexpr (ChunkSize == 16) {
    return {
        static_cast<int>(static_cast<unsigned int>(local) >> 4), local & 15};
  } else if constexpr (ChunkSize == 32) {
    return {
        static_cast<int>(static_cast<unsigned int>(local) >> 5), local & 31};
  } else {
    int const index = local / width;
    return {index, local - index * width};
  }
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
