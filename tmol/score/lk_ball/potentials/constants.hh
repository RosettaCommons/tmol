#pragma once

#include <tmol/score/common/block_pair.hh>

namespace tmol {
namespace score {
namespace lk_ball {
namespace potentials {
enum {
  lk_tile_size = common::atom_pair_tile_size,
  lk_max_n_water = 4,
  lk_max_n_conn = common::atom_pair_max_connections
};
}
}  // namespace lk_ball
}  // namespace score
}  // namespace tmol
