#include <tmol/score/common/block_pair.hh>
#include <cassert>

using tmol::score::common::BlockPair;
using Mode = tmol::score::common::PairEvaluationMode;

// Make an accidental read through a padding index fail deterministically.
struct CheckedIndex {
  int operator[](int i) const {
    assert(i == 0);
    return i;
  }
};

struct Sparse {
  static constexpr bool is_rotamer = true;
  int dispatch_indices[3][1] = {{0}, {0}, {-1}};
  CheckedIndex block_ind_for_rot, block_type_ind_for_rot;
  float dTdV[1][1] = {{2}};
};

struct Pose {
  static constexpr bool is_rotamer = false;
  int max_n_blocks = 2, max_n_upper_triangle_inds = 3;
  int rot_offset_for_block[1][2] = {{0, -1}};
  CheckedIndex block_type_ind_for_rot;
  float dTdV[1][1][2][2] = {};
};

int main() {
  BlockPair pair;
  tmol::portable::array<float, 1> weights{};
  Sparse sparse;
  assert(!pair.load<Mode::Energy>(sparse, 0, weights));
  assert(!pair.load<Mode::Backward>(sparse, 0, weights));
  sparse.dispatch_indices[2][0] = 0;
  assert(pair.load<Mode::Backward>(sparse, 0, weights));
  assert(weights[0] == 2);

  Pose pose;
  assert(!pair.load<Mode::Backward>(pose, 0, weights));
  pose.dTdV[0][0][0][1] = 3;
  assert(!pair.load<Mode::Backward>(pose, 1, weights));
  assert(!pair.load<Mode::EnergyAndDerivatives>(pose, 1, weights));
  pose.rot_offset_for_block[0][1] = 0;
  assert(pair.load<Mode::Backward>(pose, 1, weights));
  assert(pair.block1 == 0 && pair.block2 == 1 && weights[0] == 3);
}
