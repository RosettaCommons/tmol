#include <tmol/score/common/tile_atom_pair_evaluation.hh>
#include <tmol/score/common/count_pair.hh>
#include <tmol/score/elec/potentials/elec.hh>
#include <cassert>

namespace common = tmol::score::common;
using Scores = tmol::portable::array<int, 1>;

template <tmol::Device D>
struct Dispatch {
  template <int nt, typename Func>
  static void for_each_in_workgroup(Func f, common::WorkgroupLane<D>) {
    for (int i = 0; i < nt; ++i) f(i);
  }

  static void synchronize_workgroup(common::WorkgroupLane<D>) {}
};

struct Residue {
  int n_atoms;
  int* buffer;
  int count = 0;
};

struct Data {
  Residue r1, r2;
};

struct Shared {
  int conn_ats1[1], conn_ats2[1];
};

void check_pairs(bool intra, int n1, int n2, int lanes) {
  constexpr int tile_size = 2;
  int left[tile_size], right[tile_size];
  Data data{{n1, left}, {n2, right}};
  Shared shared{};
  common::BlockPair pair{};
  if (!intra) pair.block2 = pair.rot2 = 1;

  int visits[5][5] = {};
  int total = 0;
  auto load = [&](int tile,
                  int start,
                  int count,
                  Residue& res,
                  int const* connections) {
    assert(start == tile * tile_size);
    assert(res.buffer == (connections == shared.conn_ats1 ? left : right));
    res.count = count;
    for (int i = 0; i < count; ++i) res.buffer[i] = start + i;
  };
  auto score = [&](int start1, int start2, int i, int j, Data const& d) {
    assert(i < d.r1.count && j < d.r2.count);
    assert(d.r1.buffer[i] == start1 + i && d.r2.buffer[j] == start2 + j);
    ++visits[start1 + i][start2 + j];
    return Scores{1};
  };
  auto evaluate = [&](Data& d, int start1, int start2) {
    bool const diagonal = intra && start1 == start2;
    assert(d.r2.buffer == (diagonal ? left : right));
    for (int tid = 0; tid < lanes; ++tid) {
      total += common::evaluate_atom_pairs<tile_size, Scores>(
          tid, lanes, start1, start2, intra, d, score)[0];
    }
  };
  common::tile_evaluate_rot_pair<Dispatch, tmol::Device::CPU, tile_size>(
      pair, data, shared, load, evaluate, evaluate);
  assert(data.r2.buffer == right);
  assert(total == (intra ? n1 * (n1 - 1) / 2 : n1 * n2));
  for (int i = 0; i < n1; ++i) {
    for (int j = 0; j < n2; ++j) assert(visits[i][j] == (!intra || i < j));
  }
}

void check_paths() {
  namespace cp = common::count_pair;
  namespace elec = tmol::score::elec::potentials;
  constexpr auto cpu = tmol::Device::CPU;
  elec::ElecScoringData<float> data{};
  elec::ElecBlockPairSharedData<float, 2, 2> shared{};
  common::BlockPair pair{0, 0, 1, 0, 1, 0, 1};
  int neighbors[] = {1, 1, -1, 5};
  int64_t sizes[] = {1, 1, 2, 2}, strides[] = {4, 4, 2, 1};
  struct Inputs {
    tmol::portable::MetalView<int, 4> pose_stack_near_blocks;
    int rot_coord_offset[2] = {0, 257};
    int block_type_n_atoms[2] = {257, 2};
    int block_type_n_interblock_bonds[2] = {1, 2};
    int block_type_atoms_forming_chemical_bonds[2][2] = {{256}, {0, 1}};
    int pose_stack_inter_block_bondsep[1][1][2][2][2] = {};
  } ctx{{neighbors, sizes, strides}};
  ctx.pose_stack_inter_block_bondsep[0][0][0][0][0] = 4;
  ctx.pose_stack_inter_block_bondsep[0][0][0][0][1] = 1;
  cp::prepare<Dispatch, cpu, 3>(ctx, pair, data, shared, {});
  assert(shared.conn_ats1[0] == 256);
  unsigned char paths[2][257][2]{};
  paths[0][256][1] = 2;
  paths[1][1][0] = 1;
  data.r1.path_dist = shared.path_dist1;
  data.r2.path_dist = shared.path_dist2;
  cp::load_paths<Dispatch, cpu, 3, 2>(
      paths, data.r1, shared.conn_ats1, 0, 2, {});
  cp::load_paths<Dispatch, cpu, 3, 2>(
      paths, data.r2, shared.conn_ats2, 0, 2, {});
  // The shorter route uses the second connection on the right.
  assert(cp::interres_separation<2>(data, 1, 0) == 4);
  assert(cp::interres_separation<2>(data, 1, 0, true) == 5);

  pair.block2 = 2;
  cp::prepare<Dispatch, cpu, 3>(ctx, pair, data, shared, {});
  assert(data.r1.n_conn == 0 && data.r2.n_conn == 0);
  assert(cp::interres_separation<2>(data, 1, 0) == 5);
}

int main() {
  check_paths();
  for (int lanes : {1, 3}) {
    check_pairs(true, 5, 5, lanes);
    check_pairs(false, 5, 3, lanes);
    check_pairs(true, 0, 0, lanes);
  }
}
