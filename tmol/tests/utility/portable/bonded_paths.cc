#include <tmol/score/common/connection.hh>
#include <cassert>

int main() {
  using namespace tmol::score::common;
  // Compare against every combination in the original enumeration order.
  // The connection atom has three possible neighbors, each with three
  // more neighbors. Only paths with four atoms form a torsion.
  auto length = [](int path) { return path == 0 ? 1 : path < 4 ? 2 : 3; };
  int index = FIRST_TORSION_PATH;
  for (int a = 0; a < MAX_PATHS_FROM_CONN; ++a) {
    for (int b = 0; b < MAX_PATHS_FROM_CONN; ++b) {
      if (length(a) + length(b) != 4) continue;
      assert(index < NUM_INTER_RES_PATHS);
      auto entry = get_connection_spanning_subgraph_indices(index++);
      assert(get<0>(entry) == subgraph_torsion);
      assert(get<1>(entry) == a && get<2>(entry) == b);
    }
  }
  assert(index == NUM_INTER_RES_PATHS);
}
