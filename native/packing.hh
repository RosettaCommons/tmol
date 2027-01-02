#pragma once
// Same-revision C++ entry points for packing from sparse rotamer energies.
#include <tmol/kernels/anneal.hh>
#include <tmol/kernels/dlpack.hh>
#include <tmol/kernels/pack_ig.hh>

#include <array>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

namespace tmol::kernels {

// Host prefixes for pose-major blocks with contiguous rotamer numbering.
// Callers already holding the six layout tensors can bypass this step.
struct PackingLayout {
  std::vector<int32_t> n_pose, start_pose, n_block, start_block, pose, block;

  PackingLayout(int poses, std::vector<int32_t> counts)
      : n_block(std::move(counts)) {
    check(poses > 0 && n_block.size() % poses == 0, "invalid packing layout");
    auto width = score::common::checked_dispatch_size(
                     n_block.size(), "packing block count")
                 / poses;
    n_pose.reserve(poses);
    start_pose.reserve(poses);
    start_block.reserve(n_block.size());
    int total = 0;
    for (int p = 0; p < poses; ++p) {
      start_pose.push_back(total);
      for (int b = 0; b < width; ++b) {
        int n = n_block[p * width + b];
        check(n >= 0 && n <= INT32_MAX - total, "invalid rotamer count");
        start_block.push_back(total);
        pose.insert(pose.end(), n, p);
        block.insert(block.end(), n, b);
        total += n;
      }
      n_pose.push_back(total - start_pose.back());
    }
  }

  std::array<TensorRef, 8> inputs(TensorRef indices, TensorRef energies) {
    int64_t p = n_pose.size(), b = n_block.size() / p, r = pose.size();
    return {
        {{n_pose.data(), {p}, 1, DType::I32},
         {start_pose.data(), {p}, 1, DType::I32},
         {n_block.data(), {p, b}, 2, DType::I32},
         {start_block.data(), {p, b}, 2, DType::I32},
         {pose.data(), {r}, 1, DType::I32},
         {block.data(), {r}, 1, DType::I32},
         indices,
         energies}};
  }
};

// Build once on the selected device. The result owns its storage and can be
// reused with different seeds. Use the same stream until the build completes.
template <Device D>
class PreparedPacking {
  int width;
  using Table = CompleteInteractionGraph<D, float, int32_t, OwnedPack>;

  template <typename T, size_t N>
  static TensorRef borrow(OwnedPack<T, N, D>& p) {
    static_assert(N <= 6);
    TensorRef ref{p.storage.get(), {}, N, ElemSpec<T>::dtype};
    for (size_t i = 0; i < N; ++i) ref.shape[i] = p.view.size(i);
    return ref;
  }

 public:
  Table table;
  PreparedPacking(TensorSpan inputs, int chunk_size, bool bump_check = false)
      : width(chunk_size) {
    check(
        inputs.size() == 8 && width > 0,
        "invalid packing inputs or chunk size");
    ContextManager mgr;
    table = build_complete_ig<D, float, int32_t, OwnedPack>(
        mgr, Views<D>{inputs}, width, bump_check, 0, true, true);
    table.retained.old_to_new_rot = {};
    table.retained.keep_block = {};
    table.graph.adjacency = {};
  }

  auto anneal(
      TensorRef seeds,
      int trajectories = pack::compiled::AnnealerTrajectoryCounts::default_high,
      bool allow_metal = false) {
    auto inputs = std::apply(
        [](auto&... p) { return std::array{borrow(p)...}; },
        table.annealing_inputs());
    return run_anneal_core<D, OwnedPack>(
        table.retained.n_kept_rotamers,
        width,
        trajectories,
        Views<D>{{inputs.data(), inputs.size()}},
        seeds,
        allow_metal);
  }
};
}  // namespace tmol::kernels
