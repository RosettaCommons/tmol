// Standalone sparse graph preparation and annealing. No Python or framework.
#include "packing.hh"
#include "plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

namespace {
using namespace tmol::kernels;
bool metal = false;

#ifdef __CUDACC__
constexpr Device target = Device::CUDA;
#else
constexpr Device target = Device::CPU;
#endif

struct Problem {
  std::vector<int32_t> counts;
  std::vector<int32_t> indices;  // [pose, left rotamer, right rotamer]
  std::vector<float> energies;
};

Problem ubiquitin(const char* path) {
  std::ifstream in(path, std::ios::binary);
  in.exceptions(std::ios::failbit | std::ios::badbit);
  char magic[8];
  int32_t blocks, entries;
  in.read(magic, 8);
  in.read(reinterpret_cast<char*>(&blocks), sizeof(blocks));
  in.read(reinterpret_cast<char*>(&entries), sizeof(entries));
  check(
      !std::memcmp(magic, "TMOLIG01", 8) && blocks == 76 && entries > blocks
          && entries <= INT32_MAX / 3,
      "invalid 1UBQ energy fixture");
  auto start = in.tellg();
  in.seekg(0, std::ios::end);
  check(
      in.tellg() - start == 4LL * (blocks + 3LL * entries),
      "invalid 1UBQ fixture length");
  in.seekg(start);
  Problem p;
  p.counts.resize(blocks);
  p.indices.resize(3 * entries);
  p.energies.resize(entries);
  in.read(reinterpret_cast<char*>(p.counts.data()), blocks * sizeof(int32_t));
  in.read(
      reinterpret_cast<char*>(p.indices.data() + entries),
      2 * entries * sizeof(int32_t));
  in.read(reinterpret_cast<char*>(p.energies.data()), entries * sizeof(float));
  int64_t total = 0;
  for (auto n : p.counts) {
    check(n > 0, "missing 1UBQ rotamers");
    total += n;
  }
  check(total > blocks && total <= entries, "wrong 1UBQ rotamer count");
  return p;
}

template <typename T, size_t N>
auto host(const OwnedPack<T, N, target>& source) {
  std::vector<T> values(source.count);
#ifdef __CUDACC__
  auto stream = detail::tu_cuda_stream();
  detail::check_cuda(cudaMemcpyAsync(
      values.data(),
      source.storage.get(),
      values.size() * sizeof(T),
      cudaMemcpyDeviceToHost,
      stream));
  detail::check_cuda(cudaStreamSynchronize(stream));
#else
  std::copy_n(source.view.data(), source.count, values.data());
#endif
  return values;
}

void exercise(Problem& problem, int threads, int width, bool prune) {
  PackingLayout layout(1, problem.counts);
  int64_t n = problem.energies.size();
  auto inputs = layout.inputs(
      {problem.indices.data(), {3, n}, 2, DType::I32},
      {problem.energies.data(), {n}, 1, DType::F32});
  int64_t seeds[]{42, 43, 44};
  TensorRef seed{seeds, {target == Device::CUDA ? 3 : 1}, 1, DType::I64};
#ifdef __CUDACC__
  std::vector<OwnedBytes<target>> buffers;
  auto upload = [&](TensorRef& ref) {
    auto& storage =
        buffers.emplace_back(alloc_owned_bytes<target>(ref.size_bytes()));
    detail::check_cuda(cudaMemcpyAsync(
        storage.get(),
        ref.data,
        ref.size_bytes(),
        cudaMemcpyHostToDevice,
        detail::tu_cuda_stream()));
    ref.data = storage.get();
  };
  for (auto& ref : inputs) upload(ref);
  upload(seed);
#endif
  PreparedPacking<target> graph({inputs.data(), inputs.size()}, width, prune);
#ifndef __CUDACC__
  int phases = 0;
  auto dispatch = [](void* state,
                     int count,
                     int workers,
                     detail::ParallelRangeBody body,
                     void* ctx) {
    ++*static_cast<int*>(state);
    detail::eager_host_parallel().fn(nullptr, count, workers, body, ctx);
  };
  detail::HostParallelScope scope({dispatch, &phases, threads});
#endif
  auto [scores, best] = graph.anneal(seed, 16, metal);
  auto [again, repeated] = graph.anneal(seed, 16, metal);
  size_t winners = target == Device::CPU && threads == 1 ? 1 : 10;
  auto const& table = graph.table;
  auto const& retained = table.retained;
  check(
      scores.count == winners
          && best.count == winners * retained.max_molten_blocks,
      "wrong trajectory count");
#ifndef __CUDACC__
  check(
      phases == (metal || threads == 1 ? 0 : 6),
      "host executor was not forwarded");
  check(bool(tmol_plan_metal_submissions()) == metal, "wrong annealing device");
#endif
  auto score = host(scores);
  auto choices = host(best);
  check(
      score == host(again) && choices == host(repeated),
      "seeded replay changed");

  // Map fixed and molten assignments back to the original rotamer order.
  auto fixed = host(retained.fixed);
  auto starts = host(retained.block_rotamer_offsets);
  auto original = host(retained.inverse_rotamers);
  std::vector<bool> selected(layout.pose.size());
  size_t m = 0;
  for (size_t i = 0; i < fixed.size(); ++i) {
    int64_t rot = fixed[i];
    if (rot < 0) {
      rot = original.at(starts.at(m) + choices.at(m));
      ++m;
    }
    check(layout.block.at(rot) == int(i), "assignment outside residue");
    selected[rot] = true;
  }
  // Independent reference from sparse inputs, including fixed-fixed terms.
  double expected = 0;
  for (int64_t i = 0; i < n; ++i) {
    if (selected.at(problem.indices[n + i])
        && selected.at(problem.indices[2 * n + i]))
      expected += problem.energies[i];
  }
  double energy = score[0] + host(table.background)[0];
  check(std::abs(energy - expected) < 1e-3, "packing energy mismatch");
  if (problem.counts.size() == 2)
    check(energy == 3 && selected[1] && selected[2], "incorrect minimum");
  std::cout << fixed.size() << " residues, " << m << " molten, "
            << original.size() << " retained rotamers, energy " << energy
            << ", sparse reference " << expected << '\n';
}

void run(const char* path) {
  if (path) {
    auto p = ubiquitin(path);
    exercise(p, 1, 16, false);
    exercise(p, 8, 16, true);
    return;
  }
  // The second pose's start is global, its block numbers are pose-local.
  PackingLayout batch(2, {2, 0, 1, 3});
  check(
      batch.n_pose == std::vector<int32_t>{2, 4}
          && batch.start_pose == std::vector<int32_t>{0, 2}
          && batch.start_block == std::vector<int32_t>{0, 2, 2, 3}
          && batch.pose == std::vector<int32_t>{0, 0, 1, 1, 1, 1}
          && batch.block == std::vector<int32_t>{0, 0, 0, 1, 1, 1},
      "incorrect packed rotamer layout");
  // The pair contribution changes the minimum from (0, 0) to (1, 0).
  Problem small{
      {2, 2},
      {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 0, 0, 1, 1, 0, 1, 2, 3, 2, 3, 2, 3},
      {1, 3, 2, 7, 3, 3, -2, -2}};
  if constexpr (target == Device::CUDA) {
    for (int chunk : {7, 16, 32}) exercise(small, 1, chunk, false);
  } else {
    exercise(small, 1, 16, false);
    exercise(small, 8, 16, false);
  }
}
}  // namespace

int main(int argc, char** argv) {
#ifndef __CUDACC__
  if (argc > 1 && !std::strcmp(argv[1], "--metal")) {
    if (!tmol_plan_metal_available()) return 77;
    metal = true;
    ++argv;
    --argc;
  }
#endif
  check(argc >= 1 && argc <= 2, "usage: anneal_consumer [--metal] [1ubq.bin]");
#ifdef __CUDACC__
  cudaStream_t stream;
  detail::check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  {
    detail::StreamScope scope(stream);
    run(argv[1]);
  }
  detail::check_cuda(cudaStreamDestroy(stream));
#else
  run(argv[1]);
#endif
}
