// The pair energy changes the minimum from (0, 0) to (1, 0), with score 3.
#include <tmol/kernels/anneal.hh>
#include <tmol/kernels/dlpack.hh>

#include <cstdint>
#include <vector>

namespace {
using namespace tmol::kernels;

#ifdef __CUDACC__
constexpr Device target = Device::CUDA;
#else
constexpr Device target = Device::CPU;
#endif

void exercise(int threads, int chunk_size) {
  int32_t pn[]{2}, np[]{4}, op[]{0}, nr[]{2, 2}, ob[]{0, 2}, rr[]{0, 0, 1, 1};
  int32_t neighbors[]{1, 0};
  int64_t rows[]{0, 1, 2}, offsets[]{0, 1}, chunks[]{0, 4};
  float energies[]{1, 3, 2, 7};
  float pairs[]{3, 3, -2, -2, 3, -2, 3, -2};
  int64_t seeds[]{42, 43, 44};
  TensorRef refs[]{
      {pn, {1}, 1, DType::I32},
      {np, {1}, 1, DType::I32},
      {op, {1}, 1, DType::I32},
      {nr, {1, 2}, 2, DType::I32},
      {ob, {1, 2}, 2, DType::I32},
      {rr, {4}, 1, DType::I32},
      {rows, {3}, 1, DType::I64},
      {neighbors, {2}, 1, DType::I32},
      {offsets, {2}, 1, DType::I64},
      {chunks, {2}, 1, DType::I64},
      {energies, {4}, 1, DType::F32},
      {pairs, {8}, 1, DType::F32},
      {seeds, {target == Device::CUDA ? 3 : 1}, 1, DType::I64}};
#ifdef __CUDACC__
  auto stream = detail::tu_cuda_stream();
  std::vector<OwnedBytes<target>> inputs;
  for (auto& ref : refs) {
    auto& storage =
        inputs.emplace_back(alloc_owned_bytes<target>(ref.size_bytes()));
    detail::check_cuda(cudaMemcpyAsync(
        storage.get(),
        ref.data,
        ref.size_bytes(),
        cudaMemcpyHostToDevice,
        stream));
    ref.data = storage.get();
  }
#else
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
  auto [scores, best] = run_anneal_core<target, OwnedPack>(
      4, chunk_size, 16, Views<target>{{refs, 12}}, refs[12]);
  size_t winners = target == Device::CPU && threads == 1 ? 1 : 10;
  check(
      scores.count == winners && best.count == winners * 2,
      "wrong trajectory count");
  auto* score = scores.view.data();
  auto* assignment = best.view.data();
#ifdef __CUDACC__
  float host_score;
  int32_t host_assignment[2];
  detail::check_cuda(cudaMemcpyAsync(
      &host_score, score, sizeof(host_score), cudaMemcpyDeviceToHost, stream));
  detail::check_cuda(cudaMemcpyAsync(
      host_assignment,
      assignment,
      sizeof(host_assignment),
      cudaMemcpyDeviceToHost,
      stream));
  detail::check_cuda(cudaStreamSynchronize(stream));
  score = &host_score;
  assignment = host_assignment;
#else
  check(phases == (threads == 1 ? 0 : 3), "host executor was not forwarded");
#endif
  check(
      score[0] == 3 && assignment[0] == 1 && assignment[1] == 0,
      "incorrect minimum or assignment");
}
}  // namespace

int main() {
#ifdef __CUDACC__
  cudaStream_t stream;
  detail::check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  {
    detail::StreamScope scope(stream);
    for (int chunk : {7, 16, 32}) exercise(1, chunk);
  }
  detail::check_cuda(cudaStreamDestroy(stream));
#else
  exercise(1, 16);
  exercise(8, 16);
#endif
}
