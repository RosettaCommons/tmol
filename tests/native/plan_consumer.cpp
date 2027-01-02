// Standalone client for prepare_fixture.py. No TMol internals or frameworks.
#include "plan.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#ifdef TMOL_PLAN_CUDA
#include <cuda_runtime_api.h>
void cuda_check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}
#endif

namespace {
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template <class T>
T read(std::istream& in) {
  T value;
  in.read(reinterpret_cast<char*>(&value), sizeof(T));
  return value;
}

struct Fixture {
  uint64_t terms, flags;
  double reach;
  bool precise;
  std::vector<std::vector<char>> storage;
  std::vector<TmolBuffer> inputs;
  TmolBuffer initial, initial_grad, moved, changed, changed_grad;

  TmolBuffer tensor(std::istream& in) {
    TmolBuffer t{};
    t.dtype = read<uint8_t>(in);
    t.rank = read<uint8_t>(in);
    t.bytes = read<uint64_t>(in);
    require(t.rank <= 6 && t.bytes <= (1u << 28), "invalid fixture tensor");
    for (int i = 0; i < t.rank; ++i) t.shape[i] = read<int64_t>(in);
    auto& buffer = storage.emplace_back(t.bytes);
    t.data = buffer.data();
    if (t.bytes) in.read(buffer.data(), t.bytes);
    return t;
  }

  explicit Fixture(const char* path) {
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    char magic[8];
    in.read(magic, 8);
    require(
        !std::memcmp(magic, "TMOLUBQ1", 8)
            && read<uint32_t>(in) == TMOL_PLAN_ABI,
        "incompatible fixture");
    auto n = read<uint32_t>(in);
    require(n >= 11 && n <= 224, "invalid operand count");
    terms = read<uint64_t>(in);
    flags = read<uint64_t>(in);
    reach = read<double>(in);
    precise = read<uint8_t>(in);
    for (unsigned i = 0; i < n; ++i) inputs.push_back(tensor(in));
    initial = tensor(in);
    initial_grad = tensor(in);
    moved = tensor(in);
    changed = tensor(in);
    changed_grad = tensor(in);
    require(
        initial.bytes == sizeof(float) && initial_grad.bytes == inputs[0].bytes
            && changed.bytes == initial.bytes
            && changed_grad.bytes == initial_grad.bytes,
        "invalid fixture references");
  }
};

struct Context {
  TmolExecutor exec{};
#ifdef TMOL_PLAN_CUDA
  cudaStream_t stream{};
  std::vector<void*> allocations;
  Context() {
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    exec.stream = stream;
  }
  ~Context() {
    cudaStreamSynchronize(stream);
    for (auto ptr : allocations) cudaFree(ptr);
    cudaStreamDestroy(stream);
  }
  void wait() { cuda_check(cudaStreamSynchronize(stream)); }
  void* allocate(size_t size) {
    void* ptr;
    cuda_check(cudaMalloc(&ptr, size));
    allocations.push_back(ptr);
    return ptr;
  }
  void upload(TmolBuffer& t) {
    if (!t.bytes) return;
    void* device = allocate(t.bytes);
    cuda_check(cudaMemcpyAsync(
        device, t.data, t.bytes, cudaMemcpyHostToDevice, stream));
    t.data = device;
  }
  void copy(void* out, const void* src, size_t size) {
    cuda_check(cudaMemcpyAsync(out, src, size, cudaMemcpyDefault, stream));
  }
#else
  std::vector<std::unique_ptr<char[]>> allocations;
  void wait() {}
  void* allocate(size_t size) {
    return allocations.emplace_back(std::make_unique<char[]>(size)).get();
  }
  void upload(TmolBuffer&) {}
  void copy(void* out, const void* src, size_t size) {
    std::memcpy(out, src, size);
  }
#endif

  void compare(TmolBuffer actual, TmolBuffer expected, float atol) {
    require(
        !actual.dtype && !expected.dtype && actual.bytes == expected.bytes
            && actual.bytes % sizeof(float) == 0,
        "unexpected output layout");
    std::vector<float> result(actual.bytes / sizeof(float));
    copy(result.data(), actual.data, actual.bytes);
    wait();
    auto ref = static_cast<const float*>(expected.data);
    float max_error = 0;
    for (size_t i = 0; i < result.size(); ++i) {
      auto delta = std::abs(result[i] - ref[i]);
      require(
          std::isfinite(delta) && delta <= atol + 1e-7f * std::abs(ref[i]),
          "numerical mismatch");
      max_error = std::max(max_error, delta);
    }
    std::cout << " max_abs_error=" << max_error;
  }
};

void test(const Fixture& f, bool concurrent) {
  Context ctx;
  auto inputs = f.inputs;
  for (auto& t : inputs) ctx.upload(t);
  auto x = inputs.front(), moved = f.moved;
  ctx.upload(moved);
  auto energy = f.initial, grad = f.initial_grad;
  energy.data = ctx.allocate(energy.bytes);
  grad.data = ctx.allocate(grad.bytes);
  ctx.wait();

  char error[256]{};
  size_t bytes = 0;
  TmolPlan* plan = nullptr;
  auto prepare = [&](int abi) {
    return tmol_plan_prepare(
        abi,
        inputs.data(),
        inputs.size(),
        f.terms,
        f.flags,
        f.reach,
        f.precise,
        &plan,
        &bytes,
        error,
        sizeof(error));
  };
  require(prepare(0) && !plan, "accepted wrong ABI");
#ifdef TMOL_PLAN_CUDA
  inputs.front() = f.inputs.front();
  require(prepare(TMOL_PLAN_ABI) && !plan, "accepted host memory for CUDA");
  inputs.front() = x;
#endif
  require(!prepare(TMOL_PLAN_ABI), error);
  std::unique_ptr<TmolPlan, decltype(&tmol_plan_destroy)> owner(
      plan, tmol_plan_destroy);
  void* scratch = ctx.allocate(bytes);
  std::cout << "scratch_bytes=" << bytes;
  auto run = [&](TmolBuffer coords, bool derivative, size_t capacity) {
    return tmol_plan_run(
        plan,
        ctx.exec,
        coords,
        energy,
        derivative ? &grad : nullptr,
        scratch,
        capacity,
        error,
        sizeof(error));
  };
  auto bad = x;
  --bad.shape[1];
  require(run(bad, true, bytes), "accepted wrong shape");
  require(run(x, true, bytes - 1), "accepted short workspace");
  bad = x;
  --bad.bytes;
  require(run(bad, true, bytes), "accepted short input");
  for (bool derivative : {false, true}) {
    for (bool change : {false, true}) {
      require(!run(change ? moved : x, derivative, bytes), error);
      ctx.compare(energy, change ? f.changed : f.initial, 0.005f);
      if (derivative)
        ctx.compare(grad, change ? f.changed_grad : f.initial_grad, 0.05f);
    }
    if (concurrent) continue;
    std::vector<double> times;
    for (int i = -10; i < 50; ++i) {
      auto start = std::chrono::steady_clock::now();
      require(!run(x, derivative, bytes), error);
      ctx.wait();
      auto elapsed = std::chrono::steady_clock::now() - start;
      if (i >= 0)
        times.push_back(
            std::chrono::duration<double, std::milli>(elapsed).count());
    }
    std::sort(times.begin(), times.end());
    std::cout << (derivative ? " value_and_grad" : " energy")
              << " median_ms=" << (times[24] + times[25]) / 2
              << " iqr_ms=" << times[37] - times[12] << std::endl;
  }
#ifdef TMOL_PLAN_CUDA
  cudaGraph_t graph;
  cudaGraphExec_t replay;
  cuda_check(
      cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal));
  require(!run(x, true, bytes), error);
  cuda_check(cudaStreamEndCapture(ctx.stream, &graph));
  cuda_check(cudaGraphInstantiate(&replay, graph, 0));
  ctx.copy(x.data, moved.data, moved.bytes);
  cuda_check(cudaGraphLaunch(replay, ctx.stream));
  ctx.compare(energy, f.changed, 0.005f);
  ctx.compare(grad, f.changed_grad, 0.05f);
  cuda_check(cudaGraphExecDestroy(replay));
  cuda_check(cudaGraphDestroy(graph));
  std::cout << " CUDA graph replay passed" << std::endl;
#endif
}
}  // namespace

int main(int argc, char** argv) {
  try {
    bool concurrent = argc >= 3 && !std::strcmp(argv[2], "--concurrent");
    bool metal = argc >= 3 && !std::strcmp(argv[argc - 1], "--metal");
    require(
        argc == 2 + int(concurrent) + int(metal),
        "usage: plan_consumer ubq.bin [--concurrent] [--metal]");
    Fixture fixture(argv[1]);
    if (metal && !tmol_plan_metal_available()) return 77;
    if (metal) fixture.flags |= TMOL_PLAN_ALLOW_METAL;
    if (concurrent) {
      auto other = std::async(std::launch::async, [&] { test(fixture, true); });
      test(fixture, true);
      other.get();
    } else {
      test(fixture, false);
    }
    require(
        (tmol_plan_metal_submissions() > 0) == metal,
        "unexpected Metal submission count");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
