// Exercise the shared optimizer with a known inverse-Hessian update.
#include <tmol/kernels/optimization_adapter.hh>

namespace {
using namespace tmol::kernels;

struct Buffers {
  float grad[2] = {2, 3}, y[2] = {2, 0}, step[2] = {1, 0};
  float x[2] = {4, 5}, ref[2], dirs[2], steps[2], direction[2];
  double Y[2], S[2], SY, q[2], small[4];
  bool searching[2] = {true, false};
  float start[2] = {0.5f, 1}, trial[2];
};

template <Device D>
void execute(Buffers& b) {
  TensorRef update[] = {
      {b.dirs, {2}, 1},
      {b.steps, {2}, 1},
      {b.Y, {1, 1, 2}, 3, DType::F64},
      {b.S, {1, 1, 2}, 3, DType::F64},
      {&b.SY, {1, 1, 1}, 3, DType::F64},
      {b.ref, {2}, 1},
      {b.y, {2}, 1},
      {b.step, {2}, 1},
      {b.x, {2}, 1},
      {nullptr, {0}, 1, DType::Bool}};
  run_lbfgs<D>({{update, 10}, 1, 0, 1});
  TensorRef direction[] = {
      {b.grad, {1, 2}, 2},
      update[2],
      update[3],
      update[4],
      {b.q, {1, 2}, 2, DType::F64},
      {b.small, {4}, 1, DType::F64},
      {b.direction, {1, 2}, 2}};
  run_lbfgs<D>({{direction, 7}, 0, 1, 0});
  TensorRef inputs[] = {{b.searching, {2}, 1, DType::Bool}, {b.start, {2}, 1}};
  TensorRef result{b.trial, {2}, 1};
  run_armijo<D>({{inputs, 2}, {&result, 1}, 0}, 0, 0);
}
}  // namespace

int main() {
  Buffers b{};
#ifdef __CUDACC__
  cudaStream_t stream;
  detail::check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  {
    detail::StreamScope scope(stream);
    Buffers* device;
    detail::check_cuda(cudaMalloc(&device, sizeof(b)));
    detail::check_cuda(
        cudaMemcpyAsync(device, &b, sizeof(b), cudaMemcpyHostToDevice, stream));
    execute<Device::CUDA>(*device);
    detail::check_cuda(
        cudaMemcpyAsync(&b, device, sizeof(b), cudaMemcpyDeviceToHost, stream));
    detail::check_cuda(cudaStreamSynchronize(stream));
    detail::check_cuda(cudaFree(device));
  }
  detail::check_cuda(cudaStreamDestroy(stream));
#else
  execute<Device::CPU>(b);
#endif
  check(b.SY == 2 && b.ref[0] == 4 && b.ref[1] == 5, "invalid L-BFGS history");
  check(
      b.direction[0] == -1 && b.direction[1] == -3, "invalid L-BFGS direction");
  check(b.trial[0] == .5f && b.trial[1] == 0, "invalid Armijo start");
}
