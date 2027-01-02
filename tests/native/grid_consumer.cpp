// Standalone CPU consumer. Build with TMOL_SHARED_PLAN_CPU and link the
// runtime to exercise the exact same call out of line.
#include <tmol/kernels/grid_adapter.hh>
#include "plan.h"
#include <cmath>
#include <stdexcept>

using namespace tmol::kernels;

int main(int argc, char**) {
  bool const metal = argc > 1;
  if (metal && !tmol_plan_metal_available()) return 77;
  float xyz[2][3] = {{0, 0, 0}, {-1, 0, 0}};
  int32_t index[2] = {0, 0};
  float one = 1, values[2], gradients[2][3], penalties[2], slopes[2][3];
  TensorRef points[] = {
      {xyz, {2, 3}, 2}, {index, {2}, 1, DType::I32}, {&one, {1, 1, 1, 1}, 4}};
  TensorRef sample[] = {
      {values, {2}, 1},
      {gradients, {2, 3}, 2},
      {penalties, {2}, 1},
      {slopes, {2, 3}, 2}};
  auto run = [](StageCtx stage) {
    GridStage::run<KernelOps, Device::CPU>(stage, 0.5, 50.0);
  };
  run({{points, 3}, {sample, 4}, int64_t(GridOp::Interpolate)});
  if (std::abs(values[0] - 1) > 1e-6 || penalties[1] != 50
      || slopes[1][0] != -100)
    throw std::runtime_error("incorrect grid interpolation");

  // Both slots score atom zero. Contributions and gradients must add.
  float origin[3] = {}, weights[4] = {1, 0, 0, 0}, charges[2] = {};
  TensorRef atoms[] = {
      {xyz, {2, 1, 3}, 3},
      points[1],
      {index, {1, 2}, 2, DType::I32},
      {charges, {1, 2}, 2},
      points[2],
      points[2],
      points[2],
      points[2],
      {nullptr, {0, 1, 1, 1}, 4},
      {origin, {3}, 1},
      {weights, {4}, 1}};
  float scores[2][2];
  TensorRef scored[] = {{scores, {2, 2}, 2}, {gradients, {2, 1, 3}, 3}};
  auto const op = int64_t(metal ? GridOp::AcceleratedAtoms : GridOp::Atoms);
  run({{atoms, 11}, {scored, 2}, op});
  if (std::abs(scores[1][1] - 201) > 1e-5 || gradients[1][0] != -800)
    throw std::runtime_error("incorrect grid scoring");
  int64_t slots[2] = {};
  atoms[1] = {slots, {2}, 1, DType::I64};
  atoms[2] = {slots, {1, 2}, 2, DType::I64};
  scores[1][1] = 0;
  run({{atoms, 11}, {scored, 1}, op});
  if (std::abs(scores[1][1] - 201) > 1e-5
      || tmol_plan_metal_submissions() != (metal ? 2 : 0))
    throw std::runtime_error("incorrect grid energy or device");
  scored[1].shape[1] = 0;
  try {
    run({{atoms, 11}, {scored, 2}, op});
  } catch (const std::exception&) {
    return 0;
  }
  throw std::runtime_error("mismatched gradient accepted");
}
