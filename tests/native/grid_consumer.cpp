// Standalone CPU consumer. Build with TMOL_SHARED_PLAN_CPU and link the
// runtime to exercise the exact same call out of line.
#include <tmol/kernels/grid_adapter.hh>
#include "plan.h"
#include <cmath>
#include <stdexcept>

using namespace tmol::kernels;

// Two identical neutral probes with unit LJ radius and well depth have their
// minimum at distance two. No prepared frontend tables or atom buffers needed.
void build_one_voxel() {
  float xyz[3] = {2, 0, 0}, origin[3] = {}, charge = 0;
  float type[6] = {1, 1, 0, 0, 1, 0}, lj[5] = {6, 0.6f, 3, 3, 2};
  float elec[11] = {80, 6, 0.44f, 1.6f, 5.5f};
  int64_t index = 0, cells[2] = {0, 1}, dims[3] = {1, 1, 1};
  double weights[4] = {};
  TensorRef inputs[] = {
      {xyz, {1, 3}, 2},
      {&index, {1}, 1, DType::I64},
      {&charge, {1}, 1},
      {nullptr, {0, 4, 3}, 3},
      {&index, {1}, 1, DType::I64},
      {type, {1, 6}, 2},
      {cells, {2}, 1, DType::I64},
      {&index, {1}, 1, DType::I64},
      {origin, {3}, 1},
      {dims, {3}, 1, DType::I64},
      {origin, {3}, 1},
      {lj, {1, 5}, 2},
      {elec, {1, 11}, 2},
      {weights, {4}, 1, DType::F64},
      {dims, {3}, 1, DType::I64}};
  float atr, rep, sol, potential;
  TensorRef outputs[] = {
      {&atr, {1, 1}, 2},
      {&rep, {1, 1}, 2},
      {&sol, {1, 1}, 2},
      {&potential, {1}, 1}};
  GridStage::run<KernelOps, Device::CPU>(
      {{inputs, 15}, {outputs, 4}, int64_t(GridOp::Build)}, 0.5, 0.0);
  if (atr != -1 || rep != 1 || sol != 0 || potential != 0)
    throw std::runtime_error("incorrect receptor grid");
}

int main(int argc, char**) {
  bool const metal = argc > 1;
  if (metal && !tmol_plan_metal_available()) return 77;
  build_one_voxel();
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
