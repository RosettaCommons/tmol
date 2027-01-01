#include <tmol/backends/cuda/score/common/device_operations.cuda.impl.cuh>
#define TMOL_GRID_DEVICE tmol::Device::CUDA
#include <tmol/score/gridscore/potentials/instantiate.impl.hh>
#undef TMOL_GRID_DEVICE
