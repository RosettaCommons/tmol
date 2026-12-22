// Both stable and local-runtime Torch bindings must accept gradient slices.
#include <tmol/utility/tensor/TensorUtil.h>
#include <tmol/score/hbond/potentials/params_types.hh>

// Metal stores each coefficient in a pair of float32 lanes.
using namespace tmol::score::hbond::potentials;
template <tmol::Device D>
using Poly = tmol::enable_tensor_view<HBondPolysFor<D>>;
static_assert(Poly<tmol::Device::CPU>::consumed_dims(0) == 48);
static_assert(Poly<tmol::Device::MPS>::consumed_dims(0) == 96);
static_assert(std::is_same_v<Poly<tmol::Device::MPS>::PrimitiveType, float>);

void copy_gradient(tmol::native::Tensor source) {
  auto result = tmol::native::realigned_copy(source);
  (void)result;
}
