#include <tmol/utility/tensor/native_library.hh>
#ifdef WITH_CUDA
#include <optional>
#include <tmol/utility/tensor/native_cuda.hh>
#endif

#include <tmol/dock/lbfgs_compiled.hh>
#include <tmol/score/common/device_operations.hh>
#include <tmol/utility/function_dispatch/aten.hh>
#include <tmol/utility/tensor/TensorCast.h>

namespace tmol {
namespace dock {

using tmol::native::Tensor;
ContextManager mgr;

std::tuple<Tensor, Tensor, Tensor> lbfgs_direction(
    Tensor x,
    Tensor g,
    Tensor s_hist,
    Tensor y_hist,
    Tensor rho,
    Tensor gamma,
    Tensor shrink,
    int64_t n_trials) {
  TORCH_CHECK(n_trials > 0, "n_trials must be positive");
#ifdef WITH_CUDA
  // TView drops the device index, so guard before CUDA dispatch.
  std::optional<tmol::native::CUDAGuard> guard;
  if (x.is_cuda()) guard.emplace(x.device());
#endif
  TORCH_CHECK(s_hist.size(1) <= MAX_HISTORY, "L-BFGS history is too long");
  Tensor trial_x, alpha, gd;
  TMOL_DISPATCH_FLOATING_DEVICE(
      x.options(), "lbfgs_direction", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        auto result =
            LBFGSDispatch<score::common::DeviceOperations, Dev, Real>::
                direction(
                    mgr,
                    TCAST(x),
                    TCAST(g),
                    TCAST(s_hist),
                    TCAST(y_hist),
                    TCAST(rho),
                    TCAST(gamma),
                    TCAST(shrink),
                    n_trials);
        trial_x = std::get<0>(result).tensor;
        alpha = std::get<1>(result).tensor;
        gd = std::get<2>(result).tensor;
      }));
  return {trial_x, alpha, gd};
}

// Updates its state arguments in place; returns the active mask for chaining.
Tensor lbfgs_update(
    Tensor x,
    Tensor f,
    Tensor g,
    Tensor s_hist,
    Tensor y_hist,
    Tensor rho,
    Tensor gamma,
    Tensor shrink,
    Tensor small,
    Tensor active,
    Tensor trial_x,
    Tensor trial_f,
    Tensor trial_g,
    Tensor alpha,
    Tensor gd,
    double c1,
    double atol,
    int64_t patience) {
  TORCH_CHECK(
      trial_f.dim() == 2 && trial_f.size(1) > 0, "n_trials must be positive");
  TORCH_CHECK(
      trial_f.size(0) == x.size(0) && alpha.sizes() == trial_f.sizes()
          && trial_x.dim() == 3 && trial_x.size(0) == x.size(0)
          && trial_x.size(1) == trial_f.size(1) && trial_x.size(2) == x.size(1)
          && trial_g.sizes() == trial_x.sizes(),
      "expected trial coordinates/gradients [pose, trial, dof] and "
      "energies/steps [pose, trial]");
#ifdef WITH_CUDA
  // TView drops the device index, so guard before CUDA dispatch.
  std::optional<tmol::native::CUDAGuard> guard;
  if (x.is_cuda()) guard.emplace(x.device());
#endif
  TORCH_CHECK(s_hist.size(1) <= MAX_HISTORY, "L-BFGS history is too long");
  TMOL_DISPATCH_FLOATING_DEVICE(
      x.options(), "lbfgs_update", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        LBFGSDispatch<score::common::DeviceOperations, Dev, Real>::update(
            mgr,
            TCAST(x),
            TCAST(f),
            TCAST(g),
            TCAST(s_hist),
            TCAST(y_hist),
            TCAST(rho),
            TCAST(gamma),
            TCAST(shrink),
            TCAST(small),
            TCAST(active),
            TCAST(trial_x),
            TCAST(trial_f),
            TCAST(trial_g),
            TCAST(alpha),
            TCAST(gd),
            Real(c1),
            Real(atol),
            patience);
      }));
  return active;
}

Tensor greedy_diverse_mask(Tensor too_close) {
  TORCH_CHECK(
      too_close.dim() == 2 && too_close.size(0) == too_close.size(1),
      "too_close must be a square 2D tensor");
  TORCH_CHECK(
      too_close.scalar_type() == tmol::native::ScalarType::Bool,
      "too_close must have bool dtype");
  auto contiguous = too_close.contiguous();
  if (contiguous.is_cuda()) {
#ifdef WITH_CUDA
    tmol::native::CUDAGuard guard(contiguous.device());
    return DiversityDispatch<tmol::Device::CUDA>::greedy_diverse_mask(
               mgr, TCAST(contiguous))
        .tensor;
#else
    TORCH_CHECK(false, "greedy_diverse_mask: CUDA support was not compiled in");
#endif
  }
  return DiversityDispatch<tmol::Device::CPU>::greedy_diverse_mask(
             mgr, TCAST(contiguous))
      .tensor;
}

TMOL_LIBRARY(tmol_dock, m) {
  m.def("lbfgs_direction", TMOL_FN(&lbfgs_direction));
  m.def("lbfgs_update", TMOL_FN(&lbfgs_update));
  m.def("greedy_diverse_mask", TMOL_FN(&greedy_diverse_mask));
}

}  // namespace dock
}  // namespace tmol
