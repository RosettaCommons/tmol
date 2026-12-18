// CPU XLA FFI translation unit and host setup/workspace/spline C exports.
#include "xla_bridge.hh"
#include "dlpack_ffi.hh"

#pragma GCC visibility push(default)
extern "C" {

int tmol_bspline_coefficients(
    void* data,
    int bits,
    int rank,
    const int64_t* shape,
    char* error,
    size_t error_size) {
  using namespace tmol::kernels;
  try {
    check(
        data && shape && rank >= 2 && rank <= 4 && (bits == 32 || bits == 64),
        "invalid spline buffer, rank or precision");
    int64_t size = 1;
    for (int i = 0; i < rank; ++i) {
      check(
          shape[i] > 0 && shape[i] <= INT32_MAX / size,
          "spline extents must be positive and fit int32");
      size *= shape[i];
    }
    dispatch_real(bits == 32 ? DType::F32 : DType::F64, [&](auto real) {
      using Real = decltype(real);
      if (rank == 2)
        fit_spline<Real, 2>(data, shape);
      else if (rank == 3)
        fit_spline<Real, 3>(data, shape);
      else
        fit_spline<Real, 4>(data, shape);
    });
    return 0;
  } catch (const std::exception& e) {
    return write_dlpack_error(e.what(), error, error_size);
  } catch (...) {
    return write_dlpack_error("unknown spline error", error, error_size);
  }
}

uint64_t tmol_workspace_bytes(
    const char* name, const int64_t* dims, int ndims, int bits, int deriv) {
  if (!name || !dims || ndims < 1 || ndims > 4 || (bits != 32 && bits != 64))
    return UINT64_MAX;
  for (int i = 0; i < ndims; ++i)
    if (dims[i] < 0 || dims[i] > INT32_MAX) return UINT64_MAX;
  auto eq = [&](const char* k, int n) {
    return ndims == n && std::strcmp(name, k) == 0;
  };
  int64_t a = dims[0], b = ndims > 1 ? dims[1] : 0, c = ndims > 2 ? dims[2] : 0,
          d = ndims > 3 ? dims[3] : 0;
  try {
    using namespace tmol::kernels;
    return dispatch_real(
        bits == 32 ? DType::F32 : DType::F64, [&](auto rtag) -> uint64_t {
          using Real = decltype(rtag);
          constexpr bool f32 = std::is_same_v<Real, float>;
          auto dun = [&](int64_t poses, int64_t atoms, bool prec) -> uint64_t {
            if (poses > INT32_MAX / 3) return UINT64_MAX;
            size_t gv = prec && deriv && f32
                            ? DunbrackKernel::gradient_values(atoms)
                            : 0;
            return DunbrackWorkspace<Real>(a, b, deriv, nullptr, poses, gv)
                .storage.size_bytes();
          };
          auto nb = [&](auto ac, auto gc, bool prec) -> uint64_t {
            size_t gv = nonbonded_gradient_values(
                prec && f32, a, prec ? c : 0, gc, prec ? deriv : 0);
            return NonbondedWorkspace<Real, decltype(ac)::value>(
                       a, b, nullptr, gv)
                .storage.size_bytes();
          };
          using I1 = std::integral_constant<int, 1>;
          using I4 = std::integral_constant<int, 4>;
          if (eq("tmol_dunbrack", 2)) return dun(0, 0, false);
          if (eq("tmol_dunbrack_energy", 3)) return dun(c, 0, false);
          if (eq("tmol_dunbrack_precise", 4)) return dun(c, d, true);
          if (eq("tmol_backbone_torsion", 1))
            return a > INT32_MAX / 2 ? UINT64_MAX
                                     : (f32 ? 2 * a * sizeof(double) : 0);
          if (eq("tmol_backbone_torsion_precise", 2))
            return a > INT32_MAX / 2
                       ? UINT64_MAX
                       : BackboneWorkspace<Real>(
                             a, deriv && f32 ? backbone_gradient_values(b) : 0)
                             .storage.size_bytes();
          if (eq("tmol_rotamer_backbone_precise", 1))
            return BackboneWorkspace<Real>(
                       0, deriv && f32 ? backbone_gradient_values(a, true) : 0)
                .storage.size_bytes();
          if (eq("tmol_rotamer_nonbonded_weighted_precise", 1))
            return deriv && f32 ? rotamer_elec_gradient_bytes(a) : 0;
          if (eq("tmol_nonbonded", 2)) return nb(I4{}, 4, false);
          if (eq("tmol_nonbonded_weighted", 2)) return nb(I1{}, 1, false);
          if (eq("tmol_nonbonded_precise", 3)) return nb(I4{}, 4, true);
          if (eq("tmol_nonbonded_weighted_precise", 3))
            return nb(I1{}, 1, true);
#define TMOL_PAIR_SIZE(name, type, id, charged)               \
  if (eq("tmol_" #name, 2))                                   \
    return nb(                                                \
        std::integral_constant<                               \
            int,                                              \
            AtomPairKernel<type, charged>::accum_channels>{}, \
        type::channels,                                       \
        false);
#define TMOL_TYPED_PRECISE_SIZE(name, type, id) \
  if (eq("tmol_" #name "_precise", 3))          \
    return nb(                                  \
        std::integral_constant<int, type::channels>{}, type::channels, true);
#define TMOL_CHARGED_PRECISE_SIZE(name, type, id) \
  if (eq("tmol_rotamer_" #name "_precise", 1))    \
    return deriv && f32 ? rotamer_elec_gradient_bytes(a) : 0;
          TMOL_PAIR_SCORES(TMOL_PAIR_SIZE)
          TMOL_ATOM_PAIR_SCORES(TMOL_TYPED_PRECISE_SIZE)
          TMOL_CHARGE_PAIR_SCORES(TMOL_CHARGED_PRECISE_SIZE)
#undef TMOL_PAIR_SIZE
#undef TMOL_TYPED_PRECISE_SIZE
#undef TMOL_CHARGED_PRECISE_SIZE
#define TMOL_PRECISE_SIZE(name, type, id)                       \
  if (eq("tmol_" #name "_precise", 2))                          \
    return f32 ? PreciseBondedKernel<type>::values(a, b, deriv) \
                     * sizeof(double)                           \
               : 0;
          TMOL_BONDED_SCORES(TMOL_PRECISE_SIZE)
#undef TMOL_PRECISE_SIZE
          if (eq("tmol_inverse_kinematics", 1))
            return InverseKinematicsKernel::workspace_bytes<Real>(a);
#define TMOL_WATER_PAIR_SIZE(name, type)                              \
  if (eq("tmol_" #name, 3))                                           \
    return LKBallWorkspace<Real, false, false, false>(a, b, c, deriv) \
        .storage.size_bytes();                                        \
  if (eq("tmol_" #name "_weighted", 3))                               \
    return LKBallWorkspace<Real, true, false, false>(a, b, c, deriv)  \
        .storage.size_bytes();                                        \
  if (eq("tmol_" #name "_precise", 3))                                \
    return LKBallWorkspace<Real, false, false, f32>(a, b, c, deriv)   \
        .storage.size_bytes();                                        \
  if (eq("tmol_" #name "_weighted_precise", 3))                       \
    return LKBallWorkspace<Real, true, false, f32>(a, b, c, deriv)    \
        .storage.size_bytes();                                        \
  if (eq("tmol_rotamer_" #name, 3))                                   \
    return LKBallWorkspace<Real, false, true, false>(a, b, c, deriv)  \
        .storage.size_bytes();
          TMOL_WATER_PAIR_SCORES(TMOL_WATER_PAIR_SIZE)
#undef TMOL_WATER_PAIR_SIZE
#define TMOL_HBOND_SIZE(name, type, id)                                \
  if (eq("tmol_" #name, 3))                                            \
    return HBondWorkspace<Real, false, false>(a, b, c, nullptr, deriv) \
        .storage.size_bytes();                                         \
  if (eq("tmol_" #name "_precise", 3))                                 \
    return HBondWorkspace<Real, false, true>(a, b, c, nullptr, deriv)  \
        .storage.size_bytes();                                         \
  if (eq("tmol_rotamer_" #name, 3))                                    \
    return HBondWorkspace<Real, true, false>(a, b, c, nullptr, 0)      \
        .storage.size_bytes();
          TMOL_HBOND_SCORES(TMOL_HBOND_SIZE)
#undef TMOL_HBOND_SIZE
          return UINT64_MAX;
        });
  } catch (...) {
    return UINT64_MAX;
  }
}

double tmol_hbond_neighbor_reach() {
  return tmol::score::hbond::potentials::hbond_neighbor_reach();
}

size_t tmol_kinematic_host_array_size() {
  return sizeof(tmol::kernels::HostArray);
}

int tmol_kinematic_host_prepare(
    int32_t operation,
    const tmol::kernels::HostArray* arrays,
    int64_t array_count,
    const int64_t* scalars,
    int64_t scalar_count,
    void** result,
    char* error,
    size_t error_size) {
  if (!result) return 1;
  *result = nullptr;
  try {
    using Planner = tmol::kinematics::HostPoseKinematics<>;
    tmol::ContextManager ctx;
    tmol::kernels::HostArguments in(arrays, array_count, scalars, scalar_count);
    auto out = std::make_unique<tmol::kernels::HostResult>();
#define HOST_OP(ID, FN)                            \
  case ID:                                         \
    tmol::kernels::invoke_host(FN, ctx, in, *out); \
    break
#define HOST_REAL_OP(ID, F32, F64)                                           \
  case ID:                                                                   \
    tmol::kernels::check(array_count >= 1, "missing host coordinate array"); \
    if (arrays[0].scalar_type == 3)                                          \
      tmol::kernels::invoke_host(F32, ctx, in, *out);                        \
    else if (arrays[0].scalar_type == 4)                                     \
      tmol::kernels::invoke_host(F64, ctx, in, *out);                        \
    else                                                                     \
      throw std::invalid_argument("host coordinates must be float32/64");    \
    break
    switch (operation) {
      HOST_OP(2, &Planner::get_children);
      HOST_OP(8, &Planner::create_minimizer_map);
      HOST_OP(10, &Planner::assemble_pose);
      HOST_REAL_OP(
          11,
          &tmol::kernels::host_inverse_kinematics<float>,
          &tmol::kernels::host_inverse_kinematics<double>);
      HOST_REAL_OP(
          12,
          &tmol::pack::rotamer::dunbrack::HostDunbrackSampling<float>::f,
          &tmol::pack::rotamer::dunbrack::HostDunbrackSampling<double>::f);
      HOST_OP(13, &tmol::kernels::sampling_host_layout);
      HOST_OP(14, &tmol::kernels::sampling_host_offsets);
      HOST_OP(17, &tmol::kernels::annealing_phase_seeds);
      default:
        throw std::invalid_argument("unknown native pose operation");
    }
#undef HOST_OP
#undef HOST_REAL_OP
    *result = out.release();
    return 0;
  } catch (const std::exception& e) {
    if (error && error_size) std::snprintf(error, error_size, "%s", e.what());
  } catch (...) {
    if (error && error_size)
      std::snprintf(error, error_size, "unknown native pose preparation error");
  }
  return 1;
}

int64_t tmol_kinematic_host_result_count(const void* result) {
  return result ? static_cast<const tmol::kernels::HostResult*>(result)
                      ->arrays.size()
                : -1;
}

int tmol_kinematic_host_result_array(
    const void* result, int64_t index, tmol::kernels::HostArray* array) {
  if (!result || !array || index < 0) return 1;
  const auto& vals =
      static_cast<const tmol::kernels::HostResult*>(result)->arrays;
  if (size_t(index) >= vals.size()) return 1;
  *array = vals[index].array;
  return 0;
}

void tmol_kinematic_host_release(void* result) {
  delete static_cast<tmol::kernels::HostResult*>(result);
}

}  // extern "C"
#pragma GCC visibility pop
