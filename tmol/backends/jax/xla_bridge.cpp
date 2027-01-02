// CPU XLA FFI translation unit and host setup/workspace/spline C exports.
#include "xla_bridge.hh"
#include "dlpack_ffi.hh"
#ifndef TMOL_SHARED_PLAN
#include <tmol/kernels/host_ops.impl.hh>
#endif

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
    check(bits == 32 || bits == 64, "invalid spline precision");
    fit_spline_table(data, bits == 32 ? DType::F32 : DType::F64, rank, shape);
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
          auto nb = [&](auto count, bool precise) -> uint64_t {
            constexpr int channels = decltype(count)::value;
            size_t gv = nonbonded_gradient_values(
                precise && f32, a, c, channels, deriv);
            return NonbondedWorkspace<Real, channels>(a, b, nullptr, gv)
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
          if (eq("tmol_nonbonded", 2)) return nb(I4{}, false);
          if (eq("tmol_nonbonded_weighted", 2)) return nb(I1{}, false);
          if (eq("tmol_nonbonded_precise", 3)) return nb(I4{}, true);
          if (eq("tmol_nonbonded_weighted_precise", 3)) return nb(I1{}, true);
#define TMOL_PAIR_SIZE(name, type, id, layout)                    \
  if (eq("tmol_" #name, 2)                                        \
      || (!layout::charged && eq("tmol_" #name "_precise", 3)))   \
    return nb(                                                    \
        std::integral_constant<                                   \
            int,                                                  \
            AtomPairKernel<type, layout>::accum_channels>{},      \
        ndims == 3);                                              \
  if (layout::charged && eq("tmol_rotamer_" #name "_precise", 1)) \
    return deriv && f32 ? rotamer_elec_gradient_bytes(a) : 0;
          TMOL_PAIR_SCORES(TMOL_PAIR_SIZE)
#undef TMOL_PAIR_SIZE
#define TMOL_PRECISE_SIZE(name, type, id)                       \
  if (eq("tmol_" #name "_precise", 2))                          \
    return f32 ? PreciseBondedKernel<type>::values(a, b, deriv) \
                     * sizeof(double)                           \
               : 0;
          TMOL_BONDED_SCORES(TMOL_PRECISE_SIZE)
#undef TMOL_PRECISE_SIZE
          if (eq("tmol_inverse_kinematics", 1))
            return InverseKinematicsKernel::workspace_bytes<Real>(a);
#define TMOL_WATER_SIZE(key, weighted, rotamer, precise)                     \
  if (eq(key, 3))                                                            \
    return LKBallWorkspace<Real, weighted, rotamer, precise>(a, b, c, deriv) \
        .storage.size_bytes();
#define TMOL_WATER_PAIR_SIZE(name, type)                               \
  TMOL_WATER_SIZE("tmol_" #name, false, false, false)                  \
  TMOL_WATER_SIZE("tmol_" #name "_weighted", true, false, false)       \
  TMOL_WATER_SIZE("tmol_" #name "_precise", false, false, f32)         \
  TMOL_WATER_SIZE("tmol_" #name "_weighted_precise", true, false, f32) \
  TMOL_WATER_SIZE("tmol_rotamer_" #name, false, true, false)
          TMOL_WATER_PAIR_SCORES(TMOL_WATER_PAIR_SIZE)
#undef TMOL_WATER_PAIR_SIZE
#undef TMOL_WATER_SIZE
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

}  // extern "C"
#pragma GCC visibility pop
