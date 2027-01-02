#pragma once
// Dynamic host results for pose kinematics and Dunbrack sampling. Compile
// once in the CPU runtime, or directly in an embedded CPU adapter.
#include <tmol/kernels/host_rotamer_score.hh>

#pragma GCC visibility push(default)
extern "C" {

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
      HOST_REAL_OP(
          18,
          &tmol::kernels::host_conformer_coords<float>,
          &tmol::kernels::host_conformer_coords<double>);
      case 19:
        tmol::kernels::host_rotamer_candidates(in, *out);
        break;
      case 20:
        tmol::kernels::host_rotamer_score(in, *out);
        break;
      case 21:
        tmol::kernels::host_rotamer_hbond_bases(in, *out);
        break;
      case 22:
        tmol::kernels::host_rotamer_connections(in, *out);
        break;
      case 23:
        tmol::kernels::host_rotamer_na_topology(in, *out);
        break;
      case 24:
        tmol::kernels::host_rotamer_waters(in, *out);
        break;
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
