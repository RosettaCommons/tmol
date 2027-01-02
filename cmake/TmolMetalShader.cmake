# Native CPU buffers and Torch MPS tensors use different command queues, but
# both compile the same sources. Keep one copy in the shared runtime.
function(tmol_common_metal_shaders TARGET _TMOL_SHADER_MODE)
  if(_TMOL_SHADER_MODE STREQUAL "LINK" AND TMOL_PLAN_CPU_LIBRARY)
    # A developer can also link a CPU-only runtime. In that case the Torch
    # adapter still embeds its shaders, just like an unlinked source build.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${TMOL_PLAN_CPU_LIBRARY}")
    execute_process(COMMAND "${CMAKE_NM}" -gU "${TMOL_PLAN_CPU_LIBRARY}"
      OUTPUT_VARIABLE _exports COMMAND_ERROR_IS_FATAL ANY)
    if(_exports MATCHES "_tmol_cpu_rotamer_shader_v1")
      set(_TMOL_SHADER_MODE IMPORT)
      target_compile_definitions(${TARGET} PRIVATE TMOL_SHARED_METAL)
    endif()
  endif()
  tmol_embed_metal_shader(${TARGET} score/common/atom_pair_mps_kernels tmol_cpu_pair_shader_v1)
  tmol_embed_metal_shader(${TARGET} score/common/sphere_overlap_mps_kernels tmol_cpu_neighbors_shader_v1)
  tmol_embed_metal_shader(${TARGET} score/common/pose_total_reduce_mps_kernels tmol_cpu_reduce_shader_v1)
  tmol_embed_metal_shader(${TARGET} score/hbond/potentials/hbond_mps_kernels tmol_cpu_hbond_shader_v1)
  tmol_embed_metal_shader(${TARGET} score/ljlk/potentials/ljlk_elec_mps_kernels tmol_cpu_rotamer_shader_v1)
  tmol_embed_metal_shader(${TARGET} score/lk_ball/potentials/gen_pose_waters_mps_kernels tmol_cpu_water_shader_v1)
  tmol_embed_metal_shader(${TARGET} score/lk_ball/potentials/lk_ball_mps_kernels tmol_cpu_lk_ball_shader_v1)
  tmol_embed_metal_shader(${TARGET} score/gridscore/potentials/grid_score_mps_kernels tmol_cpu_grid_shader_v1)
  tmol_embed_metal_shader(${TARGET} pack/compiled/annealer_mps_kernels tmol_cpu_anneal_shader_v1)
endfunction()

# Flatten includes for runtime Metal compilation. The host preprocessor
# uses the Metal stubs so this build does not need the Xcode Metal toolchain.
function(tmol_embed_metal_shader TARGET NAME SYMBOL)
  set(_stem "tmol/backends/metal/${NAME}")
  if(NOT DEFINED _TMOL_METAL_ROOT)
    set(_TMOL_METAL_ROOT "${CMAKE_SOURCE_DIR}")
  endif()
  set(_in "${_TMOL_METAL_ROOT}/${_stem}.metal.in")
  set(_header "${_TMOL_GENERATED}/${_stem}_source.h")
  if(_TMOL_SHADER_MODE STREQUAL "IMPORT")
    file(GENERATE OUTPUT "${_header}"
      CONTENT "#pragma once\nextern \"C\" const char ${SYMBOL}[];\n")
    return()
  endif()
  set(_raw "${_TMOL_GENERATED}/${_stem}.raw.metal")
  set(_dep "${_TMOL_GENERATED}/${_stem}.metal.d")
  set(_embed "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/EmbedMetalSource.cmake")
  get_filename_component(_dir "${_header}" DIRECTORY)

  # The depfile tracks transitive includes in the original shader.
  add_custom_command(
    OUTPUT "${_header}"
    BYPRODUCTS "${_raw}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_dir}"
    COMMAND "${CMAKE_CXX_COMPILER}" -E -x c++ -std=c++17
            -D__METAL_VERSION__=320
            -I "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/mslstub"
            -I "${_TMOL_GENERATED}"
            -I "${_TMOL_METAL_ROOT}"
            -I "${_TMOL_METAL_ROOT}/tmol/extern"
            -MD -MF "${_dep}" -MQ "${_header}"
            "${_in}" -o "${_raw}"
    COMMAND "${CMAKE_COMMAND}" "-DIN=${_raw}" "-DOUT=${_header}"
            "-DSYMBOL=${SYMBOL}" "-DMODE=${_TMOL_SHADER_MODE}" -P "${_embed}"
    DEPENDS "${_in}" "${_embed}"
    DEPFILE "${_dep}"
    COMMENT "Embedding ${NAME} for runtime Metal compilation"
    VERBATIM
  )
  target_sources(${TARGET} PRIVATE "${_header}")
endfunction()
