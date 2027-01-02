enable_language(OBJCXX)
include("${CMAKE_CURRENT_LIST_DIR}/../cmake/TmolMetalShader.cmake")
set(_TMOL_METAL_ROOT "${headers}")
set(_TMOL_GENERATED "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(NOT SKBUILD)
  find_package(Python REQUIRED COMPONENTS Interpreter)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    ../tmol_core/scoring/channels.py ../tmol_core/scoring/native.py)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -S -m tmol_core.scoring.native "${_TMOL_GENERATED}"
    WORKING_DIRECTORY "${headers}"
    COMMAND_ERROR_IS_FATAL ANY
  )
endif()
target_include_directories(tmol_plan PRIVATE "${_TMOL_GENERATED}")
target_compile_definitions(tmol_plan PRIVATE TMOL_METAL_OFFLOAD)
target_link_libraries(tmol_plan PRIVATE "-framework Metal" "-framework Foundation")
target_sources(tmol_plan PRIVATE metal.mm)
set_source_files_properties(metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
set_target_properties(tmol_plan PROPERTIES OBJCXX_STANDARD 17 OBJCXX_VISIBILITY_PRESET hidden)
tmol_embed_metal_shader(tmol_plan score/common/atom_pair_mps_kernels kAtomPairMetalShaderSource)
tmol_embed_metal_shader(tmol_plan score/common/pose_total_reduce_mps_kernels kPoseTotalReduceMetalShaderSource)
tmol_embed_metal_shader(tmol_plan score/hbond/potentials/hbond_mps_kernels kHBondMetalShaderSource)
tmol_embed_metal_shader(tmol_plan score/gridscore/potentials/grid_score_mps_kernels kGridScoreMetalShaderSource)
tmol_embed_metal_shader(tmol_plan pack/compiled/annealer_mps_kernels kAnnealerMetalShaderSource)
