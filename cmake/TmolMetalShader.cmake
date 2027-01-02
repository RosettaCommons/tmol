# Flatten includes for runtime Metal compilation. The host preprocessor
# uses the Metal stubs so this build does not need the Xcode Metal toolchain.
function(tmol_embed_metal_shader TARGET NAME SYMBOL)
  set(_stem "tmol/backends/metal/${NAME}")
  if(NOT DEFINED _TMOL_METAL_ROOT)
    set(_TMOL_METAL_ROOT "${CMAKE_SOURCE_DIR}")
  endif()
  set(_in "${_TMOL_METAL_ROOT}/${_stem}.metal.in")
  set(_header "${_TMOL_GENERATED}/${_stem}_source.h")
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
            "-DSYMBOL=${SYMBOL}" -P "${_embed}"
    DEPENDS "${_in}" "${_embed}"
    DEPFILE "${_dep}"
    COMMENT "Embedding ${NAME} for runtime Metal compilation"
    VERBATIM
  )
  target_sources(${TARGET} PRIVATE "${_header}")
endfunction()
