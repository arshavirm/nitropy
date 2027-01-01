# Nitro CMake package configuration.
#
# Provides nitro_add_library() and nitro_add_executable(). The functions compile
# Nitro sources to a native object through the installed ``nitro`` command and
# add that object to a regular CMake target, so C and Nitro can be linked by the
# same CMake project.

include(CMakeFindDependencyMacro)

if(NOT NITRO_EXECUTABLE)
  find_program(NITRO_EXECUTABLE NAMES nitro nitro.exe)
endif()
if(NOT NITRO_EXECUTABLE)
  set(Nitro_FOUND FALSE)
  set(Nitro_NOT_FOUND_MESSAGE
    "The Nitro compiler executable was not found. Install nitro-python or set NITRO_EXECUTABLE.")
  return()
endif()

set(NITRO_FOUND TRUE)
set(Nitro_FOUND TRUE)

function(_nitro_add_target target kind)
  set(options)
  set(one_value_args ENTRY TARGET_TRIPLE OUTPUT_NAME)
  set(multi_value_args SOURCES DEPENDS)
  cmake_parse_arguments(NITRO "${options}" "${one_value_args}" "${multi_value_args}" ${ARGN})

  if(NOT NITRO_SOURCES)
    message(FATAL_ERROR "${kind} ${target} requires at least one SOURCES argument")
  endif()
  if(kind STREQUAL "EXECUTABLE" AND NOT NITRO_ENTRY)
    message(FATAL_ERROR "nitro_add_executable(${target}) requires ENTRY <name>")
  endif()

  set(_object "${CMAKE_CURRENT_BINARY_DIR}/${target}_nitro${CMAKE_C_OUTPUT_EXTENSION}")
  if(MSVC)
    set(_object "${CMAKE_CURRENT_BINARY_DIR}/${target}_nitro.obj")
  elseif(WIN32)
    set(_object "${CMAKE_CURRENT_BINARY_DIR}/${target}_nitro.o")
  endif()

  set(_command "${NITRO_EXECUTABLE}" -c -q -o "${_object}")
  if(kind STREQUAL "LIBRARY")
    list(APPEND _command -l)
  else()
    list(APPEND _command --entry "${NITRO_ENTRY}")
  endif()
  if(NITRO_TARGET_TRIPLE)
    list(APPEND _command --target "${NITRO_TARGET_TRIPLE}")
  endif()
  list(APPEND _command ${NITRO_SOURCES})

  add_custom_command(
    OUTPUT "${_object}"
    COMMAND ${_command}
    DEPENDS ${NITRO_SOURCES} ${NITRO_DEPENDS}
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Compiling Nitro sources for ${target}"
    VERBATIM)

  if(kind STREQUAL "LIBRARY")
    add_library(${target} STATIC "${_object}")
  else()
    add_executable(${target} "${_object}")
  endif()
  set_source_files_properties("${_object}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  set_target_properties(${target} PROPERTIES LINKER_LANGUAGE C)

  if(NITRO_OUTPUT_NAME)
    set_target_properties(${target} PROPERTIES OUTPUT_NAME "${NITRO_OUTPUT_NAME}")
  endif()
  if(kind STREQUAL "EXECUTABLE")
    if(MSVC)
      target_link_options(${target} PRIVATE "/ENTRY:${NITRO_ENTRY}")
    else()
      target_link_options(${target} PRIVATE "-Wl,-e,${NITRO_ENTRY}")
    endif()
  endif()
endfunction()

function(nitro_add_library target)
  _nitro_add_target(${target} LIBRARY ${ARGN})
endfunction()

function(nitro_add_executable target)
  _nitro_add_target(${target} EXECUTABLE ${ARGN})
endfunction()

set(Nitro_VERSION "0.15.0")
set(NITRO_VERSION "${Nitro_VERSION}")
mark_as_advanced(NITRO_EXECUTABLE)
