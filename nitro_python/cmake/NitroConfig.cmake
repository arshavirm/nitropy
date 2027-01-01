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
  set(one_value_args ENTRY TARGET_TRIPLE OUTPUT_NAME PROJECT PROJECT_DIR)
  set(multi_value_args SOURCES DEPENDS)
  cmake_parse_arguments(NITRO "${options}" "${one_value_args}" "${multi_value_args}" ${ARGN})

  if(NITRO_PROJECT AND NITRO_PROJECT_DIR)
    message(FATAL_ERROR "${kind} ${target} accepts only one of PROJECT or PROJECT_DIR")
  endif()
  if(NITRO_PROJECT_DIR)
    set(NITRO_PROJECT "${NITRO_PROJECT_DIR}")
  endif()

  # A project already describes its complete source graph and linker setup in
  # nitro_build.  Let Nitro own that build instead of requiring callers to
  # enumerate every .nitro file in CMake.
  if(NITRO_PROJECT)
    get_filename_component(_project_dir "${NITRO_PROJECT}" ABSOLUTE
      BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    if(NOT IS_DIRECTORY "${_project_dir}")
      message(FATAL_ERROR "${kind} ${target} PROJECT must be a directory: ${_project_dir}")
    endif()
    if(NOT EXISTS "${_project_dir}/nitro_build")
      message(FATAL_ERROR "${kind} ${target} PROJECT has no nitro_build manifest: ${_project_dir}")
    endif()

    set(_command "${NITRO_EXECUTABLE}" build)
    if(NITRO_ENTRY)
      list(APPEND _command --entry "${NITRO_ENTRY}")
    endif()
    if(NITRO_TARGET_TRIPLE)
      list(APPEND _command --target "${NITRO_TARGET_TRIPLE}")
    endif()
    if(kind STREQUAL "LIBRARY")
      list(APPEND _command --library)

      # A project library must be a real CMake library target so consumers can
      # link it.  Nitro's project builder names the object after the manifest
      # project name and places it in .build.
      file(READ "${_project_dir}/nitro_build" _project_manifest)
      string(REGEX MATCH "name[ \t]*=[ \t]*\"([^\"]+)\"" _name_match
        "${_project_manifest}")
      if(NOT _name_match)
        message(FATAL_ERROR
          "${kind} ${target} PROJECT manifest must define [project].name")
      endif()
      set(_project_name "${CMAKE_MATCH_1}")
      if(MSVC OR WIN32)
        set(_project_object "${_project_dir}/.build/${_project_name}.obj")
      else()
        set(_project_object "${_project_dir}/.build/${_project_name}.o")
      endif()
      file(GLOB_RECURSE _project_sources CONFIGURE_DEPENDS
        "${_project_dir}/*.nitro")
      set_source_files_properties("${_project_object}"
        PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
      add_custom_command(
        OUTPUT "${_project_object}"
        COMMAND ${_command}
        DEPENDS "${_project_dir}/nitro_build" ${_project_sources} ${NITRO_DEPENDS}
        WORKING_DIRECTORY "${_project_dir}"
        COMMENT "Building Nitro project library ${_project_dir}"
        VERBATIM)
      add_library(${target} STATIC "${_project_object}")
      set_target_properties(${target} PROPERTIES LINKER_LANGUAGE C)
      return()
    endif()
    add_custom_target(${target} ALL
      COMMAND ${_command}
      DEPENDS "${_project_dir}/nitro_build" ${NITRO_DEPENDS}
      WORKING_DIRECTORY "${_project_dir}"
      COMMENT "Building Nitro project ${_project_dir}"
      VERBATIM)
    return()
  endif()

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

  # Mark the generated file as an external object before attaching it to the
  # target so Visual Studio generators keep it out of the compile sources.
  set_source_files_properties("${_object}"
    PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)

  if(MSVC)
    find_program(NITRO_IR_COMPILER NAMES clang clang.exe)
    if(NOT NITRO_IR_COMPILER)
      message(FATAL_ERROR
        "MSVC Nitro targets require clang to convert LLVM IR to a COFF object; "
        "set NITRO_IR_COMPILER to the clang executable")
    endif()
    set(_ir "${CMAKE_CURRENT_BINARY_DIR}/${target}_nitro.ll")
    set(_command "${NITRO_EXECUTABLE}" -q -o "${_ir}")
    if(kind STREQUAL "LIBRARY")
      list(APPEND _command -l)
    else()
      list(APPEND _command --entry "${NITRO_ENTRY}")
    endif()
    if(NITRO_TARGET_TRIPLE)
      list(APPEND _command --target "${NITRO_TARGET_TRIPLE}")
    endif()
    list(APPEND _command ${NITRO_SOURCES})
    set(_compile_object_command "${NITRO_IR_COMPILER}" -x ir -c "${_ir}" -o "${_object}")
    if(NITRO_TARGET_TRIPLE)
      list(APPEND _compile_object_command -target "${NITRO_TARGET_TRIPLE}")
    endif()
  else()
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
  endif()

  if(MSVC)
    add_custom_command(
      OUTPUT "${_object}"
      COMMAND ${_command}
      COMMAND ${_compile_object_command}
      DEPENDS ${NITRO_SOURCES} ${NITRO_DEPENDS}
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
      COMMENT "Compiling Nitro sources for ${target}"
      VERBATIM)
  else()
    add_custom_command(
      OUTPUT "${_object}"
      COMMAND ${_command}
      DEPENDS ${NITRO_SOURCES} ${NITRO_DEPENDS}
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
      COMMENT "Compiling Nitro sources for ${target}"
      VERBATIM)
  endif()

  if(kind STREQUAL "LIBRARY")
    add_library(${target} STATIC "${_object}")
  else()
    add_executable(${target} "${_object}")
  endif()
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
