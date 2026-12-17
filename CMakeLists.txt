cmake_minimum_required(VERSION 3.18)
project(fireredvad VERSION 1.2.0 LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/.dist/Release"
        CACHE PATH "Installation directory" FORCE)
endif()

# ============================================================================
# Project Configuration
# ============================================================================

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Options
option(fireredvad_BUILD_EXAMPLES "Build FireRedVAD examples" ON)
option(fireredvad_USE_CUDA "Enable CUDA support" OFF)
option(fireredvad_BUILD_SHARED "Build shared library" OFF)
option(fireredvad_BUILD_CONVERTER "Build the native GGUF converter API and CLI" ON)
option(fireredvad_BUILD_BENCHMARK_TOOLS "Build developer-only hidden offline corpus benchmark tools" OFF)

if(fireredvad_USE_CUDA)
    set(GGML_CUDA ON CACHE BOOL "Enable GGML CUDA support")
endif()

# ============================================================================
# Find Dependencies
# ============================================================================

# GGML (required)
if(NOT TARGET ggml)
    include(FetchContent)
    FetchContent_Declare(ggml
        GIT_REPOSITORY https://github.com/ggml-org/ggml.git
        GIT_TAG 1b7fc2e968acd728a254926a97e673ce375e0942
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(ggml)
endif()

# ============================================================================
# Library Sources
# ============================================================================

set(fireredvad_SOURCES
    src/firered_vad.cpp
    src/firered_fbank.cpp
    src/firered_postprocess.cpp
    src/converter/firered_vad_converter.cpp
)

set(fireredvad_HEADERS
    include/fireredvad/firered_vad.h
    src/firered_fbank.h
)

# ============================================================================
# Library Target
# ============================================================================

if(fireredvad_BUILD_SHARED)
    add_library(fireredvad SHARED ${fireredvad_SOURCES} ${fireredvad_HEADERS})
else()
    add_library(fireredvad STATIC ${fireredvad_SOURCES} ${fireredvad_HEADERS})
endif()

add_library(fireredvad::vad ALIAS fireredvad)
set_target_properties(fireredvad PROPERTIES EXPORT_NAME vad)

# ============================================================================
# Include Directories
# ============================================================================

target_include_directories(fireredvad
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# ============================================================================
# Link Libraries
# ============================================================================

target_link_libraries(fireredvad
    PUBLIC
        $<BUILD_INTERFACE:ggml>
    PRIVATE
        $<$<BOOL:${fireredvad_USE_CUDA}>:ggml-cuda>
)

# ============================================================================
# Compiler Settings
# ============================================================================

target_compile_features(fireredvad PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(fireredvad PRIVATE
        /W4
        /WX-        # Don't treat warnings as errors (for now)
        /permissive-
        /Zc:__cplusplus
        /utf-8
    )
    
    # Suppress specific warnings
    target_compile_definitions(fireredvad PRIVATE
        _CRT_SECURE_NO_WARNINGS
        _SILENCE_ALL_CXX17_DEPRECATION_WARNINGS
    )
else()
    target_compile_options(fireredvad PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Wno-unused-parameter
        -Wno-unused-function
    )
endif()

# ============================================================================
# Platform-specific Settings
# ============================================================================

if(WIN32)
    target_compile_definitions(fireredvad PRIVATE
        WIN32_LEAN_AND_MEAN
        NOMINMAX
    )
endif()

set(FIREREDVAD_CUDA_RUNTIME_FILES "")
if(WIN32 AND fireredvad_USE_CUDA)
    set(_cuda_bin_paths "")
    if(DEFINED ENV{CUDA_PATH})
        list(APPEND _cuda_bin_paths "$ENV{CUDA_PATH}/bin" "$ENV{CUDA_PATH}/bin/x64")
    endif()
    if(DEFINED CUDAToolkit_BIN_DIR)
        list(APPEND _cuda_bin_paths "${CUDAToolkit_BIN_DIR}")
    endif()
    foreach(_cuda_bin IN LISTS _cuda_bin_paths)
        file(GLOB _cuda_runtime_candidates
            "${_cuda_bin}/cublas64_*.dll"
            "${_cuda_bin}/cublasLt64_*.dll"
            "${_cuda_bin}/cudart64_*.dll"
            "${_cuda_bin}/nvrtc64_*.dll"
            "${_cuda_bin}/x64/cublas64_*.dll"
            "${_cuda_bin}/x64/cublasLt64_*.dll"
            "${_cuda_bin}/x64/cudart64_*.dll"
        )
        list(APPEND FIREREDVAD_CUDA_RUNTIME_FILES ${_cuda_runtime_candidates})
    endforeach()
    list(REMOVE_DUPLICATES FIREREDVAD_CUDA_RUNTIME_FILES)
endif()

function(fireredvad_copy_windows_runtime target_name)
    if(NOT WIN32)
        return()
    endif()
    set(_runtime_targets ggml-base ggml)
    foreach(_cpu_variant IN ITEMS
            ggml-cpu
            ggml-cpu-x64
            ggml-cpu-sse42
            ggml-cpu-sandybridge
            ggml-cpu-haswell
            ggml-cpu-skylakex
            ggml-cpu-cannonlake
            ggml-cpu-cascadelake
            ggml-cpu-icelake
            ggml-cpu-alderlake)
        if(TARGET ${_cpu_variant})
            list(APPEND _runtime_targets ${_cpu_variant})
        endif()
    endforeach()
    foreach(_backend IN ITEMS ggml-cuda ggml-vulkan ggml-metal)
        if(TARGET ${_backend})
            list(APPEND _runtime_targets ${_backend})
        endif()
    endforeach()
    set(_runtime_files "")
    foreach(_runtime_target IN LISTS _runtime_targets)
        if(TARGET ${_runtime_target})
            list(APPEND _runtime_files "$<TARGET_FILE:${_runtime_target}>")
        endif()
    endforeach()
    add_custom_command(TARGET ${target_name} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${_runtime_files}
            ${FIREREDVAD_CUDA_RUNTIME_FILES}
            $<TARGET_FILE_DIR:${target_name}>
        COMMAND_EXPAND_LISTS
    )
endfunction()

if(WIN32 AND FIREREDVAD_CUDA_RUNTIME_FILES)
    install(FILES ${FIREREDVAD_CUDA_RUNTIME_FILES} DESTINATION bin)
endif()

# ============================================================================
# Model Files
# ============================================================================

# Install model file with the library (optional)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.models/gguf/firered-vad-fp32.gguf")
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/.models/gguf/firered-vad-fp32.gguf"
            DESTINATION share/fireredvad/models/gguf)
    
    # Copy to build directory for testing
    file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/.models/gguf/firered-vad-fp32.gguf"
         DESTINATION "${CMAKE_BINARY_DIR}/models/gguf")
    
    message(STATUS "FireRed-VAD FP32 model found")
elseif(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    message(WARNING "FireRed-VAD FP32 model not found")
    message(WARNING "  Download from: https://huggingface.co/Strg-Alt-Entf-0x00/FireRedVAD-GGUF")
endif()

# ============================================================================
# Installation
# ============================================================================

install(TARGETS fireredvad
    EXPORT fireredvad-targets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
)

include(CMakePackageConfigHelpers)
configure_package_config_file(
    cmake/fireredvad-config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/fireredvad-config.cmake"
    INSTALL_DESTINATION lib/cmake/fireredvad
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/fireredvad-config-version.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)
install(EXPORT fireredvad-targets
    FILE fireredvad-targets.cmake
    NAMESPACE fireredvad::
    DESTINATION lib/cmake/fireredvad
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/fireredvad-config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/fireredvad-config-version.cmake"
    DESTINATION lib/cmake/fireredvad
)

install(DIRECTORY include/
    DESTINATION include
    FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp"
)

install(FILES
    README.md
    CHANGELOG.md
    DESTINATION share/doc/fireredvad
)
install(FILES
    LICENSE
    THIRD_PARTY_NOTICES.md
    DESTINATION share/licenses/fireredvad
)

if(DEFINED ggml_SOURCE_DIR AND EXISTS "${ggml_SOURCE_DIR}/LICENSE")
    install(FILES "${ggml_SOURCE_DIR}/LICENSE"
        DESTINATION share/licenses/fireredvad/GGML
    )
endif()

# ============================================================================
# Examples (Optional)
# ============================================================================

if(fireredvad_BUILD_EXAMPLES)
    add_executable(fireredvad-basic
        examples/fireredvad_basic/main.cpp)
    target_link_libraries(fireredvad-basic PRIVATE fireredvad::vad)
    target_compile_features(fireredvad-basic PRIVATE cxx_std_20)
    install(TARGETS fireredvad-basic RUNTIME DESTINATION bin)

    add_executable(fireredvad-cpp-inference
        examples/fireredvad_cpp_inference/main.cpp)
    target_link_libraries(fireredvad-cpp-inference PRIVATE fireredvad::vad)
    target_compile_features(fireredvad-cpp-inference PRIVATE cxx_std_20)
    install(TARGETS fireredvad-cpp-inference RUNTIME DESTINATION bin)

    add_executable(fireredvad-wav-inference
        examples/fireredvad_wav_inference/main.cpp)
    target_link_libraries(fireredvad-wav-inference PRIVATE fireredvad::vad)
    target_compile_features(fireredvad-wav-inference PRIVATE cxx_std_20)
    install(TARGETS fireredvad-wav-inference RUNTIME DESTINATION bin)

    add_executable(fireredvad-wasapi-microphone
        examples/fireredvad_wasapi_microphone/main.cpp)
    target_link_libraries(fireredvad-wasapi-microphone PRIVATE fireredvad::vad)
    target_compile_features(fireredvad-wasapi-microphone PRIVATE cxx_std_20)
    install(TARGETS fireredvad-wasapi-microphone RUNTIME DESTINATION bin)

    foreach(_fireredvad_example IN ITEMS
        fireredvad-basic
        fireredvad-cpp-inference
        fireredvad-wav-inference
        fireredvad-wasapi-microphone)
        if(MSVC)
            target_compile_options(${_fireredvad_example} PRIVATE /W4)
        else()
            target_compile_options(${_fireredvad_example} PRIVATE -Wall -Wextra)
        endif()
    endforeach()
endif()

if(fireredvad_BUILD_CONVERTER)
    add_executable(fireredvad-convert tools/fireredvad-convert.cpp)
    target_link_libraries(fireredvad-convert PRIVATE fireredvad::vad)
    target_compile_features(fireredvad-convert PRIVATE cxx_std_20)
    fireredvad_copy_windows_runtime(fireredvad-convert)
    install(TARGETS fireredvad-convert RUNTIME DESTINATION bin)
endif()

if(fireredvad_BUILD_BENCHMARK_TOOLS)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.tools-py/firered-vad-corpus-runner.cpp")
        message(FATAL_ERROR
            "Developer benchmark tools are not included in public source/package distributions.")
    endif()
    add_executable(fireredvad-corpus-runner EXCLUDE_FROM_ALL
        .tools-py/firered-vad-corpus-runner.cpp)
    target_link_libraries(fireredvad-corpus-runner PRIVATE fireredvad::vad)
    target_compile_features(fireredvad-corpus-runner PRIVATE cxx_std_20)
    target_include_directories(fireredvad-corpus-runner PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(fireredvad-converter-test tests/test_converter.cpp)
    target_link_libraries(fireredvad-converter-test PRIVATE fireredvad::vad)
    target_compile_features(fireredvad-converter-test PRIVATE cxx_std_20)
    fireredvad_copy_windows_runtime(fireredvad-converter-test)
    add_test(NAME fireredvad-converter
        COMMAND fireredvad-converter-test "${CMAKE_CURRENT_BINARY_DIR}/converter-test")

    set(FIRERED_SOURCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.models/py")
    set(FIRERED_REFERENCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.models/gguf")
    set(FIRERED_SOURCE_MODELS_AVAILABLE TRUE)
    foreach(mode IN ITEMS vad stream-vad aed)
        if(NOT EXISTS "${FIRERED_SOURCE_ROOT}/${mode}/model.pth.tar" OR
           NOT EXISTS "${FIRERED_SOURCE_ROOT}/${mode}/cmvn.ark")
            set(FIRERED_SOURCE_MODELS_AVAILABLE FALSE)
        endif()
    endforeach()
    foreach(name IN ITEMS
        firered-vad firered-stream-vad firered-aed)
        foreach(profile IN ITEMS fp32 bf16 int16 int8 int8-ch)
            if(NOT EXISTS "${FIRERED_REFERENCE_ROOT}/${name}-${profile}.gguf")
                set(FIRERED_SOURCE_MODELS_AVAILABLE FALSE)
            endif()
        endforeach()
    endforeach()
    if(FIRERED_SOURCE_MODELS_AVAILABLE)
        add_executable(fireredvad-original-checkpoint-test
            tests/test_original_checkpoint.cpp)
        target_link_libraries(
            fireredvad-original-checkpoint-test PRIVATE fireredvad::vad)
        target_compile_features(
            fireredvad-original-checkpoint-test PRIVATE cxx_std_20)
        fireredvad_copy_windows_runtime(fireredvad-original-checkpoint-test)
        add_test(NAME fireredvad-original-checkpoint
            COMMAND fireredvad-original-checkpoint-test
                "${FIRERED_SOURCE_ROOT}"
                "${FIRERED_REFERENCE_ROOT}"
                "${CMAKE_CURRENT_BINARY_DIR}/original-checkpoint-test")
    endif()
endif()

# ============================================================================
# ============================================================================
# Configuration Summary
# ============================================================================

message(STATUS "")
message(STATUS "========================================")
message(STATUS "FireRed VAD Configuration")
message(STATUS "========================================")
message(STATUS "Version:        ${PROJECT_VERSION}")
message(STATUS "Build Type:     ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ Standard:   C++${CMAKE_CXX_STANDARD}")
if(MSVC)
    message(STATUS "Compiler:       MSVC ${MSVC_VERSION}")
else()
    message(STATUS "Compiler:       ${CMAKE_CXX_COMPILER_ID}")
endif()
message(STATUS "Shared Library: ${fireredvad_BUILD_SHARED}")
message(STATUS "CUDA Support:   ${fireredvad_USE_CUDA}")
message(STATUS "Build Examples: ${fireredvad_BUILD_EXAMPLES}")
message(STATUS "========================================")
message(STATUS "")

# ============================================================================
# Release Packaging
# ============================================================================

set(CPACK_GENERATOR "ZIP")
set(CPACK_PACKAGE_NAME "fireredvad")
set(CPACK_PACKAGE_VENDOR "Strg-Alt-Entf-0x00")
set(CPACK_PACKAGE_CONTACT "https://github.com/Strg-Alt-Entf-0x00/fireredvad-gguf")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "FireRedVAD C++ GGUF inference library")
set(CPACK_PACKAGE_DESCRIPTION
    "Native C++ FireRedVAD inference engine, GGUF converter, headers, CMake package, examples, and third-party notices.")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_PACKAGE_INSTALL_DIRECTORY "fireredvad-${PROJECT_VERSION}")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
set(CPACK_RESOURCE_FILE_README "${CMAKE_CURRENT_SOURCE_DIR}/README.md")

include(CPack)

