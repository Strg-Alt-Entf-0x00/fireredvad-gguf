cmake_minimum_required(VERSION 3.18)
project(firered-vad VERSION 1.1.0 LANGUAGES CXX)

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
option(firered_vad_BUILD_EXAMPLES "Build FireRed VAD examples" ON)
option(firered_vad_USE_CUDA "Enable CUDA support" OFF)
option(firered_vad_BUILD_SHARED "Build shared library" OFF)
option(firered_vad_BUILD_CONVERTER "Build the native GGUF converter API and CLI" ON)

if(firered_vad_USE_CUDA)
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
        GIT_TAG v1.2.0
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(ggml)
endif()

# ============================================================================
# Library Sources
# ============================================================================

set(firered_vad_SOURCES
    src/firered_vad.cpp
    src/firered_fbank.cpp
    src/firered_postprocess.cpp
    src/converter/firered_vad_converter.cpp
)

set(firered_vad_HEADERS
    include/firered-vad/firered_vad.h
    src/firered_fbank.h
)

# ============================================================================
# Library Target
# ============================================================================

if(firered_vad_BUILD_SHARED)
    add_library(firered-vad SHARED ${firered_vad_SOURCES} ${firered_vad_HEADERS})
else()
    add_library(firered-vad STATIC ${firered_vad_SOURCES} ${firered_vad_HEADERS})
endif()

# Alias for consistency
add_library(FireRed::vad ALIAS firered-vad)
set_target_properties(firered-vad PROPERTIES EXPORT_NAME vad)

# ============================================================================
# Include Directories
# ============================================================================

target_include_directories(firered-vad
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# ============================================================================
# Link Libraries
# ============================================================================

target_link_libraries(firered-vad
    PUBLIC
        $<BUILD_INTERFACE:ggml>
    PRIVATE
        $<$<BOOL:${firered_vad_USE_CUDA}>:ggml-cuda>
)

# ============================================================================
# Compiler Settings
# ============================================================================

target_compile_features(firered-vad PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(firered-vad PRIVATE
        /W4
        /WX-        # Don't treat warnings as errors (for now)
        /permissive-
        /Zc:__cplusplus
        /utf-8
    )
    
    # Suppress specific warnings
    target_compile_definitions(firered-vad PRIVATE
        _CRT_SECURE_NO_WARNINGS
        _SILENCE_ALL_CXX17_DEPRECATION_WARNINGS
    )
else()
    target_compile_options(firered-vad PRIVATE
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

if(WIN32 AND TARGET ggml-base AND TARGET ggml-cpu)
    target_compile_definitions(firered-vad PRIVATE
        WIN32_LEAN_AND_MEAN
        NOMINMAX
    )
endif()

# ============================================================================
# Model Files
# ============================================================================

# Install model file with the library (optional)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.models/gguf/firered-vad-fp32.gguf")
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/.models/gguf/firered-vad-fp32.gguf"
            DESTINATION share/firered-vad/models/gguf)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/LICENSES/Apache-2.0.txt"
            DESTINATION share/licenses/firered-vad)
    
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

install(TARGETS firered-vad
    EXPORT firered-vad-targets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
)

include(CMakePackageConfigHelpers)
configure_package_config_file(
    cmake/firered-vad-config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/firered-vad-config.cmake"
    INSTALL_DESTINATION lib/cmake/firered-vad
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/firered-vad-config-version.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)
install(EXPORT firered-vad-targets
    FILE firered-vad-targets.cmake
    NAMESPACE FireRed::
    DESTINATION lib/cmake/firered-vad
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/firered-vad-config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/firered-vad-config-version.cmake"
    DESTINATION lib/cmake/firered-vad
)

install(DIRECTORY include/
    DESTINATION include
    FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp"
)

install(FILES
    README.md
    CHANGELOG.md
    LICENSE
    THIRD_PARTY_NOTICES.md
    docs/converter-interchange.md
    DESTINATION share/doc/firered-vad
)

if(DEFINED ggml_SOURCE_DIR AND EXISTS "${ggml_SOURCE_DIR}/LICENSE")
    install(FILES "${ggml_SOURCE_DIR}/LICENSE"
        DESTINATION share/licenses/firered-vad/GGML
    )
endif()

# ============================================================================
# Examples (Optional)
# ============================================================================

if(firered_vad_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(firered_vad_BUILD_CONVERTER)
    add_executable(fireredvad-convert tools/fireredvad-convert.cpp)
    target_link_libraries(fireredvad-convert PRIVATE FireRed::vad)
    target_compile_features(fireredvad-convert PRIVATE cxx_std_20)
    if(WIN32 AND TARGET ggml-base AND TARGET ggml-cpu)
        add_custom_command(TARGET fireredvad-convert POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:ggml-base> $<TARGET_FILE:ggml-cpu> $<TARGET_FILE:ggml>
                $<TARGET_FILE_DIR:fireredvad-convert>
            COMMAND_EXPAND_LISTS
        )
    endif()
    install(TARGETS fireredvad-convert RUNTIME DESTINATION bin)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(firered-vad-converter-test tests/test_converter.cpp)
    target_link_libraries(firered-vad-converter-test PRIVATE FireRed::vad)
    target_compile_features(firered-vad-converter-test PRIVATE cxx_std_20)
    if(WIN32)
        add_custom_command(TARGET firered-vad-converter-test POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:ggml-base> $<TARGET_FILE:ggml-cpu> $<TARGET_FILE:ggml>
                $<TARGET_FILE_DIR:firered-vad-converter-test>
            COMMAND_EXPAND_LISTS
        )
    endif()
    add_test(NAME firered-vad-converter
        COMMAND firered-vad-converter-test "${CMAKE_CURRENT_BINARY_DIR}/converter-test")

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
        foreach(profile IN ITEMS fp32 int16 int8 int8-ch)
            if(NOT EXISTS "${FIRERED_REFERENCE_ROOT}/${name}-${profile}.gguf")
                set(FIRERED_SOURCE_MODELS_AVAILABLE FALSE)
            endif()
        endforeach()
    endforeach()
    if(FIRERED_SOURCE_MODELS_AVAILABLE)
        add_executable(firered-vad-original-checkpoint-test
            tests/test_original_checkpoint.cpp)
        target_link_libraries(
            firered-vad-original-checkpoint-test PRIVATE FireRed::vad)
        target_compile_features(
            firered-vad-original-checkpoint-test PRIVATE cxx_std_20)
        if(WIN32)
            add_custom_command(TARGET firered-vad-original-checkpoint-test POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:ggml-base> $<TARGET_FILE:ggml-cpu> $<TARGET_FILE:ggml>
                    $<TARGET_FILE_DIR:firered-vad-original-checkpoint-test>
                COMMAND_EXPAND_LISTS
            )
        endif()
        add_test(NAME firered-vad-original-checkpoint
            COMMAND firered-vad-original-checkpoint-test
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
message(STATUS "Shared Library: ${firered_vad_BUILD_SHARED}")
message(STATUS "CUDA Support:   ${firered_vad_USE_CUDA}")
message(STATUS "Build Examples: ${firered_vad_BUILD_EXAMPLES}")
message(STATUS "========================================")
message(STATUS "")

