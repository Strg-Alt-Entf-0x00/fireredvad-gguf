cmake_minimum_required(VERSION 3.18)
project(fireredvad_package_consumer LANGUAGES CXX)

find_package(fireredvad CONFIG REQUIRED)
add_executable(fireredvad-package-consumer main.cpp)
target_link_libraries(fireredvad-package-consumer PRIVATE fireredvad::vad)

if(WIN32)
    get_filename_component(_package_prefix "${fireredvad_DIR}/../../.." ABSOLUTE)
    file(GLOB _package_cuda_runtime "${_package_prefix}/bin/cublas64_*.dll" "${_package_prefix}/bin/cublasLt64_*.dll" "${_package_prefix}/bin/cudart64_*.dll" "${_package_prefix}/bin/nvrtc64_*.dll")
    set(_package_runtime_files
        "${_package_prefix}/bin/ggml-base.dll"
        "${_package_prefix}/bin/ggml-cpu.dll"
        "${_package_prefix}/bin/ggml.dll"
    )
    if(EXISTS "${_package_prefix}/bin/ggml-cuda.dll")
        list(APPEND _package_runtime_files "${_package_prefix}/bin/ggml-cuda.dll")
    endif()
    add_custom_command(TARGET fireredvad-package-consumer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${_package_runtime_files}
            ${_package_cuda_runtime}
            $<TARGET_FILE_DIR:fireredvad-package-consumer>
        COMMAND_EXPAND_LISTS
    )
endif()
