cmake_minimum_required(VERSION 3.18)

add_executable(fireredvad-benchmark EXCLUDE_FROM_ALL benchmark_fireredvad.cpp)
target_link_libraries(fireredvad-benchmark PRIVATE fireredvad::vad)
target_compile_features(fireredvad-benchmark PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(fireredvad-benchmark PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(fireredvad-benchmark PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

if(MSVC)
    add_custom_command(TARGET fireredvad-benchmark POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_RUNTIME_DLLS:fireredvad-benchmark>
            $<TARGET_FILE_DIR:fireredvad-benchmark>
        COMMAND_EXPAND_LISTS
        VERBATIM
    )
endif()
