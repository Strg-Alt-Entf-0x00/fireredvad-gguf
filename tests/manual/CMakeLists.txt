add_executable(
    fireredvad-manual-wasapi-microphone
    wasapi_microphone/main.cpp
)
target_link_libraries(
    fireredvad-manual-wasapi-microphone
    PRIVATE fireredvad::vad wasapi
)
target_compile_features(fireredvad-manual-wasapi-microphone PRIVATE cxx_std_20)
fireredvad_copy_windows_runtime(fireredvad-manual-wasapi-microphone)
if(MSVC)
    target_compile_options(
        fireredvad-manual-wasapi-microphone
        PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(
        fireredvad-manual-wasapi-microphone
        PRIVATE -Wall -Wextra -Wpedantic)
endif()
