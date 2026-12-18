add_executable(fireredvad-converter-test test_converter.cpp)
target_link_libraries(fireredvad-converter-test PRIVATE fireredvad::vad)
target_compile_features(fireredvad-converter-test PRIVATE cxx_std_20)
fireredvad_copy_windows_runtime(fireredvad-converter-test)
add_test(NAME fireredvad-converter
    COMMAND fireredvad-converter-test "${CMAKE_CURRENT_BINARY_DIR}/converter-test")

set(FIRERED_SOURCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.models/py")
set(FIRERED_REFERENCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.models/gguf")
set(FIRERED_SOURCE_MODELS_AVAILABLE TRUE)
foreach(mode IN ITEMS vad stream-vad aed)
    if(NOT EXISTS "${FIRERED_SOURCE_ROOT}/${mode}/model.pth.tar" OR
       NOT EXISTS "${FIRERED_SOURCE_ROOT}/${mode}/cmvn.ark")
        set(FIRERED_SOURCE_MODELS_AVAILABLE FALSE)
    endif()
endforeach()
foreach(name IN ITEMS firered-vad firered-stream-vad firered-aed)
    foreach(profile IN ITEMS fp32 bf16 int16 int8 int8-ch)
        if(NOT EXISTS "${FIRERED_REFERENCE_ROOT}/${name}-${profile}.gguf")
            set(FIRERED_SOURCE_MODELS_AVAILABLE FALSE)
        endif()
    endforeach()
endforeach()
if(FIRERED_SOURCE_MODELS_AVAILABLE)
    add_executable(fireredvad-original-checkpoint-test test_original_checkpoint.cpp)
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
