if(BUILD_TESTING)
    add_subdirectory(unit)
endif()

if(fireredvad_BUILD_WASAPI_MANUAL_TEST)
    add_subdirectory(manual)
endif()
