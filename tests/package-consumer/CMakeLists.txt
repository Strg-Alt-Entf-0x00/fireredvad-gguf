cmake_minimum_required(VERSION 3.18)
project(firered_vad_package_consumer LANGUAGES CXX)

find_package(firered-vad CONFIG REQUIRED)
add_executable(package-consumer main.cpp)
target_link_libraries(package-consumer PRIVATE FireRed::vad)
