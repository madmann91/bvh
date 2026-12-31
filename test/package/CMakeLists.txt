cmake_minimum_required(VERSION 3.21)
project(bvh_consumer LANGUAGES CXX)

find_package(bvh CONFIG REQUIRED)
add_executable(consumer ../simple_example.cpp)
target_link_libraries(consumer PRIVATE bvh::v2::bvh)
set_target_properties(consumer PROPERTIES CXX_STANDARD 20)
