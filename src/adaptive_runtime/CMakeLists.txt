cmake_minimum_required(VERSION 3.16)

project(sevente_adaptive_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(adaptive_runtime STATIC

    src/adaptive_runtime/hardware_profiler.cpp

    src/adaptive_runtime/adaptive_config.cpp

    src/adaptive_runtime/memory_planner.cpp

    src/adaptive_runtime/pcie_scheduler.cpp

    src/adaptive_runtime/checkpoint_manager.cpp

    src/adaptive_runtime/adaptive_runtime.cpp
)

target_include_directories(
    adaptive_runtime
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_options(
    adaptive_runtime
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)