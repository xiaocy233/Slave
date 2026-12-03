cmake_minimum_required(VERSION 3.25)
project(slave VERSION 0.1.0 LANGUAGES CXX)

option(SLAVE_ENABLE_CUDA "Build the NVIDIA inference backend" ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)

if(SLAVE_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 120-real)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

add_library(slave_inference STATIC
    src/runtime/api.cpp
    src/runtime/generate.cpp
    src/model/model.cpp
    src/model/architecture.cpp
    src/graph/graph.cpp
    src/graph/qwen4.cpp
    src/model/vocab.cpp)
target_include_directories(slave_inference PUBLIC include PRIVATE src)
target_link_libraries(slave_inference PRIVATE Threads::Threads)

add_executable(slave-cli cli/main.cpp cli/command.cpp)
target_include_directories(slave-cli PRIVATE src)
if(MINGW)
    target_link_options(slave-cli PRIVATE -municode)
endif()
include(cmake/gguf.cmake)
