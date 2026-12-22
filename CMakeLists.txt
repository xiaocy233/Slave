cmake_minimum_required(VERSION 3.25)
if(CMAKE_HOST_APPLE AND (NOT CMAKE_SYSTEM_NAME OR CMAKE_SYSTEM_NAME STREQUAL "Darwin"))
    set(CMAKE_OSX_SYSROOT macosx CACHE STRING "Apple SDK")
    set(CMAKE_OSX_DEPLOYMENT_TARGET 26.0 CACHE STRING "Minimum macOS version")
endif()
project(QwenEdge VERSION 0.1.0 LANGUAGES CXX)

if(APPLE)
    set(cuda_default OFF)
else()
    set(cuda_default ON)
endif()
option(QWENEDGE_ENABLE_CUDA "Build the NVIDIA inference backend" ${cuda_default})
option(QWENEDGE_ENABLE_METAL "Build the Apple silicon Metal inference backend" ${APPLE})
if(QWENEDGE_ENABLE_METAL AND (NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" OR QWENEDGE_ENABLE_CUDA))
    message(FATAL_ERROR "The Metal backend requires macOS and a build without CUDA")
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
endif()
find_package(Threads REQUIRED)

if(QWENEDGE_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 120a-real)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

add_library(qwenedge_inference STATIC
    src/backend/devices.cpp
    src/runtime/api.cpp
    src/runtime/session_setup.cpp
    src/runtime/placement.cpp
    src/runtime/workspace.cpp
    src/runtime/generate.cpp
    src/runtime/prefill.cpp
    src/runtime/decode.cpp
    src/runtime/tree_decode.cpp
    src/runtime/tune.cpp
    src/model/model.cpp
    src/model/architecture.cpp
    src/model/chat_tools.cpp
    src/model/vocab.cpp
    src/offload/autotune.cpp
    src/offload/kv_ssd.cpp
    src/offload/kv/archive.cpp
    src/offload/kv/layer.cpp
    src/offload/kv/gather.cpp
    src/graph/memory.cpp
    src/graph/plan.cpp
    src/graph/runner.cpp
    src/graph/execute.cpp
    src/graph/projection.cpp
    src/graph/attention.cpp
    src/graph/recurrent.cpp
    src/graph/ffn.cpp
    src/graph/hybrid.cpp
    src/graph/mtp.cpp
    src/graph/ple.cpp
    src/graph/qsa.cpp
    src/graph/qwen4.cpp
    src/graph/dflash_ops.cpp
    src/graph/dflash.cpp
    src/graph/dflash_acceptance.cpp
    src/graph/dflash_lookup.cpp)
target_include_directories(qwenedge_inference PUBLIC include PRIVATE src)
target_link_libraries(qwenedge_inference PRIVATE Threads::Threads)

add_library(QwenEdge::inference ALIAS qwenedge_inference)
include(cmake/gguf.cmake)
if(QWENEDGE_ENABLE_CUDA)
    target_sources(qwenedge_inference PRIVATE src/offload/cuda_kv_plan.cpp)
    include(cmake/expert-cuda.cmake)
endif()
if(QWENEDGE_ENABLE_METAL)
    include(cmake/metal.cmake)
    target_compile_definitions(qwenedge_inference PRIVATE QWENEDGE_HAS_METAL=1)
    target_link_libraries(qwenedge_inference PRIVATE ggml-metal)
endif()

# Compile the shared parser once. ggml's headers are private to the command
# implementation. Consumers of the inference library only need the C header.
add_library(qwenedge_commands OBJECT cli/command.cpp)
target_include_directories(qwenedge_commands PRIVATE src include)
target_link_libraries(qwenedge_commands PRIVATE ggml-base)
add_executable(qwenedge-cli cli/main.cpp)
target_compile_definitions(qwenedge-cli PRIVATE QWENEDGE_VERSION="${PROJECT_VERSION}")
add_executable(qwenedge-autotune tools/autotune_main.cpp)
foreach(tool IN ITEMS qwenedge-cli qwenedge-autotune)
    target_include_directories(${tool} PRIVATE cli)
    target_link_libraries(${tool} PRIVATE qwenedge_commands QwenEdge::inference)
    if(MINGW)
        target_link_options(${tool} PRIVATE -municode)
    endif()
endforeach()
