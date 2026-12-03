include(FetchContent)
set(BUILD_SHARED_LIBS OFF)
set(GGML_NATIVE OFF CACHE BOOL "Tune CPU code for the build host")
set(GGML_CUDA ${SLAVE_ENABLE_CUDA} CACHE BOOL "" FORCE)
set(GGML_CUDA_GRAPHS ON CACHE BOOL "" FORCE)
set(GGML_CUDA_NCCL OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(slave_kernels
    URL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/d81235049384534c167caea52b85a694f6103d14
    URL_HASH SHA256=6b58785f0a82898f4c3442417ff962e2d4b231b1bee5d033902ad90b27901e14
    SOURCE_SUBDIR ggml)
FetchContent_MakeAvailable(slave_kernels)
configure_file("${slave_kernels_SOURCE_DIR}/LICENSE" "${CMAKE_CURRENT_BINARY_DIR}/LICENSE.ggml.txt" COPYONLY)
if(MINGW)
    include(CheckCXXSymbolExists)
    check_cxx_symbol_exists(THREAD_POWER_THROTTLING_CURRENT_VERSION "windows.h" SLAVE_MINGW_THREAD_POWER)
    if(NOT SLAVE_MINGW_THREAD_POWER)
        # Older MinGW SDKs expose only the ABI-identical process throttling fields.
        target_compile_definitions(ggml-cpu PRIVATE
            THREAD_POWER_THROTTLING_STATE=PROCESS_POWER_THROTTLING_STATE
            THREAD_POWER_THROTTLING_CURRENT_VERSION=PROCESS_POWER_THROTTLING_CURRENT_VERSION
            THREAD_POWER_THROTTLING_EXECUTION_SPEED=PROCESS_POWER_THROTTLING_EXECUTION_SPEED)
    endif()
endif()
if(SLAVE_ENABLE_CUDA)
    include(cmake/expert-cuda.cmake)
endif()
target_link_libraries(slave_inference PRIVATE ggml ggml-base ggml-cpu)
target_link_libraries(slave-cli PRIVATE slave_inference ggml-base)
target_include_directories(slave_inference PRIVATE "${slave_kernels_SOURCE_DIR}/src")
target_sources(slave_inference PRIVATE
    "${slave_kernels_SOURCE_DIR}/src/unicode.cpp" "${slave_kernels_SOURCE_DIR}/src/unicode-data.cpp")
