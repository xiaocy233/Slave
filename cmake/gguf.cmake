include(FetchContent)
if(QWENEDGE_ENABLE_METAL)
    # GGML provides Objective-C .m sources alongside our Objective-C++ .mm files.
    # Register both languages even when the embedding project already enabled C.
    enable_language(OBJC OBJCXX)
endif()
set(BUILD_SHARED_LIBS OFF)
if(QWENEDGE_ENABLE_METAL)
    set(GGML_NATIVE ON CACHE BOOL "Tune CPU code for the build host" FORCE)
else()
    set(GGML_NATIVE OFF CACHE BOOL "Tune CPU code for the build host")
endif()
set(GGML_CUDA ${QWENEDGE_ENABLE_CUDA} CACHE BOOL "" FORCE)
set(GGML_METAL ${QWENEDGE_ENABLE_METAL} CACHE BOOL "" FORCE)
if(QWENEDGE_ENABLE_METAL)
    set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)
endif()
set(GGML_CUDA_GRAPHS ON CACHE BOOL "" FORCE)
set(GGML_CUDA_NCCL OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(qwenedge_kernels
    URL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/d81235049384534c167caea52b85a694f6103d14
    URL_HASH SHA256=6b58785f0a82898f4c3442417ff962e2d4b231b1bee5d033902ad90b27901e14
    SOURCE_SUBDIR ggml)
FetchContent_MakeAvailable(qwenedge_kernels)
get_target_property(ggml_base_sources ggml-base SOURCES)
list(REMOVE_ITEM ggml_base_sources ggml-backend.cpp)
list(APPEND ggml_base_sources "${PROJECT_SOURCE_DIR}/src/graph/measure_backend.cpp")
set_property(TARGET ggml-base PROPERTY SOURCES "${ggml_base_sources}")
configure_file("${qwenedge_kernels_SOURCE_DIR}/LICENSE" "${CMAKE_CURRENT_BINARY_DIR}/LICENSE.ggml.txt" COPYONLY)
if(MINGW)
    include(CheckCXXSymbolExists)
    check_cxx_symbol_exists(THREAD_POWER_THROTTLING_CURRENT_VERSION "windows.h" QWENEDGE_MINGW_THREAD_POWER)
    if(NOT QWENEDGE_MINGW_THREAD_POWER)
        # Older MinGW SDKs expose only the ABI-identical process throttling fields.
        target_compile_definitions(ggml-cpu PRIVATE
            THREAD_POWER_THROTTLING_STATE=PROCESS_POWER_THROTTLING_STATE
            THREAD_POWER_THROTTLING_CURRENT_VERSION=PROCESS_POWER_THROTTLING_CURRENT_VERSION
            THREAD_POWER_THROTTLING_EXECUTION_SPEED=PROCESS_POWER_THROTTLING_EXECUTION_SPEED)
    endif()
endif()
target_link_libraries(qwenedge_inference PRIVATE ggml ggml-base ggml-cpu)
target_include_directories(qwenedge_inference PRIVATE "${qwenedge_kernels_SOURCE_DIR}/src" "${qwenedge_kernels_SOURCE_DIR}/vendor")
target_sources(qwenedge_inference PRIVATE
    "${qwenedge_kernels_SOURCE_DIR}/src/unicode.cpp" "${qwenedge_kernels_SOURCE_DIR}/src/unicode-data.cpp")
