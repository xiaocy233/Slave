# The pinned GGML API exposes custom CPU nodes. Add the corresponding CUDA
# dispatch to the build copy; the dependency checkout stays read-only.
get_target_property(backend_dir ggml-cuda SOURCE_DIR)
get_target_property(backend_sources ggml-cuda SOURCES)
set(original "${backend_dir}/ggml-cuda.cu")
file(READ "${original}" code)
set(compute "static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {")
set(support "static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {")
foreach(signature IN ITEMS "${compute}" "${support}")
    string(FIND "${code}" "${signature}" found)
    if(found EQUAL -1)
        message(FATAL_ERROR "The CUDA operator ABI differs from the pinned revision")
    endif()
endforeach()
string(REPLACE "${compute}" "${compute}\n    if (qwenedge_cuda_q8_product(dst)) { auto *w = dst->src[0]; ggml_cuda_op_mul_mat_vec_q(ctx, w, w, dst, static_cast<const char *>(w->data), nullptr, static_cast<const char *>(dst->src[1]->data), static_cast<float *>(dst->data), 0, w->ne[1], dst->ne[1], w->ne[0], ctx.stream()); return true; }\n    if (qwenedge_cuda_handles(dst)) { auto op = qwenedge_cuda_op(dst); void *prev_cublas = g_qwenedge_active_cublas; void *prev_pool = g_qwenedge_active_pool; g_qwenedge_active_cublas = ctx.cublas_handle(); g_qwenedge_active_pool = &ctx.pool(); op.launch(dst, ctx.stream(), op.context); g_qwenedge_active_cublas = prev_cublas; g_qwenedge_active_pool = prev_pool; return true; }" code "${code}")
string(REPLACE "${support}" "${support}\n    if (qwenedge_cuda_handles(op)) return true;" code "${code}")
# Strip cudaHostRegister/cudaHostUnregister from ggml-cuda to guarantee zero file-backed mmap registration on Linux.
string(REPLACE "cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly)" "cudaErrorNotSupported" code "${code}")
string(REPLACE "cudaHostUnregister(buffer)" "cudaSuccess" code "${code}")
include("${CMAKE_CURRENT_LIST_DIR}/graph-capture.cmake")
string(APPEND code "\n#include \"backend/cuda/linear/prefill_blas.cuh\"\n")
set(adapted "${CMAKE_CURRENT_BINARY_DIR}/qwenedge-ggml-cuda.cu")
file(CONFIGURE OUTPUT "${adapted}" CONTENT "#include \"backend/cuda/dispatch.hpp\"\nstatic thread_local void *g_qwenedge_active_cublas = nullptr;\nstatic thread_local void *g_qwenedge_active_pool = nullptr;\n${code}" @ONLY)
list(FILTER backend_sources EXCLUDE REGEX "(^|/)ggml-cuda[.]cu$")
list(APPEND backend_sources "${adapted}")
set_property(TARGET ggml-cuda PROPERTY SOURCES "${backend_sources}")
target_include_directories(ggml-cuda PRIVATE "${PROJECT_SOURCE_DIR}/src" "${backend_dir}")
target_sources(qwenedge_inference PRIVATE
    src/backend/cpu/cpu_pool.cpp
    src/offload/experts.cu
    src/offload/kv/mailbox.cpp
    src/offload/kv_ssd_cuda.cu
    src/backend/cpu/packed_experts.cpp
    src/backend/cuda/kernel_selection.cpp
    src/backend/cuda/linear/dense.cu
    src/backend/cuda/gdn_conv.cu
    src/backend/cuda/gdn_prefill.cu
    src/backend/cuda/gdn_prefill_kernel.cu
    src/backend/cuda/prefill_ops.cu
    src/backend/cuda/moe/router.cu
    src/backend/cuda/moe/iq_moe.cu
    src/backend/cuda/moe/gpu_moe.cpp
    src/backend/cuda/draft_top.cu
    src/backend/cuda/tree.cu
    src/backend/cuda/dflash.cu
    src/backend/cuda/sampling.cu
    src/backend/cuda/round.cu)
set_property(SOURCE src/backend/cuda/dflash.cu src/backend/cuda/sampling.cu APPEND PROPERTY COMPILE_OPTIONS --fmad=false)
set_property(SOURCE
    src/backend/cuda/gdn_conv.cu
    src/backend/cuda/gdn_prefill_kernel.cu
    src/backend/cuda/draft_top.cu
    src/backend/cuda/prefill_ops.cu
    src/backend/cuda/round.cu
    src/backend/cuda/moe/router.cu
    src/backend/cuda/moe/iq_moe.cu
    APPEND PROPERTY COMPILE_OPTIONS --use_fast_math)
configure_file("${PROJECT_SOURCE_DIR}/cmake/LICENSE.strata.txt" "${CMAKE_CURRENT_BINARY_DIR}/LICENSE.strata.txt" COPYONLY)
configure_file("${PROJECT_SOURCE_DIR}/cmake/LICENSE.basalt.txt" "${CMAKE_CURRENT_BINARY_DIR}/LICENSE.basalt.txt" COPYONLY)
configure_file("${PROJECT_SOURCE_DIR}/cmake/LICENSE.gdn-dependencies.txt" "${CMAKE_CURRENT_BINARY_DIR}/LICENSE.gdn-dependencies.txt" COPYONLY)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
    get_target_property(expert_cpu_flags ggml-cpu COMPILE_OPTIONS)
    list(FILTER expert_cpu_flags INCLUDE REGEX "^(-march=native|-mavx2|-mfma|/arch:AVX2|/arch:AVX512)$")
    set_property(SOURCE src/backend/cpu/packed_experts.cpp APPEND PROPERTY COMPILE_OPTIONS ${expert_cpu_flags})
endif()
target_link_libraries(qwenedge_inference PRIVATE CUDA::cudart CUDA::cublas ggml-cuda)
target_compile_definitions(qwenedge_inference PRIVATE QWENEDGE_HAS_CUDA=1)
target_include_directories(qwenedge_inference PRIVATE "${backend_dir}" "${backend_dir}/..")
set_target_properties(qwenedge_inference PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
