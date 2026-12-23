# Add QwenEdge operations to the existing command encoder, retaining GGML's
# resource hazard tracking. Adapt only the build tree of the pinned backend.
get_target_property(metal_dir ggml-metal SOURCE_DIR)
get_target_property(metal_sources ggml-metal SOURCES)
set(metal_ext "${PROJECT_SOURCE_DIR}/src/backend/metal")
foreach(kernel IN ITEMS qsa moe verify)
    set(source_path "${metal_ext}/ssd_${kernel}.metal")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_path}")
    file(READ "${source_path}" kernel_source)
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/qwenedge-ssd-${kernel}.h"
         CONTENT "static const char qwenedge_ssd_${kernel}[] = R\"MSL(${kernel_source})MSL\";" @ONLY)
endforeach()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${metal_ext}/round.metal")
file(READ "${metal_ext}/round.metal" shader)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${metal_ext}/gdn_step.metal")
file(READ "${metal_ext}/gdn_step.metal" gdn_step)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${metal_ext}/ssd_linear.metal")
file(READ "${metal_ext}/ssd_linear.metal" ssd_linear)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/qwenedge-ssd-linear.h"
     CONTENT "static const char qwenedge_ssd_linear[] = R\"MSL(#include <metal_stdlib>\nusing namespace metal;\n${gdn_step}\n${ssd_linear})MSL\";" @ONLY)
string(REPLACE "#include \"gdn_step.metal\"" "${gdn_step}" shader "${shader}")
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/qwenedge-tree-forward.h"
     CONTENT "static const char qwenedge_tree_forward[] = R\"MSL(#include <metal_stdlib>\nusing namespace metal;\n#define SM_SSD_TREE_FORWARD\n${gdn_step})MSL\";" @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${metal_ext}/dflash.metal")
file(READ "${metal_ext}/dflash.metal" dflash_shader)
set(tree_shader "#include <metal_stdlib>\nusing namespace metal;\n")
foreach(tree_part IN ITEMS graph/dflash_tree_abi.h backend/metal/dflash_tree.metal)
    set(tree_path "${PROJECT_SOURCE_DIR}/src/${tree_part}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${tree_path}")
    file(READ "${tree_path}" tree_part_source)
    string(REGEX REPLACE "#pragma once|#include \"[^\"]+\"" "" tree_part_source "${tree_part_source}")
    string(APPEND tree_shader "\n${tree_part_source}")
endforeach()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/qwenedge-dflash-tree-shader.h"
     CONTENT "static const char qwenedge_dflash_tree_shader[] = R\"MSL(${tree_shader})MSL\";" @ONLY)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/qwenedge-dflash-shader.h"
     CONTENT "static const char qwenedge_dflash_shader[] = R\"MSL(#include <metal_stdlib>\nusing namespace metal;\n${dflash_shader})MSL\";" @ONLY)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/qwenedge-metal-shader.h"
     CONTENT "static const char qwenedge_shader[] = R\"MSL(${shader})MSL\";" @ONLY)
foreach(name IN ITEMS ggml-metal-common.cpp ggml-metal-device.m ggml-metal-context.m ggml-metal-device.cpp ggml-metal-ops.cpp ggml-metal.cpp)
    file(READ "${metal_dir}/${name}" source)
    if(name STREQUAL "ggml-metal-common.cpp")
        set(m_check [=[bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            if (!ggml_mem_ranges_check_src(mrs, tensor->src[i])) {
                return false;
            }
        }
    }]=])
        set(r_check [=[bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            const bool ok = sm_src_is_inplace(tensor, i)
                ? ggml_mem_ranges_check_dst(mrs, tensor->src[i])
                : ggml_mem_ranges_check_src(mrs, tensor->src[i]);
            if (!ok) {
                return false;
            }
        }
    }]=])
        set(m_hadd [=[            const ggml_tensor * src = node.node->src[i];
            if (src && !node.is_output(src)) {
                if (!ggml_mem_ranges_add_src(mrs, src)) {
                    return false;
                }
            }]=])
        set(r_hadd [=[            const ggml_tensor * src = node.node->src[i];
            if (src && !node.is_output(src)) {
                const bool ok = sm_src_is_inplace(node.node, i)
                    ? ggml_mem_ranges_add_dst(mrs, src)
                    : ggml_mem_ranges_add_src(mrs, src);
                if (!ok) {
                    return false;
                }
            }]=])
        set(m_hchk [=[            const ggml_tensor * src = node.node->src[i];
            if (src && !node.is_output(src)) {
                if (!ggml_mem_ranges_check_src(mrs, src)) {
                    return false;
                }
            }]=])
        set(r_hchk [=[            const ggml_tensor * src = node.node->src[i];
            if (src && !node.is_output(src)) {
                const bool ok = sm_src_is_inplace(node.node, i)
                    ? ggml_mem_ranges_check_dst(mrs, src)
                    : ggml_mem_ranges_check_src(mrs, src);
                if (!ok) {
                    return false;
                }
            }]=])
        foreach(sub IN ITEMS "${m_check}" "${m_hadd}" "${m_hchk}")
            string(FIND "${source}" "${sub}" found)
            if(found EQUAL -1)
                message(FATAL_ERROR "Pinned Metal memory-range ABI changed in ${name}")
            endif()
        endforeach()
        string(REPLACE "${m_check}" "${r_check}" source "${source}")
        string(REPLACE "${m_hadd}" "${r_hadd}" source "${source}")
        string(REPLACE "${m_hchk}" "${r_hchk}" source "${source}")
        set(marker [=[bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            ggml_mem_ranges_add_src(mrs, tensor->src[i]);
        }
    }]=])
        set(replacement [=[static inline bool sm_src_is_inplace(const ggml_tensor * op, int i) {
    if (!qwenedge_metal_handles(op)) return false;
    switch (op->op_params[6]) {
        case SM_EXPERT_BEGIN: return i == 4;
        case SM_KV_PUBLISH:
        case SM_KV_READY:     return i == 0;
        case SM_CONV4:        return i == 2;
        case SM_GDN128:          return i == 7;
        case SM_GDN_TREE_GATE:   return i == 5;
        case SM_GDN_TREE_CONV_GATE: return i == 2 || i == 5;
        case SM_QSA_CACHE_Q8:    return i == 3 || i == 4 || i == 5;
        case SM_GDN_CHUNK128:     return i == 7 || i == 9;
        case SM_PLE_CONV:
        case SM_QSA_WRITE_RING:
        case SM_QSA_POOL_KEYS:    return i == 1;
        case SM_QSA_UPDATE_INDEX: return i == 1 || i == 2;
        case SM_TREE_COMMIT:
        case SM_TREE_COMMIT_BATCH:return i == 0;
        case SM_DENSE_GEMM:       return i == 2;
        case SM_DENSE_PROJECT_PLANES: return i == 2;
        case SM_DOWN_EXPS:        return op->op_params[8] && i == 4;
        case SM_QSA_SPARSE_ATTN:  return i == 4;
        case SM_MOE_GU_PREFILL:   return i == 3;
        case SM_MOE_DN_PREFILL:   return i == 1;
        case SM_SELECT_TILES:     return i == 1;
        default:              return false;
    }
}
bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            if (sm_src_is_inplace(tensor, i)) {
                ggml_mem_ranges_add_dst(mrs, tensor->src[i]);
            } else {
                ggml_mem_ranges_add_src(mrs, tensor->src[i]);
            }
        }
    }]=])
    elseif(name STREQUAL "ggml-metal.cpp")
        # Keep CPU/GPU mailbox updates on separate 128-byte cache lines.
        set(marker "    return 32;\n\n    GGML_UNUSED(buft);")
        set(replacement "    return 128;\n\n    GGML_UNUSED(buft);")
    elseif(name STREQUAL "ggml-metal-context.m")
        set(marker "enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {")
        set(replacement "#include \"context.inc\"\n${marker}\n    if (!ctx->has_error && qwenedge_metal_plan_graph(ctx,gf)) return GGML_STATUS_SUCCESS;")
    elseif(name STREQUAL "ggml-metal-device.m")
        set(marker "bool ggml_metal_device_supports_op(ggml_metal_device_t dev, const struct ggml_tensor * op) {")
        set(replacement "${marker}\n    if (qwenedge_metal_handles(op)) return true;")
        string(REPLACE "struct ggml_metal_encoder {" "struct ggml_metal_encoder { id<MTLCommandBuffer> qwenedge_cb; bool qwenedge_concurrent;" source "${source}")
        string(REPLACE "    if (concurrent) {" "    res->qwenedge_cb = cmd_buf; res->qwenedge_concurrent = concurrent;\n    if (concurrent) {" source "${source}")
        string(REPLACE "[device newComputePipelineStateWithFunction:mtl_function error:&error]" "sm_make_pipeline(device,mtl_function,&error)" source "${source}")
        string(REPLACE "    res->qwenedge_cb = cmd_buf;" "    id recording = sm_recording_encoder(); if (recording) { res->obj = [recording retain]; return res; }\n    res->qwenedge_cb = cmd_buf;" source "${source}")
        string(APPEND source "\n#include \"device.inc\"\n")
    elseif(name STREQUAL "ggml-metal-device.cpp")
        set(tiling_marker "    ggml_metal_mma_tiling tiling = ggml_metal_op_mul_mat_mma_tiling(op);")
        string(FIND "${source}" "${tiling_marker}" found)
        if(found EQUAL -1)
            message(FATAL_ERROR "Pinned Metal MMA tiling ABI changed")
        endif()
        set(m6_tiling [=[
    // On Apple10+, cap nsg <= 4 (128 threads/TG) and tile count so unrolled Q8_0/K-quant
    // MMA kernels avoid 112B VGPR spills to DRAM and L1D cache thrashing.
    const auto type = op->src[0]->type;
    if (op->src[1]->ne[1] <= 8 && op->src[1]->ne[2] == 1 &&
        (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K) &&
        ggml_metal_device_get_props(ggml_metal_library_get_device(lib))->gpu_family >= 10) {
        tiling.nt  = (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_K) ? 1 : std::min(tiling.nt, 2);
        tiling.nsg = std::min(tiling.nsg, 4);
    }
]=])
        string(REPLACE "${tiling_marker}" "${tiling_marker}\n${m6_tiling}" source "${source}")
        set(marker [=[    snprintf(base, 256, "kernel_mul_mv_%s_%s%s",]=])
        set(replacement [=[    // Four SIMD groups compute four adjacent output rows each. Only select full tiles.
    if (((tsrc0 == GGML_TYPE_Q4_K && ne00 >= 1024) ||
         ((tsrc0 == GGML_TYPE_Q5_K || tsrc0 == GGML_TYPE_Q6_K) && ne00 >= 512)) &&
        tsrc1 == GGML_TYPE_F32 && ne01 % 16 == 0 && ne02 == 1 &&
        ne03 == 1 && ne11 == 1 && ne12 <= 3 && ne13 == 1) {
        nr0 = 4;
        nsg = 4;
        suffix = "_tile4";
    }
]=])
        string(APPEND replacement "${marker}")
    else()
        string(PREPEND source "#include \"gate_up.hpp\"\n")
        set(m_fuse_chk [=[            if (fusion) {
                // fused kernels write to the last node of the group, not necessarily to the first node's dst
                is_concurrent = ggml_mem_ranges_check(ctx->mem_ranges, ctx->node(idx + n_fuse - 1));
            }]=])
        set(r_fuse_chk [=[            if (fusion) {
                for (int k = 1; k < n_fuse && is_concurrent; ++k) {
                    is_concurrent = ggml_mem_ranges_check(ctx->mem_ranges, ctx->node(idx + k));
                }
            }]=])
        string(FIND "${source}" "${m_fuse_chk}" found)
        if(found EQUAL -1)
            message(FATAL_ERROR "Pinned Metal fusion concurrency check ABI changed in ${name}")
        endif()
        string(REPLACE "${m_fuse_chk}" "${r_fuse_chk}" source "${source}")
        set(marker "case GGML_OP_ARANGE:")
        set(replacement "case GGML_OP_CUSTOM: {\n            ggml_metal_buffer_id buffers[GGML_MAX_SRC + 1]{};\n            buffers[0] = ggml_metal_get_buffer_id(node);\n            for (int i = 0; i < GGML_MAX_SRC; ++i) if (node->src[i]) buffers[i+1] = ggml_metal_get_buffer_id(node->src[i]);\n            if ((node->op_params[6] == SM_GATE_UP || node->op_params[6] == SM_DOWN_EXPS) && !node->op_params[8]) { qwenedge_gate_up(ctx->lib,ctx->enc,node,buffers); } else { qwenedge_metal_encode(ctx->enc, node, buffers); }\n        } break;\n        ${marker}")
    endif()
    string(FIND "${source}" "${marker}" found)
    if(found EQUAL -1)
        message(FATAL_ERROR "Pinned Metal operator ABI changed in ${name}")
    endif()
    string(REPLACE "${marker}" "${replacement}" source "${source}")
    # Unlike total-free, currentAllocatedSize remains accurate above the
    # recommended working-set size and includes Metal-mapped GGUF buffers.
    if(name STREQUAL "ggml-metal-device.m")
        string(APPEND source "\nsize_t sm_metal_device_allocated_bytes(ggml_metal_device_t dev);\nsize_t sm_metal_device_allocated_bytes(ggml_metal_device_t dev) {\n    return dev->mtl_device.currentAllocatedSize;\n}\n")
    elseif(name STREQUAL "ggml-metal.cpp")
        string(APPEND source "\nextern \"C\" size_t sm_metal_device_allocated_bytes(ggml_metal_device_t);\nextern \"C\" size_t sm_backend_allocated_bytes(ggml_backend_t backend) {\n    if (!backend || !ggml_backend_is_metal(backend)) return 0;\n    auto *device = ggml_backend_get_device(backend);\n    return sm_metal_device_allocated_bytes((ggml_metal_device_t)device->context);\n}\n")
    endif()
    set(path "${CMAKE_CURRENT_BINARY_DIR}/qwenedge-${name}")
    if(name STREQUAL "ggml-metal-context.m")
        string(REPLACE "[ctx->cmd_buf_last waitUntilCompleted];" "{ sm_hoststep_wait_submitted(ctx->cmd_buf_last); [ctx->cmd_buf_last waitUntilCompleted]; }" source "${source}")
    endif()
    file(CONFIGURE OUTPUT "${path}" CONTENT "#include \"dispatch.h\"\n#include \"replay.h\"\n${source}" @ONLY)
    list(FILTER metal_sources EXCLUDE REGEX "(^|/)${name}$")
    list(APPEND metal_sources "${path}")
endforeach()
# A negative routed ID is a CPU assignment. MM-ID already filters by
# equality with a resident slot. Give its one-column MV-ID sibling the same rule.
include("${CMAKE_CURRENT_LIST_DIR}/metal-masked-mv.cmake")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${metal_ext}/prefill_mpp.metal")
file(READ "${metal_ext}/prefill_mpp.metal" mpp_source)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/qwenedge-ssd-flash.h"
     CONTENT "static const char qwenedge_ssd_flash[] = R\"MSL(#include <metal_stdlib>\nusing namespace metal;\n#define SM_SSD_ROW_V\n${mpp_source})MSL\";" @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${metal_ext}/qsa_grouped.metal")
file(READ "${metal_ext}/qsa_grouped.metal" qsa_grouped_source)
string(APPEND mpp_source "\n${qsa_grouped_source}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${metal_ext}/gdn_pipeline.metal")
file(READ "${metal_ext}/gdn_pipeline.metal" gdn_pipeline_source)
string(APPEND mpp_source "\n${gdn_pipeline_source}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${metal_ext}/dflash_mpp.metal")
file(READ "${metal_ext}/dflash_mpp.metal" dflash_mpp_source)
string(APPEND mpp_source "\n${dflash_mpp_source}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${metal_ext}/dflash_attention.metal")
file(READ "${metal_ext}/dflash_attention.metal" dflash_attention_source)
string(APPEND mpp_source "\n${dflash_attention_source}")
foreach(expert_part IN ITEMS
        model/expert_quant_layout.h
        backend/metal/expert_quant_tables.h
        backend/metal/expert_quant_decode.h
        backend/metal/expert_dequant.h
        backend/metal/expert_planes.metal)
    set(expert_path "${PROJECT_SOURCE_DIR}/src/${expert_part}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${expert_path}")
    file(READ "${expert_path}" expert_source)
    string(APPEND mpp_source "\n${expert_source}")
endforeach()
set(mpp_shader "${headers}\n${mpp_source}")
string(REGEX REPLACE "#(pragma once|include \"(common|dequantize)[.]h\")" "" mpp_shader "${mpp_shader}")
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/qwenedge-metal-mpp-shader.h"
     CONTENT "static const char qwenedge_mpp_shader[] = R\"MSL(${mpp_shader})MSL\";" @ONLY)
set_property(TARGET ggml-metal PROPERTY SOURCES "${metal_sources}")
target_sources(ggml-metal PRIVATE "${metal_ext}/encode.mm" "${metal_ext}/replay.mm" "${metal_ext}/psi_metal.mm")
find_library(QWENEDGE_IOKIT_FRAMEWORK IOKit REQUIRED)
target_link_libraries(ggml-metal PRIVATE "${QWENEDGE_IOKIT_FRAMEWORK}")
target_include_directories(ggml-metal PRIVATE "${metal_dir}" "${metal_ext}" "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(qwenedge_inference PRIVATE "${metal_dir}/..")
target_sources(qwenedge_inference PRIVATE
    src/graph/metal_ssd.cpp
    "${metal_ext}/round.cpp"
    src/offload/metal_experts.cpp
    src/offload/metal/layout.cpp
    src/offload/metal/auto_plan.cpp
    src/offload/metal/prefill.cpp
    src/offload/metal/capacity.cpp
    src/offload/metal/cache.cpp
    src/offload/metal/jobs.cpp
    src/offload/metal/bindings.cpp
    src/offload/metal/psi_bridge.cpp
    src/offload/metal/psi_edf.cpp
    src/offload/metal_kv_store.cpp
    src/offload/slot_recycler.cpp
    src/model/expert_planes.cpp
    src/backend/cpu/cpu_pool.cpp)
