# Embed replacements for the two kernel families in the pinned GGML backend.
file(READ "${metal_dir}/kernels/common.h" common)
file(READ "${metal_dir}/kernels/dequantize.h" dequant)
file(READ "${metal_dir}/../ggml-common.h" types)
file(READ "${metal_dir}/ggml-metal-impl.h" impl)
set(headers "${common}\n${dequant}")
string(REPLACE "__embed_ggml-common.h__" "${types}" headers "${headers}")
string(REPLACE "#include \"ggml-metal-impl.h\"" "${impl}" headers "${headers}")

function(slave_embed_mv name source)
    set(path "${CMAKE_CURRENT_BINARY_DIR}/slave-${name}")
    set(shader "${headers}\n${source}")
    string(REGEX REPLACE "#(pragma once|include \"(common|dequantize)[.]h\")" "" shader "${shader}")
    file(CONFIGURE OUTPUT "${path}.metal" CONTENT "${shader}" @ONLY)
    file(CONFIGURE OUTPUT "${path}.s" CONTENT ".section __DATA,__ggml_metallib
.globl _ggml_metallib_${name}_start
_ggml_metallib_${name}_start:
.incbin \"${path}.metal\"
.globl _ggml_metallib_${name}_end
_ggml_metallib_${name}_end:
" @ONLY)
    set_source_files_properties("${path}.s" TARGET_DIRECTORY ggml-metal PROPERTIES OBJECT_DEPENDS "${path}.metal")
    list(FILTER metal_sources EXCLUDE REGEX "ggml-metal-embed-${name}[.]s$")
    list(APPEND metal_sources "${path}.s")
    set(metal_sources "${metal_sources}" PARENT_SCOPE)
endfunction()

file(READ "${metal_dir}/kernels/mul_mv.metal" mv)
set(marker "const int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];")
string(FIND "${mv}" "${marker}" found)
if(found EQUAL -1)
    message(FATAL_ERROR "Pinned Metal expert indexing ABI changed")
endif()
string(REPLACE "${marker}" "${marker}\n    if (i02 < 0) return;" mv "${mv}")
foreach(extra IN ITEMS moe.metal dense_mv.metal)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${metal_ext}/${extra}")
    file(READ "${metal_ext}/${extra}" extra_source)
    string(APPEND mv "\n${extra_source}")
endforeach()
slave_embed_mv(mul_mv "${mv}")

# The high nibble in Q4_K has an implicit factor of 16. Dividing the stored
# half scale in half precision can round it before the FP32 matrix product.
set(marker "const float d   = il < 2 ? xb->d : xb->d / 16.h;")
string(FIND "${headers}" "${marker}" found)
if(found EQUAL -1)
    message(FATAL_ERROR "Pinned Metal Q4_K scale decoder changed")
endif()
string(REPLACE "${marker}" "const float d = float(xb->d) * (il < 2 ? 1.0f : 1.0f / 16.0f);" headers "${headers}")
file(READ "${metal_dir}/kernels/mul_mv_mma.metal" mma)
set(q4k_gen "MUL_MV_MMA_GEN(\"q4_K\", block_q4_K, QK_NL, dequantize_q4_K)")
set(q6k_gen "MUL_MV_MMA_GEN(\"q6_K\", block_q6_K, QK_NL, dequantize_q6_K)")
string(FIND "${mma}" "${q4k_gen}" found_q4k)
string(FIND "${mma}" "${q6k_gen}" found_q6k)
if(found_q4k EQUAL -1 OR found_q6k EQUAL -1)
    message(FATAL_ERROR "Pinned Metal K-quant MMA instantiations changed")
endif()
string(REPLACE "${q4k_gen}" "" mma "${mma}")
string(REPLACE "${q6k_gen}" "" mma "${mma}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${metal_ext}/mma_kquant.metal")
file(READ "${metal_ext}/mma_kquant.metal" mma_kquant)
string(APPEND mma "\n${mma_kquant}")
slave_embed_mv(mul_mv_mma "${mma}")
