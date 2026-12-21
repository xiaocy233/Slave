#pragma once
#include "ggml.h"
#include "expert_quant_layout.h"
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>
#include <sys/stat.h>
namespace qwenedge::native::expert_planes {
inline constexpr int tensor_tag=0x53504c31;
inline constexpr const ExpertPlaneLayout *layout(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ3_XXS: return &kExpertIQ3XXS;
        case GGML_TYPE_IQ3_S:   return &kExpertIQ3S;
        case GGML_TYPE_IQ2_S:   return &kExpertIQ2S;
        case GGML_TYPE_IQ4_XS:  return &kExpertIQ4XS;
        case GGML_TYPE_Q4_K:    return &kExpertQ4K;
        case GGML_TYPE_Q5_K:    return &kExpertQ5K;
        default:                return nullptr;
    }
}
inline bool supported(ggml_type type) { return layout(type) != nullptr; }
inline bool supported(const ggml_tensor *t) {
    return t && supported(t->type) && ggml_is_contiguous(t) &&
           t->ne[0] % kExpertBlockSize == 0 && t->ne[1] % kExpertTileRows == 0 && t->ne[3] == 1;
}
inline bool marked(const ggml_tensor*t){return t&&t->op_params[15]==tensor_tag;}
inline ggml_tensor*mark(ggml_tensor*t, bool plane_layout){if(plane_layout&&supported(t))t->op_params[15]=tensor_tag;return t;}
inline size_t bytes(ggml_type type, size_t k, size_t n) {
    const auto *format = layout(type);
    if (!format || k % kExpertBlockSize) throw std::runtime_error("Unsupported expert plane format or width");
    return n * (k / kExpertBlockSize) * block_bytes(*format);
}
inline std::vector<uint8_t>pack(const void*source,ggml_type type,uint32_t K,uint32_t N){
 if(!supported(type)||K%kExpertBlockSize||N%kExpertTileRows)throw std::runtime_error("Unsupported expert plane shape");
 const auto &f = *layout(type);
 const uint G = K / 32, U = G / kExpertMetaGroups;
 const size_t p1=size_t(N)*G*f.plane0_bytes,pm=p1+size_t(N)*G*f.plane1_bytes;
 std::vector<uint8_t>out(bytes(type,K,N));const auto*src=static_cast<const uint8_t*>(source);
 if(out.size()!=ggml_row_size(type,K)*N)throw std::runtime_error("Expert plane byte count changed");
 for(uint n=0;n<N;++n)for(uint g=0;g<G;++g){
  const uint j = g % kExpertMetaGroups;
  const auto *b = src + (size_t(n) * U + g / kExpertMetaGroups) * block_bytes(f);
  auto*o=out.data()+quant_tile_index(n,g,G)*f.plane0_bytes;
  auto*h=out.data()+p1+quant_tile_index(n,g,G)*f.plane1_bytes;
  auto*m=out.data()+pm+quant_tile_index(n,g/kExpertMetaGroups,U)*f.meta_bytes;
  if(type==GGML_TYPE_IQ3_XXS){std::memcpy(o,b+2+8*j,8);std::memcpy(h,b+66+4*j,4);if(!j)std::memcpy(m,b,2);}
  else if(type==GGML_TYPE_IQ3_S){std::memcpy(o,b+2+8*j,8);std::memcpy(o+8,b+74+4*j,4);h[0]=b[66+j];if(!j){std::memcpy(m,b,2);std::memcpy(m+2,b+106,4);}}
  else if(type==GGML_TYPE_IQ2_S){std::memcpy(o,b+2+4*j,4);std::memcpy(o+4,b+34+4*j,4);h[0]=b[66+j];h[1]=b[74+j];if(!j)std::memcpy(m,b,2);}
  else{
   uint8_t lo[32]{},hi[32]{};
   const uint qs_at=type==GGML_TYPE_IQ4_XS?8:type==GGML_TYPE_Q4_K?16:48;
   for(uint e=0;e<32;++e){
    if(type==GGML_TYPE_IQ4_XS)lo[quant_slot(e)]=(b[qs_at+16*j+e%16]>>(4*(e/16)))&15;
    else{lo[quant_slot(e)]=(b[qs_at+32*(j/2)+e]>>(4*(j%2)))&15;if(type==GGML_TYPE_Q5_K)hi[quant_slot(e)]=(b[16+e]>>j)&1;}
   }
   uint32_t words[4]{};for(uint c=0;c<4;++c)for(uint e=0;e<8;++e)words[c]|=uint32_t(lo[8*c+e])<<(type==GGML_TYPE_IQ4_XS?4*e:(e&1)*16+4*(e>>1));
   std::memcpy(o,words,16);
   if(type==GGML_TYPE_Q5_K){uint32_t bits=0;for(uint e=0;e<32;++e)bits|=uint32_t(hi[e])<<e;std::memcpy(h,&bits,4);}
   if(!j)std::memcpy(m,b,f.meta_bytes);
  }
 }
 return out;
}
struct CacheHeader {
    char magic[16];
    uint64_t source_bytes, mtime_sec, mtime_nsec;
    uint64_t reserved[3];
};
static_assert(sizeof(CacheHeader) == 64);

inline CacheHeader header(const struct stat &s) {
    constexpr char magic[] = "QWENEDGE-EXP-P1";
    CacheHeader h{};
    static_assert(sizeof(magic) <= sizeof(h.magic));
    std::memcpy(h.magic, magic, sizeof(magic));
    h.source_bytes = s.st_size;
    h.mtime_sec = s.st_mtimespec.tv_sec;
    h.mtime_nsec = s.st_mtimespec.tv_nsec;
    return h;
}

inline std::filesystem::path cache_path(const std::string &source) {
    const auto p = std::filesystem::path(source);
    return p.parent_path() / ".qwenedge-expert-planes-v1" / p.filename();
}
// Prepare once per shard; readers only see atomically published complete files.
void prepare_cache(const std::string &source);

struct V2LayerSpec {
    std::string gate_path, up_path, down_path;
    uint64_t gate_offset = 0, up_offset = 0, down_offset = 0;
    uint32_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;
    uint32_t n_experts = 0;
};
struct V2LayerEntry {
    uint64_t file_offset = 0;
    uint64_t expert_stride = 0;
    uint32_t gate_bytes = 0;
    uint32_t up_bytes = 0;
    uint32_t down_bytes = 0;
    uint32_t n_experts = 0;
};
struct V2Header {
    char magic[16];
    uint64_t source_bytes, mtime_sec, mtime_nsec;
    uint32_t n_layers, page_align;
    uint64_t total_file_bytes;
    V2LayerEntry layers[128];
};
inline std::filesystem::path v2_cache_path(const std::string &source) {
    const auto p = std::filesystem::path(source);
    return p.parent_path() / ".qwenedge-expert-planes-v2" / (p.filename().string() + ".v2");
}
// Build/validate contiguous [gate||up||down] 16 KiB-aligned per-expert v2 cache from v1 planes.
std::filesystem::path prepare_v2_cache(const std::string &primary_source,
                                       const std::vector<V2LayerSpec> &specs,
                                       V2Header &out_header);
}
