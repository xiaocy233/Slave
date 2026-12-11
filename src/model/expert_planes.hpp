// Lossless expert layout adapted from Splash (Apache-2.0). IQ3_S keeps the
// original 110-byte block size; no second resident weight copy is required.
#pragma once
#include "ggml.h"
#include "backend/metal/splash/QuantFormat.h"
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>
#include <sys/stat.h>
namespace slave::native::expert_planes {
inline constexpr int tensor_tag=0x53504c31;
inline bool supported(ggml_type t){return t==GGML_TYPE_IQ3_XXS||t==GGML_TYPE_IQ3_S||t==GGML_TYPE_IQ2_S||t==GGML_TYPE_IQ4_XS||t==GGML_TYPE_Q4_K||t==GGML_TYPE_Q5_K;}
inline bool supported(const ggml_tensor *t) {
    return t && supported(t->type) && ggml_is_contiguous(t) &&
           t->ne[0] % 256 == 0 && t->ne[1] % 64 == 0 && t->ne[3] == 1;
}
inline bool marked(const ggml_tensor*t){return t&&t->op_params[15]==tensor_tag;}
inline ggml_tensor*mark(ggml_tensor*t, bool plane_layout){if(plane_layout&&supported(t))t->op_params[15]=tensor_tag;return t;}
inline size_t bytes(ggml_type t,size_t k,size_t n){auto f=kQuantFormats[gguf_format_of(t)];return n*(k/32*(f.plane0_bytes+f.plane1_bytes)+k/32/f.meta_groups*f.meta_bytes);}
inline std::vector<uint8_t>pack(const void*source,ggml_type type,uint32_t K,uint32_t N){
 if(!supported(type)||K%256||N%64)throw std::runtime_error("Unsupported expert plane shape");
 const auto&f=kQuantFormats[gguf_format_of(type)];const uint G=K/32,U=G/f.meta_groups;
 const size_t p1=size_t(N)*G*f.plane0_bytes,pm=p1+size_t(N)*G*f.plane1_bytes;
 std::vector<uint8_t>out(bytes(type,K,N));const auto*src=static_cast<const uint8_t*>(source);
 if(out.size()!=ggml_row_size(type,K)*N)throw std::runtime_error("Expert plane byte count changed");
 for(uint n=0;n<N;++n)for(uint g=0;g<G;++g){
  uint j=g%8;const auto*b=src+(size_t(n)*U+g/8)*f.block_bytes;
  auto*o=out.data()+quant_tile_index(n,g,G)*f.plane0_bytes;
  auto*h=out.data()+p1+quant_tile_index(n,g,G)*f.plane1_bytes;
  auto*m=out.data()+pm+quant_tile_index(n,g/8,U)*f.meta_bytes;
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
struct CacheHeader {char magic[16];uint64_t source_bytes,mtime_sec,mtime_nsec;uint64_t reserved[3];};
inline CacheHeader header(const struct stat&s){CacheHeader h{};std::memcpy(h.magic,"SLAVE-EXPERT-P1",15);h.source_bytes=s.st_size;h.mtime_sec=s.st_mtimespec.tv_sec;h.mtime_nsec=s.st_mtimespec.tv_nsec;return h;}
inline std::filesystem::path cache_path(const std::string &source) {
    const auto p = std::filesystem::path(source);
    return p.parent_path() / ".slave-expert-planes-v1" / p.filename();
}
// Prepare once per shard; readers only see atomically published complete files.
void prepare_cache(const std::string &source);
}
