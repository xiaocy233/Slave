// Lossless Q8_0/Q6_K plane repacking from Splash's gguf_repack.metal and
// QuantFormat.h (Apache-2.0; cmake/LICENSE.splash.txt). Quantized codes/scales
// are preserved. This is a storage layout change, not model requantization.
#pragma once
#include "ggml.h"
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace slave::native::dense_planes {
inline size_t padded(size_t n){return (n+63)/64*64;}
inline size_t plane1(ggml_type t,size_t k,size_t n){return padded(n)*k/(t==GGML_TYPE_Q6_K?2:1);}
inline size_t meta(ggml_type t,size_t k,size_t n){return t==GGML_TYPE_Q6_K?padded(n)*k*3/4:plane1(t,k,n);}
inline size_t size(ggml_type t,size_t k,size_t n){return meta(t,k,n)+padded(n)*k/(t==GGML_TYPE_Q6_K?256:32)*(t==GGML_TYPE_Q6_K?20:2);}
inline size_t tile(size_t n,size_t g,size_t groups){return (n/64*groups+g)*64+n%64;}
inline unsigned slot(unsigned e){return 8*((e>>2)&3)+4*(e>>4)+(e&3);}
inline std::vector<uint8_t> pack(const void*data,ggml_type type,size_t k,size_t n){
 if((type!=GGML_TYPE_Q6_K&&type!=GGML_TYPE_Q8_0)||k%256)throw std::runtime_error("Unsupported dense plane shape");
 std::vector<uint8_t>out(size(type,k,n),0);auto*src=static_cast<const uint8_t*>(data);
 for(size_t row=0;row<n;++row)for(size_t g=0;g<k/32;++g){
  const size_t at=tile(row,g,k/32);uint8_t lo[32]{},hi[32]{};
  if(type==GGML_TYPE_Q8_0){
   const auto*b=src+(row*(k/32)+g)*34;
   for(unsigned e=0;e<32;++e)lo[slot(e)]=b[2+e];
   std::memcpy(out.data()+at*32,lo,32);std::memcpy(out.data()+meta(type,k,n)+at*2,b,2);
  }else{
   const auto*b=src+(row*(k/256)+g/8)*210;const unsigned j=g%8,hb=j/4,q=j%4;
   for(unsigned e=0;e<32;++e){lo[slot(e)]=(b[hb*64+(q&1)*32+e]>>(4*(q>>1)))&15;hi[slot(e)]=(b[128+hb*32+e]>>(2*q))&3;}
   uint32_t words[4]{};uint16_t highs[4]{};
   for(unsigned c=0;c<4;++c)for(unsigned e=0;e<8;++e){words[c]|=uint32_t(lo[8*c+e])<<((e&1)*16+4*(e>>1));highs[c]|=uint16_t(hi[8*c+e])<<(2*e);}
   std::memcpy(out.data()+at*16,words,16);std::memcpy(out.data()+plane1(type,k,n)+at*8,highs,8);
   if(!j){auto*m=out.data()+meta(type,k,n)+tile(row,g/8,k/256)*20;std::memcpy(m,b+192,16);std::memcpy(m+16,b+208,2);}
  }
 }
 return out;
}
}
