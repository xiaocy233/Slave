#pragma once

#include <metal_stdlib>
using namespace metal;

enum QuantKind : ushort { QuantLinear, QuantCodebook, QuantGrid };
struct QuantCoef {
  float2 s;
  float2 m = float2(0.0f);
};

#define SM_EXPERT_FORMAT(Layout, K, InChunk)                                            \
  enum : uint { P0 = Layout.plane0_bytes, P1 = Layout.plane1_bytes, MetaBytes = Layout.meta_bytes }; \
  enum : ushort { MetaGroups = kExpertMetaGroups };                                     \
  static constexpr constant QuantKind Kind = K;                                         \
  static constexpr constant bool ScaleInChunk = InChunk

template <class F>
inline void quant_pair_table(threadgroup half2 *table, uint thread_index, uint threads) {
  if constexpr (F::Kind == QuantCodebook) {
    for (uint i = thread_index; i < 256; i += threads)
      table[i] = half2(F::value(i & 15), F::value(i >> 4));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline uint4 quant_nibble_pairs(uint word) { return (uint4(word) >> uint4(0, 4, 8, 12)) & 0x000F000Fu; }
inline uint quant_spread1(uint bits) { return (bits & 0x5555u) | ((bits & 0xAAAAu) << 15); }

inline QuantCoef quant_k4_coef(uint4 hdr, ushort j) {
  uint sc, m;
  if (j < 4) {
    const uint sh = 8u * j;
    sc = (hdr.y >> sh) & 63u;
    m = (hdr.z >> sh) & 63u;
  } else {
    const uint sh = 8u * (j - 4), w = hdr.w >> sh;
    sc = (w & 0xFu) | (((hdr.y >> sh) >> 6) & 3u) << 4;
    m = ((w >> 4) & 0xFu) | (((hdr.z >> sh) >> 6) & 3u) << 4;
  }
  const half d = as_type<half>(ushort(hdr.x & 0xFFFF)), dmin = as_type<half>(ushort(hdr.x >> 16));
  return {float2(float(d) * float(sc)), float2(-float(dmin) * float(m))};
}

struct FmtQ4K {
  SM_EXPERT_FORMAT(kExpertQ4K, QuantLinear, false);
  struct Payload { uint4 a; }; typedef uint Chunk; typedef uint4 Meta;
  static Payload load(device uchar *p0, device uchar *) { return {*((device uint4 *)p0)}; }
  static Meta loadMeta(device uchar *m) { return *((device uint4 *)m); }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static uint4 codes(Chunk q) { return quant_nibble_pairs(q); }
  static QuantCoef coef(Meta hdr, ushort j) { return quant_k4_coef(hdr, j); }
};
struct FmtQ5K {
  SM_EXPERT_FORMAT(kExpertQ5K, QuantLinear, false);
  struct Payload { uint4 a; uint b; }; typedef uint2 Chunk; typedef uint4 Meta;
  static Payload load(device uchar *p0, device uchar *p1) { return {*((device uint4 *)p0), *((device uint *)p1)}; }
  static Meta loadMeta(device uchar *m) { return *((device uint4 *)m); }
  static Chunk chunk(Payload w, ushort c) { return uint2(w.a[c], quant_spread1(w.b >> (16 * (c >> 1))) >> (8 * (c & 1))); }
  static uint4 codes(Chunk q) { return quant_nibble_pairs(q.x) | (((uint4(q.y) >> uint4(0, 2, 4, 6)) & 0x00010001u) << 4); }
  static QuantCoef coef(Meta hdr, ushort j) { return quant_k4_coef(hdr, j); }
};

struct FmtIQ4XS {
  SM_EXPERT_FORMAT(kExpertIQ4XS, QuantCodebook, false);
  struct Payload { uint4 a; }; typedef uint Chunk; typedef uint2 Meta; typedef float Scale;
  static half value(uint i) { return half(kIQ4NLValues[i]); }
  static Payload load(device uchar *p0, device uchar *) { return {*((device uint4 *)p0)}; }
  static Meta loadMeta(device uchar *m) { return *((device uint2 *)m); }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static uint indices(Chunk q) { return q; }
  static QuantCoef coef(Meta mt, ushort j) {
    const half d = as_type<half>(ushort(mt.x & 0xFFFF)); const uint sh = mt.x >> 16;
    const int ls = int((mt.y >> (4 * j)) & 0xF) | int(((sh >> (2 * j)) & 3) << 4);
    return {float2(float(d) * float(ls - 32))};
  }
};

struct FmtIQ3S {
  SM_EXPERT_FORMAT(kExpertIQ3S, QuantGrid, false);
  struct Payload { packed_uint2 qs; uint signs; uint high; };
  typedef uint Chunk;
  struct Meta { ushort d; packed_uchar4 scales; };
  static Payload load(device uchar*p0,device uchar*p1) {return {*((device packed_uint2*)p0),*((device uint*)(p0+8)),p1[0]};}
  static Meta loadMeta(device uchar*m){return {*((device ushort*)m),*((device packed_uchar4*)(m+2))};}
  static Chunk chunk(Payload w,ushort c){
    uint signs=((w.signs>>(4*c))&15u)|(((w.signs>>(16+4*c))&15u)<<4);
    return ((w.qs.x>>(8*c))&255u)|(((w.qs.y>>(8*c))&255u)<<8)|(signs<<16)|(((w.high>>c)&1u)<<24)|(((w.high>>(4+c))&1u)<<25);
  }

  static uint2 grid(Chunk q){return uint2(kIQ3SGrid[(q&255u)|((q>>16)&256u)],kIQ3SGrid[((q>>8)&255u)|((q>>17)&256u)]);}
  static uint signs(Chunk q){return (q>>16)&255u;}
  static QuantCoef coef(Meta m,ushort j){return {float2(float(as_type<half>(m.d))*float(1+2*((m.scales[j/2]>>(4*(j&1)))&15)))};}
};

inline uint quant_signs7(uint index) { return index | (popcount(index) & 1) << 7; }
inline uint quant_chunk_signs7(uint word, ushort c) {
  const uint l = 7u * (c >> 1), h = 4u * (c & 1);
  return ((quant_signs7((word >> l) & 127) >> h) & 0xF) | ((quant_signs7((word >> (l + 14)) & 127) >> h) & 0xF) << 4;
}
inline uint2 quant_grid8(uint64_t a, uint64_t b, uint h) {
  return h ? uint2(as_type<uint2>(a).y, as_type<uint2>(b).y) : uint2(as_type<uint2>(a).x, as_type<uint2>(b).x);
}
inline QuantCoef quant_iq2_coef(ushort d, uint scales) {
  const float s = float(as_type<half>(d));
  return {float2(s * float(1 + 2 * (scales & 0xF)) * 0.125f, s * float(1 + 2 * ((scales >> 4) & 0xF)) * 0.125f)};
}
struct FmtIQ3XXS {
  SM_EXPERT_FORMAT(kExpertIQ3XXS, QuantGrid, true);
  struct Payload { uint2 a; uint b; }; typedef uint Chunk; typedef ushort Meta;
  static Payload load(device uchar *p0, device uchar *p1) { return {*((device uint2 *)p0), *((device uint *)p1)}; }
  static Meta loadMeta(device uchar *m) { return *((device ushort *)m); }
  static Chunk chunk(Payload w, ushort c) {
    return ((w.a.x >> (8 * c)) & 0xFF) | ((w.a.y >> (8 * c)) & 0xFF) << 8 | quant_chunk_signs7(w.b, c) << 16 | (w.b >> 28) << 26;
  }
  static uint2 grid(Chunk q) { return uint2(kIQ3XXSGrid[q & 0xFF], kIQ3XXSGrid[(q >> 8) & 0xFF]); }
  static uint signs(Chunk q) { return (q >> 16) & 0xFF; }
  static QuantCoef coef(Meta mt, Chunk q) { return {float2(float(as_type<half>(mt)) * float(1 + 2 * ((q >> 26) & 0xF)) * 0.25f)}; }
};

struct FmtIQ2S {
  SM_EXPERT_FORMAT(kExpertIQ2S, QuantGrid, true);
  struct Payload { uint2 a; ushort b; }; typedef uint2 Chunk; typedef ushort Meta;
  static Payload load(device uchar *p0, device uchar *p1) { return {*((device uint2 *)p0), *((device ushort *)p1)}; }
  static Meta loadMeta(device uchar *m) { return *((device ushort *)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint l = c >> 1, h = 4u * (c & 1), qh = w.b;
    const uint i0 = ((w.a.x >> (8 * l)) & 0xFF) | ((qh >> (2 * l)) & 3) << 8;
    const uint i1 = ((w.a.x >> (8 * l + 16)) & 0xFF) | ((qh >> (2 * l + 4)) & 3) << 8;
    const uint signs = ((w.a.y >> (8 * l + h)) & 0xF) | ((w.a.y >> (8 * l + 16 + h)) & 0xF) << 4;
    return uint2(i0 | i1 << 16, signs | (qh >> 8) << 8 | uint(c & 1) << 16);
  }
  static uint2 grid(Chunk q) { return quant_grid8(kIQ2SGrid[q.x & 0xFFFF], kIQ2SGrid[q.x >> 16], (q.y >> 16) & 1); }
  static uint signs(Chunk q) { return q.y & 0xFF; }
  static QuantCoef coef(Meta mt, Chunk q) { return quant_iq2_coef(mt, q.y >> 8); }
};

#undef SM_EXPERT_FORMAT
