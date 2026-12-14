#pragma once

inline half2 staged_linear(uint pair, float s, float m) {
  const float2 code = float2(as_type<half2>(pair | 0x64006400u) - half2(half(1024)));
  return half2(fma(code, float2(s), float2(m)));
}
template <class F>
inline void dequant_chunk(typename F::Chunk q, QuantCoef k, threadgroup half2 *tl, thread half4 &lo, thread half4 &hi) {
  if constexpr (F::Kind == QuantLinear) {
    const uint4 p = F::codes(q);
    lo = half4(staged_linear(p.x, k.s.x, k.m.x), staged_linear(p.y, k.s.x, k.m.x));
    hi = half4(staged_linear(p.z, k.s.y, k.m.y), staged_linear(p.w, k.s.y, k.m.y));
  } else if constexpr (F::Kind == QuantCodebook) {
    typedef typename F::Scale S;
    const uchar4 b = as_type<uchar4>(F::indices(q));
    lo = half4(half2(vec<S, 2>(tl[b.x]) * S(k.s.x)), half2(vec<S, 2>(tl[b.y]) * S(k.s.x)));
    hi = half4(half2(vec<S, 2>(tl[b.z]) * S(k.s.y)), half2(vec<S, 2>(tl[b.w]) * S(k.s.y)));
  } else {
    const uint2 g = F::grid(q); const uint s = F::signs(q);
    lo = half4(float4(as_type<uchar4>(g.x)) * k.s.x);
    hi = half4(float4(as_type<uchar4>(g.y)) * k.s.y);
    lo = select(lo, -lo, bool4(s & 1, s & 2, s & 4, s & 8));
    hi = select(hi, -hi, bool4(s & 16, s & 32, s & 64, s & 128));
  }
}
template <class F, class Sink>
inline void dequant32_chunks(typename F::Payload w, typename F::Meta meta, ushort j, threadgroup half2 *tl, Sink sink) {
  QuantCoef k;
  if constexpr (F::ScaleInChunk) k = F::coef(meta, F::chunk(w, 0)); else k = F::coef(meta, j);
#pragma unroll
  for (ushort c = 0; c < 4; ++c) {
    half4 lo, hi;
    dequant_chunk<F>(F::chunk(w, c), k, tl, lo, hi);
    sink(c, lo, hi);
  }
}
template <class F>
inline void dequant32(typename F::Payload w, typename F::Meta meta, ushort j, threadgroup half2 *tl,
                      threadgroup half *dst) {
  dequant32_chunks<F>(w, meta, j, tl, [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
    *((threadgroup half4 *)(dst + 4 * c)) = lo; *((threadgroup half4 *)(dst + 16 + 4 * c)) = hi;
  });
}
