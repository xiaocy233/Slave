#include "psi_bridge.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" {
void ggml_vec_dot_q8_0_q8_0(int n, float *GGML_RESTRICT s, size_t bs,
                            const void *GGML_RESTRICT vx, size_t bx,
                            const void *GGML_RESTRICT vy, size_t by, int nrc);
void quantize_row_q8_0(const float *GGML_RESTRICT x, void *GGML_RESTRICT y, int64_t k);
}

namespace qwenedge::native::metal {

namespace {
constexpr size_t kQ8BlockElems = 32;
constexpr size_t kQ8BlockBytes = 34;

inline float silu_f(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}
inline float sigmoid_f(float x) noexcept {
    if (x >= 20.0f) return 1.0f;
    if (x <= -20.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}
inline float softplus_f(float x) noexcept {
    if (x > 20.0f) return x;
    if (x < -20.0f) return 0.0f;
    return std::log1p(std::exp(x));
}

inline void rms_norm_f32(const float *x, const float *w, float *out, int n, float eps = 1e-6f) noexcept {
    float sq = 0.0f;
    for (int i = 0; i < n; ++i) sq += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(sq / float(n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}
inline void rms_norm_f16_to_f32(const ggml_fp16_t *x, const float *w, float *out, int n, float eps = 1e-6f) noexcept {
    float sq = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float v = ggml_fp16_to_fp32(x[i]);
        out[i] = v;
        sq += v * v;
    }
    const float inv = 1.0f / std::sqrt(sq / float(n) + eps);
    for (int i = 0; i < n; ++i) out[i] = out[i] * inv * w[i];
}
inline void layer_norm_f32(const float *x, const float *w, const float *b, float *out, int n, float eps = 1e-5f) noexcept {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += x[i];
    const float mean = sum / float(n);
    float var = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float d = x[i] - mean;
        var += d * d;
    }
    const float inv = 1.0f / std::sqrt(var / float(n) + eps);
    for (int i = 0; i < n; ++i) out[i] = (x[i] - mean) * inv * w[i] + b[i];
}

inline void dequant_q8_0_to_f32(const uint8_t *src, float *dst, size_t n_elems) noexcept {
    const size_t n_blocks = n_elems / kQ8BlockElems;
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t *blk = src + b * kQ8BlockBytes;
        ggml_fp16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = ggml_fp16_to_fp32(dh);
        const int8_t *qs = reinterpret_cast<const int8_t *>(blk + 2);
        float *out = dst + b * kQ8BlockElems;
        for (size_t k = 0; k < kQ8BlockElems; ++k) out[k] = d * float(qs[k]);
    }
}

void dequant_emb_row(const ggml_tensor *emb, int tok, float *dst, int hidden) {
    if (!emb || !emb->data || tok < 0 || tok >= emb->ne[1]) {
        std::fill_n(dst, hidden, 0.0f);
        return;
    }
    const char *row = static_cast<const char *>(emb->data) + size_t(tok) * emb->nb[1];
    if (emb->type == GGML_TYPE_F32) {
        std::memcpy(dst, row, size_t(hidden) * sizeof(float));
    } else if (emb->type == GGML_TYPE_F16) {
        const auto *p = reinterpret_cast<const ggml_fp16_t *>(row);
        for (int i = 0; i < hidden; ++i) dst[i] = ggml_fp16_to_fp32(p[i]);
    } else {
        const auto *traits = ggml_get_type_traits(emb->type);
        if (traits && traits->to_float) {
            traits->to_float(row, dst, hidden);
        } else {
            std::fill_n(dst, hidden, 0.0f);
        }
    }
}
} // namespace

PsiBridgeV3::Q8Matrix::~Q8Matrix() { std::free(data); }
PsiBridgeV3::Q8Matrix::Q8Matrix(Q8Matrix &&o) noexcept
    : rows(o.rows), cols(o.cols), row_bytes(o.row_bytes), data(o.data) {
    o.rows = o.cols = 0;
    o.row_bytes = 0;
    o.data = nullptr;
}
PsiBridgeV3::Q8Matrix &PsiBridgeV3::Q8Matrix::operator=(Q8Matrix &&o) noexcept {
    if (this != &o) {
        std::free(data);
        rows = o.rows; cols = o.cols; row_bytes = o.row_bytes; data = o.data;
        o.rows = o.cols = 0; o.row_bytes = 0; o.data = nullptr;
    }
    return *this;
}
void PsiBridgeV3::Q8Matrix::alloc(int r, int c) {
    std::free(data);
    rows = r;
    cols = c;
    row_bytes = size_t(c / kQ8BlockElems) * kQ8BlockBytes;
    const size_t total = size_t(r) * row_bytes;
    void *p = nullptr;
    if (posix_memalign(&p, 64, std::max<size_t>(64, total)) != 0 || !p)
        throw std::bad_alloc();
    data = static_cast<uint8_t *>(p);
}

void PsiBridgeV3::quantize_row_q8(const float *src, uint8_t *dst, int cols) {
    quantize_row_q8_0(src, dst, cols);
}

void PsiBridgeV3::linear_q8_st(const Q8Matrix &w, const uint8_t *xq8, const float *bias,
                               float *out, bool add_to_out) {
    for (int r = 0; r < w.rows; ++r) {
        float acc = 0.0f;
        ggml_vec_dot_q8_0_q8_0(w.cols, &acc, 0, w.data + size_t(r) * w.row_bytes, 0, xq8, 0, 1);
        if (bias) acc += bias[r];
        if (add_to_out) out[r] += acc;
        else out[r] = acc;
    }
}

void PsiBridgeV3::linear_q8_mt(CpuPool &pool, const Q8Matrix &w, const uint8_t *xq8, int n_rows,
                               const float *bias, float *out, bool add_to_out) {
    const size_t x_stride = size_t(w.cols / kQ8BlockElems) * kQ8BlockBytes;
    constexpr int kTile = 64;
    const int n_tiles = (w.rows + kTile - 1) / kTile;
    struct Ctx {
        const Q8Matrix &w;
        const uint8_t *xq8;
        size_t x_stride;
        int n_rows;
        const float *bias;
        float *out;
        bool add;
    } ctx{w, xq8, x_stride, n_rows, bias, out, add_to_out};

    pool.run(size_t(n_tiles), [](void *opaque, size_t ti) {
        const auto &c = *static_cast<const Ctx *>(opaque);
        const int r0 = int(ti) * kTile;
        const int r1 = std::min(c.w.rows, r0 + kTile);
        for (int b = 0; b < c.n_rows; ++b) {
            const uint8_t *xb = c.xq8 + size_t(b) * c.x_stride;
            float *ob = c.out + size_t(b) * size_t(c.w.rows);
            for (int r = r0; r < r1; ++r) {
                float acc = 0.0f;
                ggml_vec_dot_q8_0_q8_0(c.w.cols, &acc, 0, c.w.data + size_t(r) * c.w.row_bytes, 0, xb, 0, 1);
                if (c.bias) acc += c.bias[r];
                if (c.add) ob[r] += acc;
                else ob[r] = acc;
            }
        }
    }, &ctx);
}

bool PsiBridgeV3::load(const std::string &path) {
    loaded_ = false;
    pf_ready_ = false;
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "PsiBridgeV42: cannot open %s\n", path.c_str());
        return false;
    }
    struct Closer { FILE *fp; ~Closer() { if (fp) std::fclose(fp); } } closer{f};

    char magic[8]{};
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "PSIV4Q80", 8) != 0) {
        std::fprintf(stderr, "PsiBridgeV42: invalid magic in %s (expected PSIV4Q80)\n", path.c_str());
        return false;
    }
    uint32_t hdr[5]{};
    uint32_t horizons[4]{};
    if (std::fread(hdr, sizeof(uint32_t), 5, f) != 5 || std::fread(horizons, sizeof(uint32_t), 4, f) != 4)
        return false;
    d_bot_ = int(hdr[0]);
    d_res_ = int(hdr[1]);
    r_fut_ = int(hdr[2]);
    n_horizons_ = int(hdr[3]);
    const uint32_t n_tensors = hdr[4];
    if (d_bot_ <= 0 || d_res_ <= 0 || r_fut_ <= 0 || n_horizons_ != kHorizons) {
        std::fprintf(stderr, "PsiBridgeV42: unsupported dims d_bot=%d d_res=%d r_fut=%d n_h=%d\n",
                     d_bot_, d_res_, r_fut_, n_horizons_);
        return false;
    }

    auto read_f32_vec = [&](std::vector<float> &dst, size_t numel, uint32_t dtype) -> bool {
        dst.resize(numel);
        if (dtype == 0) {
            std::vector<ggml_fp16_t> tmp(numel);
            if (std::fread(tmp.data(), sizeof(ggml_fp16_t), numel, f) != numel) return false;
            for (size_t i = 0; i < numel; ++i) dst[i] = ggml_fp16_to_fp32(tmp[i]);
            return true;
        }
        if (dtype == 1) {
            const size_t nbytes = (numel / kQ8BlockElems) * kQ8BlockBytes;
            std::vector<uint8_t> tmp(nbytes);
            if (std::fread(tmp.data(), 1, nbytes, f) != nbytes) return false;
            dequant_q8_0_to_f32(tmp.data(), dst.data(), numel);
            return true;
        }
        return false;
    };

    auto read_q8_mat = [&](Q8Matrix &dst, int r, int c, uint32_t dtype) -> bool {
        if (dtype != 1 || (c % kQ8BlockElems) != 0) return false;
        dst.alloc(r, c);
        const size_t total = size_t(r) * dst.row_bytes;
        return std::fread(dst.data, 1, total, f) == total;
    };

    for (uint32_t ti = 0; ti < n_tensors; ++ti) {
        uint32_t meta[3]{};
        if (std::fread(meta, sizeof(uint32_t), 3, f) != 3) return false;
        const uint32_t nlen = meta[0], dtype = meta[1], ndim = meta[2];
        std::string name(nlen, '\0');
        if (std::fread(name.data(), 1, nlen, f) != nlen) return false;
        uint32_t shape[4]{1, 1, 1, 1};
        if (ndim > 4 || std::fread(shape, sizeof(uint32_t), ndim, f) != ndim) return false;
        size_t numel = 1;
        for (uint32_t d = 0; d < ndim; ++d) numel *= shape[d];

        bool ok = false;
        if (name == "pos_emb") ok = read_f32_vec(pos_emb_, numel, dtype);
        else if (name == "cal_a") ok = read_f32_vec(cal_a_, numel, dtype);
        else if (name == "cal_b") ok = read_f32_vec(cal_b_, numel, dtype);
        else if (name == "bias_fut_layer") ok = read_f32_vec(bias_fut_layer_, numel, dtype);
        else if (name == "fut_a_cur") ok = read_f32_vec(fut_a_cur_, numel, dtype);
        else if (name == "fut_a_ef") ok = read_f32_vec(fut_a_ef_, numel, dtype);
        else if (name == "fut_a_es") ok = read_f32_vec(fut_a_es_, numel, dtype);
        else if (name == "fut_a_pf") ok = read_f32_vec(fut_a_pf_, numel, dtype);
        else if (name == "fut_a_mres") ok = read_f32_vec(fut_a_mres_, numel, dtype);
        else if (name.rfind("in_norms.", 0) == 0 && name.size() >= 10) {
            const int k = name[9] - '0';
            if (k >= 0 && k < 7) ok = read_f32_vec(in_norms_[k], numel, dtype);
        }
        else if (name == "ctx_norm.weight") ok = read_f32_vec(ctx_norm_, numel, dtype);
        else if (name == "w_enc.weight") ok = read_q8_mat(w_enc_, int(shape[0]), int(shape[1]), dtype);
        else if (name == "w_enc.bias") ok = read_f32_vec(w_enc_bias_, numel, dtype);
        else if (name == "w_ctx.weight") ok = read_q8_mat(w_ctx_, int(shape[0]), int(shape[1]), dtype);
        else if (name == "w_hist_down.weight") ok = read_q8_mat(w_hist_down_, int(shape[0]), int(shape[1]), dtype);
        else if (name == "w_hist_up.weight") ok = read_q8_mat(w_hist_up_, int(shape[0]), int(shape[1]), dtype);
        else if (name == "w_mres_down.weight") ok = read_q8_mat(w_mres_down_, int(shape[0]), int(shape[1]), dtype);
        else if (name == "w_mres_up.weight") ok = read_q8_mat(w_mres_up_, int(shape[0]), int(shape[1]), dtype);
        else if (name == "w_pf_down.weight") ok = read_q8_mat(w_pf_down_, int(shape[0]), int(shape[1]), dtype);
        else if (name == "w_pf_up.weight") ok = read_q8_mat(w_pf_up_, int(shape[0]), int(shape[1]), dtype);
        else if (name == "bot_norm.weight") ok = read_f32_vec(bot_norm_w_, numel, dtype);
        else if (name == "bot_norm.bias") ok = read_f32_vec(bot_norm_b_, numel, dtype);
        else if (name == "res1_fc1.weight") ok = read_q8_mat(res1_fc1_, int(shape[0]), int(shape[1]), dtype);
        else if (name == "res1_fc1.bias") ok = read_f32_vec(res1_fc1_b_, numel, dtype);
        else if (name == "res1_norm.weight") ok = read_f32_vec(res1_norm_w_, numel, dtype);
        else if (name == "res1_norm.bias") ok = read_f32_vec(res1_norm_b_, numel, dtype);
        else if (name == "res1_fc2.weight") ok = read_q8_mat(res1_fc2_, int(shape[0]), int(shape[1]), dtype);
        else if (name == "res1_fc2.bias") ok = read_f32_vec(res1_fc2_b_, numel, dtype);
        else if (name == "res2_fc1.weight") ok = read_q8_mat(res2_fc1_, int(shape[0]), int(shape[1]), dtype);
        else if (name == "res2_fc1.bias") ok = read_f32_vec(res2_fc1_b_, numel, dtype);
        else if (name == "res2_norm.weight") ok = read_f32_vec(res2_norm_w_, numel, dtype);
        else if (name == "res2_norm.bias") ok = read_f32_vec(res2_norm_b_, numel, dtype);
        else if (name == "res2_fc2.weight") ok = read_q8_mat(res2_fc2_, int(shape[0]), int(shape[1]), dtype);
        else if (name == "res2_fc2.bias") ok = read_f32_vec(res2_fc2_b_, numel, dtype);
        else if (name == "b_all.weight") ok = read_q8_mat(b_all_, int(shape[0]), int(shape[1]), dtype);
        else if (name == "b_all.bias") ok = read_f32_vec(b_all_bias_, numel, dtype);
        else if (name == "w_fut_q.weight") ok = read_q8_mat(w_fut_q_, int(shape[0]), int(shape[1]), dtype);
        else if (name == "w_fut_q.bias") ok = read_f32_vec(w_fut_q_b_, numel, dtype);
        else if (name == "fut_q_norm.weight") ok = read_f32_vec(fut_q_norm_w_, numel, dtype);
        else if (name == "fut_q_norm.bias") ok = read_f32_vec(fut_q_norm_b_, numel, dtype);
        else if (name == "b_fut_basis.weight") ok = read_q8_mat(b_fut_basis_, int(shape[0]), int(shape[1]), dtype);
        else {
            const size_t skip = (dtype == 1) ? ((numel / kQ8BlockElems) * kQ8BlockBytes) : (numel * sizeof(ggml_fp16_t));
            ok = (std::fseek(f, long(skip), SEEK_CUR) == 0);
        }
        if (!ok) {
            std::fprintf(stderr, "PsiBridgeV42: failed reading tensor %s (dtype=%u)\n", name.c_str(), dtype);
            return false;
        }
    }

    // Pre-allocate scratch buffers (0 heap allocations during decode)
    pf_ctx_emb_.assign(size_t(d_bot_), 0.0f);
    x_in_f32_.resize(size_t(kMaxRows) * 7 * kHidden);
    x_in_q8_.resize(size_t(kMaxRows) * (7 * kHidden / kQ8BlockElems) * kQ8BlockBytes);
    tmp_2048_.resize(kHidden);
    tmp_q8_9984_.resize((kOutDim / kQ8BlockElems) * kQ8BlockBytes);
    tmp_q8_bot_.resize(size_t(kMaxRows) * size_t(d_bot_ / kQ8BlockElems) * kQ8BlockBytes);
    tmp_q8_res_.resize(size_t(kMaxRows) * size_t(d_res_ / kQ8BlockElems) * kQ8BlockBytes);
    tmp_q8_fut_.resize(size_t(kHorizons) * size_t(r_fut_ / kQ8BlockElems) * kQ8BlockBytes);
    ctx_emb_.resize(size_t(d_bot_));
    h_buf_.resize(size_t(kMaxRows) * size_t(d_bot_));
    g_buf_.resize(size_t(kMaxRows) * size_t(d_bot_));
    r_buf_.resize(size_t(kMaxRows) * size_t(d_res_));
    s_hat_.resize(size_t(kMaxRows) * kOutDim);
    s_ctr_.resize(size_t(kMaxRows) * kOutDim);
    s_cal_.resize(size_t(kMaxRows) * kOutDim);
    p_row_.resize(size_t(kMaxRows) * kOutDim);

    loaded_ = true;
    return true;
}

void PsiBridgeV3::set_prefill_prior(const float *pf_prior_9984) {
    if (!loaded_ || !pf_prior_9984 || !w_pf_down_.data || !w_pf_up_.data) return;
    quantize_row_q8(pf_prior_9984, tmp_q8_9984_.data(), kOutDim);
    float pf32[32]{};
    linear_q8_st(w_pf_down_, tmp_q8_9984_.data(), nullptr, pf32, false);
    for (int i = 0; i < 32; ++i) pf32[i] = silu_f(pf32[i]);
    uint8_t pf32_q8[kQ8BlockBytes]{};
    quantize_row_q8(pf32, pf32_q8, 32);
    linear_q8_st(w_pf_up_, pf32_q8, nullptr, pf_ctx_emb_.data(), false);
    pf_ready_ = true;
}

void PsiBridgeV3::prepare_round(CpuPool &pool, const ggml_tensor *emb_weight,
                                std::span<const int> block_ids, int prev_tok,
                                const float *const z_ptrs[5], const ggml_fp16_t *c_anchor,
                                const float *r_fast_9984, const float *m_res_9984,
                                float *m_hat_out) {
    if (!loaded_) return;
    const int n_rows = std::clamp<int>(int(block_ids.size()), 1, kMaxRows);
    last_n_rows_ = n_rows;

    // 1. Build 7 * 2048 normalized inputs and quantize each row to Q8_0 in parallel across rows.
    const size_t x_row_q8 = size_t(7 * kHidden / kQ8BlockElems) * kQ8BlockBytes;
    struct PrepCtx {
        PsiBridgeV3 *self;
        const ggml_tensor *emb;
        const int *blk;
        int prev_tok;
        const float *const *z;
        size_t x_row_q8;
    } pctx{this, emb_weight, block_ids.data(), prev_tok, z_ptrs, x_row_q8};

    pool.run(size_t(n_rows), [](void *opaque, size_t r) {
        auto &c = *static_cast<PrepCtx *>(opaque);
        float *dst = c.self->x_in_f32_.data() + r * (7 * kHidden);
        for (int k = 0; k < 5; ++k) {
            rms_norm_f32(c.z[k] + r * kHidden, c.self->in_norms_[k].data(), dst + size_t(k) * kHidden, kHidden);
        }
        float raw_cur[kHidden], raw_prv[kHidden];
        const int tok_cur = c.blk[r];
        const int tok_prv = (r == 0) ? (c.prev_tok >= 0 ? c.prev_tok : tok_cur) : c.blk[r - 1];
        dequant_emb_row(c.emb, tok_cur, raw_cur, kHidden);
        dequant_emb_row(c.emb, tok_prv, raw_prv, kHidden);
        rms_norm_f32(raw_cur, c.self->in_norms_[5].data(), dst + 5 * kHidden, kHidden);
        rms_norm_f32(raw_prv, c.self->in_norms_[6].data(), dst + 6 * kHidden, kHidden);
        quantize_row_q8(dst, c.self->x_in_q8_.data() + r * c.x_row_q8, 7 * kHidden);
    }, &pctx);

    // 2. Context terms (shared across rows): w_ctx(c_anc) + w_hist(r_fast) + w_mres(m_res) + pf_ctx_emb_
    std::memcpy(ctx_emb_.data(), pf_ctx_emb_.data(), size_t(d_bot_) * sizeof(float));
    if (c_anchor) {
        rms_norm_f16_to_f32(c_anchor, ctx_norm_.data(), tmp_2048_.data(), kHidden);
        uint8_t ctx_q8[(kHidden / kQ8BlockElems) * kQ8BlockBytes];
        quantize_row_q8(tmp_2048_.data(), ctx_q8, kHidden);
        linear_q8_mt(pool, w_ctx_, ctx_q8, 1, nullptr, ctx_emb_.data(), /*add=*/true);
    }
    if (r_fast_9984) {
        quantize_row_q8(r_fast_9984, tmp_q8_9984_.data(), kOutDim);
        float h64[64]{};
        linear_q8_st(w_hist_down_, tmp_q8_9984_.data(), nullptr, h64, false);
        for (int i = 0; i < 64; ++i) h64[i] = silu_f(h64[i]);
        uint8_t h64_q8[2 * kQ8BlockBytes];
        quantize_row_q8(h64, h64_q8, 64);
        linear_q8_st(w_hist_up_, h64_q8, nullptr, ctx_emb_.data(), /*add=*/true);
    }
    if (m_res_9984) {
        quantize_row_q8(m_res_9984, tmp_q8_9984_.data(), kOutDim);
        float m64[64]{};
        linear_q8_st(w_mres_down_, tmp_q8_9984_.data(), nullptr, m64, false);
        for (int i = 0; i < 64; ++i) m64[i] = silu_f(m64[i]);
        uint8_t m64_q8[2 * kQ8BlockBytes];
        quantize_row_q8(m64, m64_q8, 64);
        linear_q8_st(w_mres_up_, m64_q8, nullptr, ctx_emb_.data(), /*add=*/true);
    }

    // 3. w_enc(x_in) -> h_buf_ [n_rows, d_bot]
    linear_q8_mt(pool, w_enc_, x_in_q8_.data(), n_rows, w_enc_bias_.data(), h_buf_.data(), false);
    const size_t bot_q8_stride = size_t(d_bot_ / kQ8BlockElems) * kQ8BlockBytes;
    const size_t res_q8_stride = size_t(d_res_ / kQ8BlockElems) * kQ8BlockBytes;

    for (int r = 0; r < n_rows; ++r) {
        float *hr = h_buf_.data() + size_t(r) * size_t(d_bot_);
        float *gr = g_buf_.data() + size_t(r) * size_t(d_bot_);
        const float *pe = pos_emb_.data() + size_t(r) * size_t(d_bot_);
        for (int d = 0; d < d_bot_; ++d) hr[d] += ctx_emb_[d] + pe[d];
        layer_norm_f32(hr, bot_norm_w_.data(), bot_norm_b_.data(), gr, d_bot_);
        for (int d = 0; d < d_bot_; ++d) gr[d] = silu_f(gr[d]);
        quantize_row_q8(gr, tmp_q8_bot_.data() + size_t(r) * bot_q8_stride, d_bot_);
    }

    // 4. Residual Block 1
    linear_q8_mt(pool, res1_fc1_, tmp_q8_bot_.data(), n_rows, res1_fc1_b_.data(), r_buf_.data(), false);
    for (int r = 0; r < n_rows; ++r) {
        float *rr = r_buf_.data() + size_t(r) * size_t(d_res_);
        layer_norm_f32(rr, res1_norm_w_.data(), res1_norm_b_.data(), rr, d_res_);
        for (int d = 0; d < d_res_; ++d) rr[d] = silu_f(rr[d]);
        quantize_row_q8(rr, tmp_q8_res_.data() + size_t(r) * res_q8_stride, d_res_);
    }
    linear_q8_mt(pool, res1_fc2_, tmp_q8_res_.data(), n_rows, res1_fc2_b_.data(), g_buf_.data(), /*add=*/true);
    for (int r = 0; r < n_rows; ++r)
        quantize_row_q8(g_buf_.data() + size_t(r) * size_t(d_bot_), tmp_q8_bot_.data() + size_t(r) * bot_q8_stride, d_bot_);

    // 5. Residual Block 2
    linear_q8_mt(pool, res2_fc1_, tmp_q8_bot_.data(), n_rows, res2_fc1_b_.data(), r_buf_.data(), false);
    for (int r = 0; r < n_rows; ++r) {
        float *rr = r_buf_.data() + size_t(r) * size_t(d_res_);
        layer_norm_f32(rr, res2_norm_w_.data(), res2_norm_b_.data(), rr, d_res_);
        for (int d = 0; d < d_res_; ++d) rr[d] = silu_f(rr[d]);
        quantize_row_q8(rr, tmp_q8_res_.data() + size_t(r) * res_q8_stride, d_res_);
    }
    linear_q8_mt(pool, res2_fc2_, tmp_q8_res_.data(), n_rows, res2_fc2_b_.data(), g_buf_.data(), /*add=*/true);
    for (int r = 0; r < n_rows; ++r)
        quantize_row_q8(g_buf_.data() + size_t(r) * size_t(d_bot_), tmp_q8_bot_.data() + size_t(r) * bot_q8_stride, d_bot_);

    // 6. Head 1: b_all [9984, d_bot]
    linear_q8_mt(pool, b_all_, tmp_q8_bot_.data(), n_rows, b_all_bias_.data(), s_hat_.data(), false);

    // 7. Center logits, compute calibrated s_cal & p_row, and exact incremental m_hat_out[0..n_rows-1]
    float layer_mhat[kLayers][kMaxRows]{};
    struct CalCtx {
        PsiBridgeV3 *self;
        int n_rows;
        const float *m_res;
        float (*layer_mhat)[kMaxRows];
    } cctx{this, n_rows, m_res_9984, layer_mhat};

    pool.run(size_t(kLayers), [](void *opaque, size_t l) {
        auto &c = *static_cast<CalCtx *>(opaque);
        const float ca = c.self->cal_a_[l];
        const float cb = c.self->cal_b_[l];
        const float *mr = c.m_res + l * kExperts;
        float surv_not[kExperts];
        for (int e = 0; e < kExperts; ++e) surv_not[e] = (mr[e] < 0.5f) ? 1.0f : 0.0f;
        for (int r = 0; r < c.n_rows; ++r) {
            const float *sh = c.self->s_hat_.data() + size_t(r) * kOutDim + l * kExperts;
            float *sc = c.self->s_ctr_.data() + size_t(r) * kOutDim + l * kExperts;
            float *sl = c.self->s_cal_.data() + size_t(r) * kOutDim + l * kExperts;
            float *pr = c.self->p_row_.data() + size_t(r) * kOutDim + l * kExperts;
            float sum = 0.0f;
            for (int e = 0; e < kExperts; ++e) sum += sh[e];
            const float mean = sum * (1.0f / float(kExperts));
            float mhat_l = 0.0f;
            for (int e = 0; e < kExperts; ++e) {
                const float ctr = sh[e] - mean;
                const float cal = ctr * ca + cb;
                const float p = sigmoid_f(cal);
                sc[e] = ctr;
                sl[e] = cal;
                pr[e] = p;
                if (surv_not[e] > 0.0f) {
                    mhat_l += p * surv_not[e];
                    surv_not[e] *= (1.0f - p);
                }
            }
            c.layer_mhat[l][r] = mhat_l;
        }
    }, &cctx);

    if (m_hat_out) {
        for (int r = 0; r < n_rows; ++r) {
            float tot = 0.0f;
            for (int l = 0; l < kLayers; ++l) tot += layer_mhat[l][r];
            m_hat_out[r] = tot;
        }
    }
}

void PsiBridgeV3::finalize_round(CpuPool &pool, int live_rows,
                                 const float *r_fast_9984, const float *r_slow_9984,
                                 const float *pf_prior_9984, const float *m_res_9984,
                                 float *p_union_out, float *p_fut_4x9984_out) {
    if (!loaded_) return;
    const int live = std::clamp(live_rows, 1, std::max(1, last_n_rows_));

    // 1. g_bar = mean(g[0..live-1]) -> w_fut_q -> [4, r_fut] -> LayerNorm + SiLU -> Q8_0
    std::vector<float> g_bar(size_t(d_bot_), 0.0f);
    const float inv_live = 1.0f / float(live);
    for (int r = 0; r < live; ++r) {
        const float *gr = g_buf_.data() + size_t(r) * size_t(d_bot_);
        for (int d = 0; d < d_bot_; ++d) g_bar[d] += gr[d] * inv_live;
    }
    quantize_row_q8(g_bar.data(), tmp_q8_bot_.data(), d_bot_);
    std::vector<float> q_all(size_t(kHorizons) * size_t(r_fut_));
    linear_q8_st(w_fut_q_, tmp_q8_bot_.data(), w_fut_q_b_.data(), q_all.data(), false);
    const size_t fut_q8_stride = size_t(r_fut_ / kQ8BlockElems) * kQ8BlockBytes;
    for (int h = 0; h < kHorizons; ++h) {
        float *qh = q_all.data() + size_t(h) * size_t(r_fut_);
        layer_norm_f32(qh, fut_q_norm_w_.data(), fut_q_norm_b_.data(), qh, r_fut_);
        for (int d = 0; d < r_fut_; ++d) qh[d] = silu_f(qh[d]);
        quantize_row_q8(qh, tmp_q8_fut_.data() + size_t(h) * fut_q8_stride, r_fut_);
    }

    // 2. Parallel across 39 layers: compute p_union[l, e], s_pool[l, e], and 4-horizon p_fut[h, l, e]
    struct FinCtx {
        PsiBridgeV3 *self;
        int live;
        size_t fut_q8_stride;
        const float *rf, *rs, *pf, *mr;
        float *p_union;
        float *p_fut;
    } fctx{this, live, fut_q8_stride, r_fast_9984, r_slow_9984, pf_prior_9984, m_res_9984, p_union_out, p_fut_4x9984_out};

    pool.run(size_t(kLayers), [](void *opaque, size_t l) {
        auto &c = *static_cast<FinCtx *>(opaque);
        const size_t base = l * kExperts;
        float s_pool[kExperts];
        for (int e = 0; e < kExperts; ++e) {
            float A = 0.0f;
            float smax = -1e30f;
            for (int r = 0; r < c.live; ++r) {
                const size_t off = size_t(r) * kOutDim + base + size_t(e);
                A += softplus_f(c.self->s_cal_[off]);
                const float sc = c.self->s_ctr_[off];
                if (sc > smax) smax = sc;
            }
            c.p_union[base + size_t(e)] = -std::expm1(-A);
            s_pool[e] = smax;
        }
        const auto &bf = c.self->b_fut_basis_;
        for (int h = 0; h < kHorizons; ++h) {
            const uint8_t *qh = c.self->tmp_q8_fut_.data() + size_t(h) * c.fut_q8_stride;
            const size_t hl = size_t(h) * kLayers + l;
            const float b_l   = c.self->bias_fut_layer_[hl];
            const float a_cur = c.self->fut_a_cur_[hl];
            const float a_ef  = c.self->fut_a_ef_[hl];
            const float a_es  = c.self->fut_a_es_[hl];
            const float a_pf  = c.self->fut_a_pf_[hl];
            const float a_mr  = c.self->fut_a_mres_[hl];
            float *out = c.p_fut + size_t(h) * kOutDim + base;
            for (int e = 0; e < kExperts; ++e) {
                float dot = 0.0f;
                ggml_vec_dot_q8_0_q8_0(bf.cols, &dot, 0, bf.data + (base + size_t(e)) * bf.row_bytes, 0, qh, 0, 1);
                const size_t idx = base + size_t(e);
                const float u = dot + b_l
                    + a_cur * s_pool[e]
                    + a_ef * (c.rf ? c.rf[idx] : 0.0f)
                    + a_es * (c.rs ? c.rs[idx] : 0.0f)
                    + a_pf * (c.pf ? c.pf[idx] : 0.0f)
                    + a_mr * (c.mr ? c.mr[idx] : 0.0f);
                out[e] = sigmoid_f(u);
            }
        }
    }, &fctx);
}


void PsiBridgeV3::export_metal_view(PsiMetalWeightsView &wv) const {
    std::memset(&wv, 0, sizeof(wv));
    wv.d_bot = d_bot_;
    wv.d_res = d_res_;
    wv.r_fut = r_fut_;
    wv.n_horizons = n_horizons_;

    wv.w_enc       = w_enc_.data;
    wv.w_ctx       = w_ctx_.data;
    wv.w_hist_down = w_hist_down_.data;
    wv.w_hist_up   = w_hist_up_.data;
    wv.w_mres_down = w_mres_down_.data;
    wv.w_mres_up   = w_mres_up_.data;
    wv.res1_fc1    = res1_fc1_.data;
    wv.res1_fc2    = res1_fc2_.data;
    wv.res2_fc1    = res2_fc1_.data;
    wv.res2_fc2    = res2_fc2_.data;
    wv.b_all       = b_all_.data;
    wv.w_fut_q     = w_fut_q_.data;
    wv.b_fut_basis = b_fut_basis_.data;

    for (int k = 0; k < 7; ++k) wv.in_norms[k] = in_norms_[k].data();
    wv.ctx_norm       = ctx_norm_.data();
    wv.pos_emb        = pos_emb_.data();
    wv.w_enc_bias     = w_enc_bias_.data();
    wv.bot_norm_w     = bot_norm_w_.data();
    wv.bot_norm_b     = bot_norm_b_.data();
    wv.res1_fc1_b     = res1_fc1_b_.data();
    wv.res1_norm_w    = res1_norm_w_.data();
    wv.res1_norm_b    = res1_norm_b_.data();
    wv.res1_fc2_b     = res1_fc2_b_.data();
    wv.res2_fc1_b     = res2_fc1_b_.data();
    wv.res2_norm_w    = res2_norm_w_.data();
    wv.res2_norm_b    = res2_norm_b_.data();
    wv.res2_fc2_b     = res2_fc2_b_.data();
    wv.b_all_bias     = b_all_bias_.data();
    wv.cal_a          = cal_a_.data();
    wv.cal_b          = cal_b_.data();
    wv.w_fut_q_b      = w_fut_q_b_.data();
    wv.fut_q_norm_w   = fut_q_norm_w_.data();
    wv.fut_q_norm_b   = fut_q_norm_b_.data();
    wv.bias_fut_layer = bias_fut_layer_.data();
    wv.fut_a_cur      = fut_a_cur_.data();
    wv.fut_a_ef       = fut_a_ef_.data();
    wv.fut_a_es       = fut_a_es_.data();
    wv.fut_a_pf       = fut_a_pf_.data();
    wv.fut_a_mres     = fut_a_mres_.data();
}

void PsiBridgeV3::fill_metal_raw_inputs(const ggml_tensor *emb_weight, std::span<const int> block_ids,
                                        int prev_tok, const float *const z_ptrs[5], float *dst_raw_in) {
    const int n_rows = std::clamp<int>(int(block_ids.size()), 1, kMaxRows);
    for (int r = 0; r < n_rows; ++r) {
        float *dst = dst_raw_in + size_t(r) * (7 * kHidden);
        for (int k = 0; k < 5; ++k) {
            std::memcpy(dst + size_t(k) * kHidden, z_ptrs[k] + size_t(r) * kHidden, kHidden * sizeof(float));
        }
        const int tok_cur = block_ids[r];
        dequant_emb_row(emb_weight, tok_cur, dst + 5 * kHidden, kHidden);
        if (r == 0) {
            const int tok_prv = (prev_tok >= 0) ? prev_tok : tok_cur;
            if (tok_prv == tok_cur) {
                std::memcpy(dst + 6 * kHidden, dst + 5 * kHidden, kHidden * sizeof(float));
            } else {
                dequant_emb_row(emb_weight, tok_prv, dst + 6 * kHidden, kHidden);
            }
        } else {
            const float *prev_cur = (dst_raw_in + size_t(r - 1) * (7 * kHidden)) + 5 * kHidden;
            std::memcpy(dst + 6 * kHidden, prev_cur, kHidden * sizeof(float));
        }
    }
}

} // namespace qwenedge::native::metal
