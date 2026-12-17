#include "auto_plan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace qwenedge::native {

namespace {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr double kMiB = 1024.0 * 1024.0;

struct DecodeRoundCost {
    double kv_ms = 0.0;
    double moe_ms = 0.0;
    double miss_kv = 0.0;
    double uniq_pages = 0.0;
    double page_ms = 0.0;
};

uint64_t decode_io_headroom_capped(uint64_t m_kv_bytes, uint64_t h_bytes, uint64_t budget_limit_bytes,
                                   bool user_specified_budget) {
    if (user_specified_budget) return 0;
    const uint64_t cold = m_kv_bytes > h_bytes ? (m_kv_bytes - h_bytes) : 0;
    const uint64_t io_cap = std::min<uint64_t>(uint64_t{384} << 20, budget_limit_bytes / 16);
    return std::min<uint64_t>(metal_decode_io_headroom_bytes(size_t(cold), size_t(h_bytes)), io_cap);
}

DecodeRoundCost estimate_decode_round_ms(uint64_t m_kv_bytes, uint64_t h_bytes, uint64_t kv_row_bytes,
                                         uint64_t avg_dyn_expert_bytes, int tokens, int qsa_layers,
                                         int dyn_layers, int pinned_layers, int total_experts, int s_dec,
                                         int top_k, int verify_rows, double b_ssd_seq, double b_ssd_rand) {
    DecodeRoundCost out{};
    const double total_pages = std::max(1.0, double(tokens) / 4.0);
    out.uniq_pages = std::min(total_pages, 512.0 * (1.0 + 0.18 * double(verify_rows - 1)));
    const double page_bytes = double(kv_row_bytes) * 4.0;
    out.page_ms = page_bytes / (b_ssd_rand / 1000.0);

    const double f_kv = std::min(1.0, double(h_bytes) / double(std::max<uint64_t>(1, m_kv_bytes)));
    out.miss_kv = (1.0 - f_kv) / (1.0 + 12.0 * std::pow(f_kv, 0.55));
    out.kv_ms = double(qsa_layers) * out.uniq_pages * out.miss_kv * out.page_ms;

    if (total_experts > 0) {
        const double r_moe = std::min(1.0, double(s_dec) / double(total_experts));
        const double miss_moe = 0.65 * std::pow(1.0 - r_moe, 3.7);
        const double uniq_moe =
            std::min(double(total_experts), double(top_k) * (1.0 + 0.30 * double(verify_rows - 1)));
        const double t_cold = (uniq_moe * miss_moe * double(avg_dyn_expert_bytes)) / (b_ssd_seq / 1000.0);
        const double t_hide = 0.24 + 0.10 * r_moe;
        out.moe_ms = double(dyn_layers) * (std::max(0.0, t_cold - t_hide) + 0.18 * t_cold) +
                     (pinned_layers > 0 ? 0.0 : 1.5);
    }
    return out;
}

} // namespace

size_t metal_decode_io_headroom_bytes(size_t cold_bytes, size_t host_budget_bytes) {
    // Leave room for the cold archive when it fits. When a large pinned hot KV
    // cache is already configured (>= 1 GiB), reduce redundant OS-cache reserve
    // so Decode retains high resident expert slots without idle memory headroom.
    const size_t cap_headroom =
        host_budget_bytes >= (size_t{1536} << 20)
            ? (size_t{512} << 20)
            : (size_t{1536} << 20) - std::min(size_t{1024} << 20, host_budget_bytes / 2);
    return std::min(cap_headroom, cold_bytes);
}

MetalDecodeKvPlan solve_metal_decode_kv(const MetalDecodeKvInput &in) {
    MetalDecodeKvPlan out{};
    out.kv_host_mb = std::max(0, in.cur_kv_host_mb);
    out.est_decode_slots = std::max(0, in.min_decode_slots);
    if (in.actual_tokens <= 0 || in.qsa_layers <= 0 || in.total_layers <= 0 || in.kv_row_bytes == 0 ||
        in.total_decode_budget_bytes == 0)
        return out;

    const double b_ssd_seq = (in.ssd_seq_gbps > 0.0 ? in.ssd_seq_gbps : 5.5) * kGiB;
    const double b_ssd_rand = (in.ssd_rand_gbps > 0.0 ? in.ssd_rand_gbps : 2.6) * kGiB;

    const uint64_t m_kv_actual = uint64_t(in.qsa_layers) * in.kv_row_bytes * uint64_t(in.actual_tokens);
    const int m_kv_actual_mb = std::max(1, int((m_kv_actual + (uint64_t{1} << 20) - 1) >> 20));
    const int total_experts = std::max(0, in.experts_per_layer);
    const int dyn_layers = std::max(1, in.total_layers - std::max(0, in.pinned_layers));
    const uint64_t per_slot =
        total_experts > 0 ? uint64_t(dyn_layers) * std::max<uint64_t>(1, in.avg_dyn_expert_bytes) : 0;
    const int verify_rows = std::max(1, in.verify_rows);
    const int top_k = std::max(1, in.top_k);

    const int cur_mb = std::max(0, in.cur_kv_host_mb);
    const int h_budget_cap_mb = int((in.total_decode_budget_bytes * 65 / 100) >> 20);
    const int h_aligned_actual = std::max(64, ((m_kv_actual_mb + 63) / 64) * 64);
    const int h_max_mb = std::max(cur_mb, std::min(h_aligned_actual, h_budget_cap_mb));

    std::vector<int> cands;
    cands.push_back(cur_mb);
    const int first_step = ((cur_mb + 63) / 64) * 64;
    for (int h = std::max(64, first_step); h <= h_max_mb; h += 64) {
        if (h > cur_mb) cands.push_back(h);
    }
    if (m_kv_actual_mb > cur_mb && m_kv_actual_mb <= h_max_mb &&
        std::find(cands.begin(), cands.end(), m_kv_actual_mb) == cands.end()) {
        cands.push_back(m_kv_actual_mb);
    }

    double best_score = std::numeric_limits<double>::infinity();
    const double page_bytes = double(in.kv_row_bytes) * 4.0;
    const double f_pre = std::min(1.0, double(uint64_t(cur_mb) << 20) / double(std::max<uint64_t>(1, m_kv_actual)));
    const double miss_pre = (1.0 - f_pre) / (1.0 + 12.0 * std::pow(f_pre, 0.55));
    const double avg_accept = verify_rows > 1 ? std::min(double(verify_rows) * 0.725, 5.8) : 1.0;
    const double n_rounds_horizon = 512.0 / avg_accept;

    for (int h_mb : cands) {
        const uint64_t h_bytes = uint64_t(h_mb) << 20;
        const uint64_t headroom =
            decode_io_headroom_capped(m_kv_actual, h_bytes, in.budget_limit_bytes, in.user_specified_budget);
        if (in.total_decode_budget_bytes < h_bytes + headroom) continue;
        const uint64_t rem_for_pool = in.total_decode_budget_bytes - h_bytes - headroom;
        if (total_experts > 0 && rem_for_pool < uint64_t(std::max(0, in.min_decode_slots)) * per_slot) continue;

        const int s_dec =
            total_experts > 0 ? std::max(in.min_decode_slots, std::min(total_experts, int(rem_for_pool / per_slot))) : 0;

        const DecodeRoundCost cost = estimate_decode_round_ms(
            m_kv_actual, h_bytes, in.kv_row_bytes, in.avg_dyn_expert_bytes, in.actual_tokens, in.qsa_layers,
            dyn_layers, in.pinned_layers, total_experts, s_dec, top_k, verify_rows, b_ssd_seq, b_ssd_rand);

        // One-time resize + cold-fill warmup cost of newly added [H_pre, H_dec] slots
        // that were not populated for free during Prefill store_layer(), amortized over Decode.
        double t_cold_fill_round_ms = 0.0;
        if (h_mb > cur_mb) {
            const double delta_hit = std::max(0.0, miss_pre - cost.miss_kv);
            const double new_slot_pages = double(uint64_t(h_mb - cur_mb) << 20) / page_bytes;
            const double cf_pages = std::min(new_slot_pages, double(in.qsa_layers) * cost.uniq_pages * delta_hit * 18.0);
            t_cold_fill_round_ms = (25.0 + cf_pages * cost.page_ms) / n_rounds_horizon;
        }

        const double score = cost.kv_ms + t_cold_fill_round_ms + cost.moe_ms + 0.0001 * double(h_mb);
        if (score < best_score) {
            best_score = score;
            out.kv_host_mb = h_mb;
            out.est_decode_slots = s_dec;
            out.est_kv_ms = cost.kv_ms + t_cold_fill_round_ms;
            out.est_moe_ms = cost.moe_ms;
        }
    }
    return out;
}

MetalAutoPlan solve_metal_kv_ubatch(const MetalAutoPlanInput &in) {
    MetalAutoPlan out{};
    const int fallback_u = in.explicit_ubatch > 0 ? in.explicit_ubatch : 2048;
    const int fallback_h = in.explicit_kv_host_mb >= 0 ? in.explicit_kv_host_mb : 256;
    out.ubatch = fallback_u;
    out.kv_host_mb = fallback_h;
    out.est_decode_kv_host_mb = fallback_h;

    if (in.context <= 0 || in.total_layers <= 0 || in.qsa_layers <= 0 || in.kv_row_bytes == 0)
        return out;

    const uint64_t startup_res = in.user_specified_budget ? (uint64_t{192} << 20) : (uint64_t{256} << 20);
    const double avail_gib = double(in.budget_limit_bytes + startup_res) / kGiB;

    // Conservative Apple Silicon Metal priors (overridable via SavedTuneProfile).
    const double b_ssd_seq = (in.ssd_seq_gbps > 0.0 ? in.ssd_seq_gbps : 5.5) * kGiB;
    const double b_ssd_rand = (in.ssd_rand_gbps > 0.0 ? in.ssd_rand_gbps : 2.6) * kGiB;
    const double gpu_tps_2048 =
        in.gpu_prefill_tps > 0.0 ? in.gpu_prefill_tps : (avail_gib <= 10.5 ? 1450.0 : 2050.0);

    const uint64_t m_kv_full = uint64_t(in.qsa_layers) * in.kv_row_bytes * uint64_t(in.context);
    const int m_kv_full_mb = std::max(1, int((m_kv_full + (uint64_t{1} << 20) - 1) >> 20));
    constexpr uint64_t kKvMetaBytes = uint64_t{32} << 20;
    const uint64_t kv_reserve_bytes = in.user_specified_budget ? uint64_t{0} : (uint64_t{128} << 20);
    // Leave 128 MiB safety margin above analytical prefill peak so Layer-0 pin=1 survives
    // minor GGML scratch / Metal alignment variance.
    constexpr uint64_t kPrefillSafetyMargin = uint64_t{128} << 20;
    constexpr uint64_t kDecodeCushionBytes = uint64_t{64} << 20;
    const int total_experts = std::max(0, in.experts_per_layer);
    const int verify_rows = std::max(1, in.verify_rows);
    const int top_k = std::max(1, in.top_k);

    auto prefill_act_bytes = [&](int u, int chunks) -> uint64_t {
        const double h_scale =
            double(std::max(1, in.hidden) * std::max(1, in.hc)) / (2048.0 * 4.0);
        double mb = 0.0;
        if (chunks <= 1) {
            mb = (50.0 + 0.20 * double(u)) * h_scale;
        } else if (u <= 2048) {
            mb = (400.0 + 160.0 * double(chunks) * (double(u) / 2048.0)) * h_scale;
        } else {
            mb = (520.0 + 540.0 * double(chunks) * (double(u) / 4096.0)) * h_scale;
        }
        return uint64_t(std::max(0.0, mb) * kMiB);
    };

    auto staging_bytes = [&](int cap) -> uint64_t {
        if (total_experts <= 0 || cap >= total_experts) return 0;
        const int guar = cap > 0 ? std::min(cap, std::max(64, cap - 48)) : 0;
        const int cold = std::min(total_experts, ((total_experts - guar + 31) / 32) * 32);
        return uint64_t(2) * uint64_t(cold) * in.max_dyn_expert_bytes;
    };

    auto resident_bytes = [&](int cap, bool pin1) -> uint64_t {
        if (total_experts <= 0) return 0;
        if (pin1 && in.total_layers > 1) {
            return in.layer0_expert_bytes +
                   uint64_t(in.total_layers - 1) * uint64_t(cap) * in.avg_dyn_expert_bytes;
        }
        return uint64_t(in.total_layers) * uint64_t(cap) * in.avg_dyn_expert_bytes;
    };

    struct Eval {
        bool valid = false;
        int u = 2048;
        int chunks = 1;
        int h_mb = 256;
        int h_dec_mb = 256;
        int s_pre = 0;
        int s_dec = 0;
        bool pin1 = false;
        double score_ms = std::numeric_limits<double>::infinity();
    };

    auto eval_pair = [&](int u, int chunks, int h_mb, bool allow_no_staging) -> Eval {
        Eval e{};
        e.u = u;
        e.h_mb = h_mb;
        const int step = std::min(in.context, u);
        if (step <= 0 || chunks <= 0) return e;

        e.chunks = chunks;
        const int g_rows = step * chunks;

        const uint64_t fixed_base = kv_reserve_bytes + in.state_bytes + kKvMetaBytes;
        const uint64_t h_bytes = uint64_t(std::max(0, h_mb)) << 20;
        const uint64_t prefill_graph =
            uint64_t(2) * in.kv_row_bytes * uint64_t(in.context) + prefill_act_bytes(step, chunks);
        const uint64_t decode_graph =
            uint64_t((96.0 + 0.08 * (double(in.context) / 1024.0) + (u > 2048 ? 100.0 : 0.0)) * kMiB);

        const uint64_t total_fixed = fixed_base + h_bytes + prefill_graph + kPrefillSafetyMargin;
        if (in.remaining_budget_bytes < total_fixed) {
            if (!allow_no_staging || in.remaining_budget_bytes + kPrefillSafetyMargin < total_fixed) return e;
        }
        const uint64_t avail_after_base =
            in.remaining_budget_bytes > fixed_base ? (in.remaining_budget_bytes - fixed_base) : 0;
        const uint64_t pre_rem =
            in.remaining_budget_bytes > total_fixed ? (in.remaining_budget_bytes - total_fixed) : 0;

        bool pin1 = false;
        int s_pre = -1;
        if (total_experts <= 0) {
            pin1 = true;
            s_pre = 0;
        } else {
            // Try Layer-0 full pin (pin=1) first, matching MetalExperts::MetalExperts.
            if (in.total_layers > 1) {
                for (int s = total_experts; s >= 1; --s) {
                    if (resident_bytes(s, true) + staging_bytes(s) <= pre_rem) {
                        pin1 = true;
                        s_pre = s;
                        break;
                    }
                }
            }
            if (s_pre < 0) {
                for (int s = total_experts - 1; s >= 0; --s) {
                    if (resident_bytes(s, false) + staging_bytes(s) <= pre_rem) {
                        pin1 = false;
                        s_pre = s;
                        break;
                    }
                }
            }
            if (s_pre < 0 && allow_no_staging) {
                s_pre = 0;
                pin1 = false;
            }
            if (s_pre < 0) return e;
        }

        int h_dec_mb = h_mb;
        int s_dec = s_pre;
        double t_kv_ms = 0.0;
        double t_moe_ms = 0.0;
        const bool can_expand_kv = in.dynamic_decode_kv && in.explicit_kv_host_mb < 0;
        const uint64_t dec_fixed = (pin1 ? in.layer0_expert_bytes : 0) + decode_graph + kDecodeCushionBytes;
        const uint64_t dec_pie = avail_after_base > dec_fixed ? (avail_after_base - dec_fixed) : 0;

        if (can_expand_kv) {
            MetalDecodeKvInput d_in{};
            d_in.total_decode_budget_bytes = dec_pie;
            d_in.budget_limit_bytes = in.budget_limit_bytes;
            d_in.avg_dyn_expert_bytes = in.avg_dyn_expert_bytes;
            d_in.kv_row_bytes = in.kv_row_bytes;
            d_in.actual_tokens = in.context;
            d_in.qsa_layers = in.qsa_layers;
            d_in.total_layers = in.total_layers;
            d_in.pinned_layers = pin1 ? 1 : 0;
            d_in.experts_per_layer = total_experts;
            d_in.min_decode_slots = s_pre;
            d_in.cur_kv_host_mb = h_mb;
            d_in.top_k = top_k;
            d_in.verify_rows = verify_rows;
            d_in.user_specified_budget = in.user_specified_budget;
            d_in.ssd_seq_gbps = in.ssd_seq_gbps;
            d_in.ssd_rand_gbps = in.ssd_rand_gbps;
            const auto d_plan = solve_metal_decode_kv(d_in);
            h_dec_mb = d_plan.kv_host_mb;
            s_dec = d_plan.est_decode_slots;
            t_kv_ms = d_plan.est_kv_ms;
            t_moe_ms = d_plan.est_moe_ms;
        } else {
            const int dyn_layers = std::max(1, in.total_layers - (pin1 ? 1 : 0));
            if (total_experts > 0) {
                const uint64_t headroom =
                    decode_io_headroom_capped(m_kv_full, h_bytes, in.budget_limit_bytes, in.user_specified_budget);
                const uint64_t dec_deduct =
                    h_bytes + (pin1 ? in.layer0_expert_bytes : 0) + decode_graph + headroom + kDecodeCushionBytes;
                const uint64_t dec_rem = avail_after_base > dec_deduct ? (avail_after_base - dec_deduct) : 0;
                const uint64_t per_slot = uint64_t(dyn_layers) * std::max<uint64_t>(1, in.avg_dyn_expert_bytes);
                s_dec = std::max(s_pre, std::min(total_experts, int(dec_rem / per_slot)));
            }
            const DecodeRoundCost cost = estimate_decode_round_ms(
                m_kv_full, h_bytes, in.kv_row_bytes, in.avg_dyn_expert_bytes, in.context, in.qsa_layers,
                dyn_layers, pin1 ? 1 : 0, total_experts, s_dec, top_k, verify_rows, b_ssd_seq, b_ssd_rand);
            t_kv_ms = cost.kv_ms;
            t_moe_ms = cost.moe_ms;
        }

        // Guardrail for auto u=4096: wide prefill adds +1.15 GiB prefill graph and +180 MiB decode/feature
        // overhead, so only auto-select u=4096 on >=12 GiB budgets with 4-chunk grouping and ample Decode pool.
        if (in.explicit_ubatch == 0 && u > 2048) {
            if (chunks < 4 || avail_gib < 12.0 || (total_experts > 0 && s_dec < std::min(104, total_experts))) return e;
        }

        const double t_dec_ms = 42.0 + t_kv_ms + t_moe_ms;

        // Prefill 4-layer aligned Roofline model (ms per token).
        const double f_kv = std::min(1.0, double(h_bytes) / double(std::max<uint64_t>(1, m_kv_full)));
        const double gemm_eff = u <= 512 ? 0.65 : (u <= 1024 ? 0.85 : (u <= 2048 ? 1.00 : 1.08));
        const double gpu_tps_u = gpu_tps_2048 * gemm_eff / (1.0 + 0.14 * (double(in.context) / 1048576.0));
        const double block_layers = double(in.total_layers) / double(std::max(1, in.qsa_layers));
        const double t_gpu_blk_s = (block_layers / double(in.total_layers)) * (double(g_rows) / gpu_tps_u);
        const double cold_exp_per_layer =
            total_experts > 0 ? double(total_experts - s_pre) * double(in.avg_dyn_expert_bytes) : 0.0;
        const double kv_1l_bytes =
            (0.5 * double(in.context) * (1.0 - f_kv) + double(g_rows)) * double(in.kv_row_bytes);
        // Concurrent KV sequential read + async writeback + MoE cold expert read shares SSD bandwidth.
        const double b_pre_io = b_ssd_seq * 0.62;
        const double t_io_blk_s = (block_layers * cold_exp_per_layer + kv_1l_bytes) / b_pre_io;
        // Explicit Layer-0 pin=1 -> pin=0 cliff penalty (exposed every group because Layer 0 has no prior GPU layer).
        const double t_pin0_penalty_s =
            (total_experts > 0 && !pin1) ? (double(in.layer0_expert_bytes) / b_ssd_seq) : 0.0;
        const double t_group_s =
            double(in.qsa_layers) *
                (std::max(t_gpu_blk_s, t_io_blk_s) + 0.08 * std::min(t_gpu_blk_s, t_io_blk_s)) +
            t_pin0_penalty_s;
        const double t_pre_ms_per_tok = (t_group_s / double(g_rows)) * 1000.0;

        // End-to-end joint objective: representative prefill (0.5 * ctx, min 4096) + 1024 decode tokens.
        const double n_pre = std::max(4096.0, 0.5 * double(in.context));
        const double avg_accept = verify_rows > 1 ? std::min(double(verify_rows) * 0.725, 5.8) : 1.0;
        const double n_dec_rounds = 1024.0 / avg_accept;
        e.valid = true;
        e.h_dec_mb = h_dec_mb;
        e.s_pre = s_pre;
        e.s_dec = s_dec;
        e.pin1 = pin1;
        // Tiny memory-efficiency tie-breaker (0.01 ms per MiB) avoids spending +500 MiB for negligible latency delta.
        e.score_ms = n_pre * t_pre_ms_per_tok + n_dec_rounds * t_dec_ms + 0.01 * double(h_mb);
        return e;
    };

    std::vector<int> u_cands;
    if (in.explicit_ubatch > 0) {
        u_cands.push_back(in.explicit_ubatch);
    } else {
        for (int u : {512, 1024, 2048, 4096}) {
            if (u == 4096 && !in.supports_wide_4096) continue;
            if (u > in.context && !u_cands.empty()) continue;
            u_cands.push_back(u);
        }
        if (u_cands.empty()) u_cands.push_back(std::min(in.context, 2048));
    }

    std::vector<int> h_cands;
    if (in.explicit_kv_host_mb >= 0) {
        h_cands.push_back(in.explicit_kv_host_mb);
    } else if (in.dynamic_decode_kv) {
        // Search across both compact Prefill hot caches (freeing Prefill expert slots when
        // Prefill is I/O-constrained, e.g. 1M) and larger warm caches (avoiding Decode cold-fill
        // when Prefill is already compute-bound, e.g. 272K).
        if (m_kv_full_mb <= 512) {
            h_cands.push_back(std::max(16, m_kv_full_mb));
        } else {
            for (int h : {256, 384, 512, 768, 1024, 1536, 2048}) {
                if (h <= m_kv_full_mb) h_cands.push_back(h);
            }
        }
    } else {
        const int h_max_auto = avail_gib >= 28.0 ? 6144 : (avail_gib >= 20.0 ? 4096 : 2048);
        const int h_aligned_full = std::max(64, ((m_kv_full_mb + 63) / 64) * 64);
        const int h_cap = std::min(h_aligned_full, h_max_auto);
        if (m_kv_full_mb < 64) {
            h_cands.push_back(std::max(16, m_kv_full_mb));
        } else {
            for (int h = 64; h <= h_cap; h += 64) h_cands.push_back(h);
            if (m_kv_full_mb < h_cap && m_kv_full_mb >= 64 &&
                std::find(h_cands.begin(), h_cands.end(), m_kv_full_mb) == h_cands.end()) {
                h_cands.push_back(m_kv_full_mb);
            }
        }
    }

    Eval best{};
    for (bool allow_no_staging : {false, true}) {
        for (int u : u_cands) {
            const int step = std::min(in.context, u);
            const bool fits_last = !in.draft_dflash2 || (in.draft_window <= 1) || (step >= in.draft_window - 1);
            std::vector<int> chunk_cands;
            if (step >= 256 && step <= 4096 && fits_last) {
                const int max_ctx_c = std::max(1, in.context / step);
                for (int c : {1, 2, 4}) {
                    if (c > max_ctx_c) continue;
                    if (step > 2048 && c > 2 && in.budget_limit_bytes < 14'000'000'000ull && in.explicit_ubatch > 0)
                        continue;
                    chunk_cands.push_back(c);
                }
            }
            if (chunk_cands.empty()) chunk_cands.push_back(1);
            for (int c : chunk_cands) {
                for (int h : h_cands) {
                    const Eval cand = eval_pair(u, c, h, allow_no_staging);
                    if (!cand.valid) continue;
                    if (!best.valid || cand.score_ms < best.score_ms) best = cand;
                }
            }
        }
        if (best.valid) break;
    }

    if (best.valid) {
        out.ubatch = best.u;
        out.kv_host_mb = best.h_mb;
        out.est_decode_kv_host_mb = best.h_dec_mb;
        out.est_chunks = best.chunks;
        out.est_prefill_slots = best.s_pre;
        out.est_decode_slots = best.s_dec;
        out.est_pin1 = best.pin1;
    }
    return out;
}

} // namespace qwenedge::native
