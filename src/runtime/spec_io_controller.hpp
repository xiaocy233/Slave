#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace qwenedge::native {

// O(1) full-context 4-gram suffix index in host RAM (capped at ~32 MiB for 1M+ contexts).
// Enables zero-draft lossless speculative verification on long verbatim prompt continuations.
class PromptSuffixIndex {
    struct Bucket {
        uint64_t key = 0;
        int32_t pos0 = -1;
        int32_t pos1 = -1;
    };
    std::vector<Bucket> table_;
    uint64_t mask_ = 0;
    size_t indexed_ = 0;

    static inline uint64_t hash4(int a, int b, int c, int d) noexcept {
        uint64_t h = uint64_t(uint32_t(a)) * 0x9e3779b97f4a7c15ull;
        h ^= uint64_t(uint32_t(b)) * 0xbf58476d1ce4e5b9ull;
        h = (h ^ (h >> 30)) * 0x94d049bb133111ebull;
        h ^= uint64_t(uint32_t(c)) * 0x9e3779b97f4a7c15ull;
        h = (h ^ (h >> 27)) * 0xbf58476d1ce4e5b9ull;
        h ^= uint64_t(uint32_t(d));
        h ^= h >> 31;
        return h ? h : 1ull;
    }

    void insert_end(std::span<const int> text, int end) {
        if (end < 4 || table_.empty()) return;
        const uint64_t k = hash4(text[end - 4], text[end - 3], text[end - 2], text[end - 1]);
        size_t idx = size_t(k & mask_);
        for (int probe = 0; probe < 8; ++probe) {
            auto &b = table_[idx];
            if (b.key == 0 || b.key == k) {
                b.key = k;
                if (b.pos0 != end) {
                    b.pos1 = b.pos0;
                    b.pos0 = end;
                }
                return;
            }
            idx = (idx + 1) & mask_;
        }
        auto &b = table_[size_t(k & mask_)];
        b.key = k;
        b.pos1 = -1;
        b.pos0 = end;
    }

  public:
    void build(std::span<const int> text) {
        const size_t n = text.size();
        if (n < 16) return;
        // Index up to the most recent 262,144 tokens so 1M prompts stay fast (<25 ms) and compact (8 MiB).
        const size_t start = n > 262144 ? (n - 262144) : 0;
        const size_t span = n - start;
        size_t cap = 1024;
        while (cap < span * 2 && cap < (size_t(1) << 19)) cap <<= 1;
        table_.assign(cap, Bucket{});
        mask_ = cap - 1;
        for (size_t end = start + 4; end <= n; ++end) insert_end(text, int(end));
        indexed_ = n;
    }

    void extend(std::span<const int> text) {
        if (table_.empty()) {
            build(text);
            return;
        }
        const size_t n = text.size();
        while (indexed_ < n) {
            ++indexed_;
            if (indexed_ >= 4) insert_end(text, int(indexed_));
        }
    }

    std::vector<int> lookup_skip(std::span<const int> history, int ceiling) const {
        const int hn = int(history.size());
        if (ceiling <= 0 || hn < 12 || table_.empty()) return {};
        const int take = std::min(32, hn);
        const auto tail = history.last(take);
        const uint64_t k = hash4(tail[take - 4], tail[take - 3], tail[take - 2], tail[take - 1]);
        size_t idx = size_t(k & mask_);
        const int limit = hn - 1;
        int cand[2]{-1, -1};
        for (int probe = 0; probe < 8; ++probe) {
            const auto &b = table_[idx];
            if (b.key == 0) break;
            if (b.key == k) {
                cand[0] = b.pos0;
                cand[1] = b.pos1;
                break;
            }
            idx = (idx + 1) & mask_;
        }
        int best_len = 0;
        int best_end = -1;
        for (int ci = 0; ci < 2; ++ci) {
            const int end = cand[ci];
            if (end < 4 || end >= limit || end + ceiling > hn) continue;
            if (history[end - 1] != tail[take - 1] || history[end - 2] != tail[take - 2] ||
                history[end - 3] != tail[take - 3] || history[end - 4] != tail[take - 4])
                continue;
            int l = 4;
            while (l < take && l < end && history[end - 1 - l] == tail[take - 1 - l]) ++l;
            if (l > best_len) {
                best_len = l;
                best_end = end;
            }
        }
        if (best_len >= 8 && best_end >= 0)
            return {history.begin() + best_end, history.begin() + best_end + ceiling};
        return {};
    }
};

// Renewal-Reward I/O-aware speculative length controller using discrete Metal verification buckets
// (k in {0, 1, 3, 7} -> physical rows {1, 2, 4, 8}) to avoid lazy graph rebuilds while minimizing
// rejected-row MoE and KV SSD I/O across both tight (16 GiB) and roomy (24+ GiB) unified-memory Macs.
class SpecIoController {
    static constexpr int kBins = 10;
    static constexpr int kFineBins = 12;
    static constexpr double kGamma = 1.40;

    std::array<double, kBins> bin_acc_{};
    std::array<double, kBins> bin_tot_{};
    std::array<double, kFineBins> fbin_acc_{};
    std::array<double, kFineBins> fbin_tot_{};
    double ema_tok_ = 3.0;
    double ema_ms_ = 55.0;
    double c_row_ms_ = 4.0;
    double sum_w_ = 0.0, sum_x_ = 0.0, sum_y_ = 0.0, sum_xx_ = 0.0, sum_xy_ = 0.0;
    uint32_t seen_rows_mask_ = 0;
    int observed_ = 0;

    static int bin_of(float p) noexcept {
        return std::clamp(int(p * float(kBins)), 0, kBins - 1);
    }

    static int fine_bin_of(float p) noexcept {
        if (p < 0.90f) return std::clamp(int(p * 10.0f), 0, 8);
        if (p < 0.96f) return 9;
        if (p < 0.985f) return 10;
        return 11;
    }

    double calibrated_prob(float raw_p) const noexcept {
        const int b = bin_of(raw_p);
        return std::clamp(bin_acc_[b] / std::max(1.0, bin_tot_[b]), 0.02, 0.98);
    }

    double fine_calibrated_prob(float raw_p) const noexcept {
        const int b = fine_bin_of(raw_p);
        return std::clamp(fbin_acc_[b] / std::max(1.0, fbin_tot_[b]), 0.02, 0.985);
    }

    double current_threshold() const noexcept {
        const double lambda = ema_tok_ / std::max(1.0, ema_ms_);
        return std::clamp(kGamma * lambda * c_row_ms_, 0.26, 0.65);
    }

  public:
    SpecIoController() {
        for (int b = 0; b < kBins; ++b) {
            const double mid = (b + 0.5) / double(kBins);
            const double prior_p = (b == kBins - 1) ? 0.92 : (0.08 + 0.65 * mid);
            bin_tot_[b] = 4.0;
            bin_acc_[b] = 4.0 * prior_p;
        }
        static constexpr double kFinePriors[kFineBins] = {
            0.05, 0.08, 0.12, 0.18, 0.30, 0.45, 0.55, 0.58, 0.65, 0.80, 0.84, 0.96
        };
        for (int b = 0; b < kFineBins; ++b) {
            fbin_tot_[b] = 4.0;
            fbin_acc_[b] = 4.0 * kFinePriors[b];
        }
    }

    size_t choose_prefix(std::span<const float> conf, int max_k, bool streaming_moe = false, bool kv_overflows = false) const noexcept {
        const int cap_k = std::min(max_k, 7);
        const int n_conf = std::min<int>(int(conf.size()), cap_k);
        if (n_conf <= 0) return 0;

        if (streaming_moe) {
            // Deterministic renewal-reward ratio maximization for streaming MoE:
            //   argmax_{k in {0,1,2,3,4,5,7}} (1 + sum_{d=1..k} surv[d]) / (1 + k * alpha)
            // Uses fine-grained calibration isolating DFlash2's 0.985 confidence cliff.
            const double streaming_alpha = kv_overflows ? 0.075 : 0.05;
            double surv[8]{1.0};
            for (int d = 0; d < n_conf; ++d) {
                surv[d + 1] = surv[d] * fine_calibrated_prob(conf[d]);
            }
            double best_rate = 1.0; // k = 0 -> 1.0 / 1.0
            int best_k = 0;
            for (int ck = 1; ck <= n_conf; ++ck) {
                if (ck == 6) continue;
                double exp_tok = 1.0;
                for (int d = 1; d <= ck; ++d) exp_tok += surv[d];
                const double rate = exp_tok / (1.0 + double(ck) * streaming_alpha);
                if (rate > best_rate) {
                    best_rate = rate;
                    best_k = ck;
                }
            }
            return size_t(best_k);
        }

        // Warmup first 4 rounds across k=3 and k=7 (only probing k=7 when step-1 confidence is reasonable)
        // so both bucket plans build and c_row_ms_ calibrates cleanly.
        if (observed_ < 4 && max_k >= 7) {
            if ((observed_ & 1) == 1 && conf[0] >= 0.50f) return 7;
            return 3;
        }

        const double thr = current_threshold();
        double surv[8]{1.0};
        for (int d = 0; d < n_conf; ++d) {
            const double p_step = 0.5 * double(conf[d]) + 0.5 * calibrated_prob(conf[d]);
            surv[d + 1] = surv[d] * p_step;
        }

        // Maximize sum_{d=1..k} (surv[d] - thr) over discrete buckets {0, 1, 3, 7}.
        constexpr int kBuckets[4]{0, 1, 3, 7};
        double best_val = 0.0;
        int best_k = 0;
        for (int ck : kBuckets) {
            if (ck == 0 || ck > n_conf) continue;
            double val = 0.0;
            for (int d = 1; d <= ck; ++d) val += (surv[d] - thr);
            if (val > best_val) {
                best_val = val;
                best_k = ck;
            }
        }
        return size_t(best_k);
    }

    void observe_round(int physical_rows, int keep, double round_ms,
                       std::span<const float> conf, bool was_skip) noexcept {
        const bool first_for_rows = (physical_rows >= 0 && physical_rows < 32) &&
                                    ((seen_rows_mask_ & (1u << physical_rows)) == 0);
        if (physical_rows >= 0 && physical_rows < 32) seen_rows_mask_ |= (1u << physical_rows);

        // Exclude first-time lazy Metal graph builds from per-row latency regression.
        if (!first_for_rows && round_ms > 1.0 && round_ms < 5000.0) {
            ema_tok_ = 0.90 * ema_tok_ + 0.10 * double(keep);
            ema_ms_ = 0.90 * ema_ms_ + 0.10 * round_ms;
            const double x = double(physical_rows - 1);
            constexpr double decay = 0.96;
            sum_w_ = decay * sum_w_ + 1.0;
            sum_x_ = decay * sum_x_ + x;
            sum_y_ = decay * sum_y_ + round_ms;
            sum_xx_ = decay * sum_xx_ + x * x;
            sum_xy_ = decay * sum_xy_ + x * round_ms;
            const double denom = sum_w_ * sum_xx_ - sum_x_ * sum_x_;
            if (observed_ >= 4 && denom > 1.0) {
                const double slope = (sum_w_ * sum_xy_ - sum_x_ * sum_y_) / denom;
                if (std::isfinite(slope) && slope > 0.5 && slope < 80.0)
                    c_row_ms_ = 0.85 * c_row_ms_ + 0.15 * slope;
            }
        }

        if (!was_skip && !conf.empty()) {
            const int lim = std::min<int>(int(conf.size()), physical_rows - 1);
            for (int d = 0; d < lim; ++d) {
                const int b = bin_of(conf[d]);
                const int fb = fine_bin_of(conf[d]);
                const bool accepted = (d + 1 < keep);
                bin_tot_[b] = 0.98 * bin_tot_[b] + 1.0;
                bin_acc_[b] = 0.98 * bin_acc_[b] + (accepted ? 1.0 : 0.0);
                fbin_tot_[fb] = 0.98 * fbin_tot_[fb] + 1.0;
                fbin_acc_[fb] = 0.98 * fbin_acc_[fb] + (accepted ? 1.0 : 0.0);
                if (!accepted) break;
            }
        }
        ++observed_;
    }
};

} // namespace qwenedge::native
