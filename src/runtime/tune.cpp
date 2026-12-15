#include "session_state.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <ostream>

namespace qwenedge {
using namespace native;

native::SavedTuneProfile run_hardware_autotune(const AutotuneOptions &opts, std::ostream *log) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    GenerationOptions cal = opts.base;
    if (cal.model.empty()) throw std::invalid_argument("--model is required for hardware-aware autotuning");
    if (cal.prompt.empty()) {
        // Default representative multi-step reasoning + algorithm design calibration prompt.
        cal.prompt = "Please design an in-place O(n log n) merge sort algorithm, prove its asymptotic "
                     "time and space bounds step by step, and provide a complete C++20 implementation "
                     "with detailed complexity analysis for cache locality on modern multi-core CPUs.";
        cal.chat = true;
    }
    constexpr int confirm_tokens = 160;
    constexpr int max_finalists = 3;
    const int needed_tokens = std::max(opts.calibration_tokens, confirm_tokens);
    if (cal.context < needed_tokens + 256) cal.context = std::max(2048, needed_tokens + 512);
    cal.offline_calibration_mode = true;
    cal.no_online_tune = false;

    qwenedge_callbacks silent_cb{};
    Session session(cal, silent_cb);
    auto &st = *session.state;

    if (!st.split || !st.split->supports_autotune()) {
        throw std::runtime_error(
            "当前模型或设备未启用 CUDA 动态专家缓存（专家已全量驻留显存或无可用 CUDA GPU），无需运行卸载调优。");
    }

    if (log) {
        const auto &hw = st.hw_plan;
        *log << "========================================================================\n";
        *log << "  QwenEdge 硬件感知调优 (Hardware-Aware MoE Offload Autotuner, tau = 0)\n";
        *log << "========================================================================\n";
        *log << "[1/4] 硬件拓扑与显存容量感知\n";
        *log << "  GPU 设备         : " << hw.gpu_name << " (SM " << hw.cc_major << "." << hw.cc_minor << ", "
             << hw.sm_count << " SMs, 总显存 " << (hw.total_vram_bytes >> 20) << " MiB)\n";
        *log << "  主机 CPU 逻辑核  : " << hw.logical_cpu_cores << " 核 -> 主干线程 --threads " << st.o.threads
             << ", 专家并发线程 --expert-threads " << hw.expert_threads << "\n";
        *log << "  显存预算拆解     : 主干+草稿 " << (hw.backbone_vram_bytes >> 20) << " MiB | KV+状态(--ctx "
             << st.o.context << ") " << (hw.state_vram_bytes >> 20) << " MiB | 工作区 "
             << (hw.workspace_vram_bytes >> 20) << " MiB | 图与WDDM安全余量 " << (hw.headroom_vram_bytes >> 20)
             << " MiB\n";
        *log << "  自动专家缓存布局 : --pin-expert-layers " << st.o.pin_layers << " (" << (hw.pinned_expert_bytes >> 20)
             << " MiB) + --gpu-experts " << hw.gpu_experts << " / " << hw.experts_per_layer << " 槽/层 ("
             << (hw.dynamic_expert_bytes >> 20) << " MiB)\n";
        *log << "  投机解码配置     : 模式=" << (st.mtp ? "单图融合 MTP" : (st.draft ? "DFlash" : "Target"))
             << ", --draft-tokens " << st.width << ", --mtp-vocab-tiles " << st.o.mtp_vocab_tiles
             << ", 草稿截断=关闭 (tau=0)\n\n";
        log->flush();
    }

    // Stage 2: Single calibration pass collecting hardware unit costs C_0 and untruncated route trace D.
    if (log) {
        *log << "[2/4] 采集无截断路由轨迹与硬件微探针耗时 (" << opts.calibration_tokens << " tokens)...\n";
        log->flush();
    }
    const auto t_cal0 = Clock::now();
    const auto cal_res = session.append(cal.prompt, opts.calibration_tokens);
    const double cal_sec = std::chrono::duration<double>(Clock::now() - t_cal0).count();

    auto costs = st.autotune.costs();
    costs.gpu_name = st.hw_plan.gpu_name;
    costs.signature = st.o.model + "|" + st.hw_plan.gpu_name + "|pin=" + std::to_string(st.o.pin_layers) +
                      "|slots=" + std::to_string(st.hw_plan.gpu_experts) +
                      "|ethreads=" + std::to_string(st.hw_plan.expert_threads) + "|width=" + std::to_string(st.width);

    if (log) {
        *log << "  采集完成: prompt=" << cal_res.prompt_tokens << " tokens, 输出=" << cal_res.generated << " tokens ("
             << st.autotune.traced_rounds() << " 连续验证轮, " << st.autotune.sampled_rounds() << " 硬件采样轮, 耗时 "
             << std::fixed << std::setprecision(2) << cal_sec << " s)\n";
        const int b = st.width + 1;
        *log << "  非 MoE 验证残差 (B=" << b << "): " << std::fixed << std::setprecision(1) << costs.get_residual_us(b)
             << " us/round\n";
        for (const auto &[skey, sc] : costs.shapes) {
            *log << "  量化组 [" << skey << "]: 按需DMA=" << std::fixed << std::setprecision(1) << sc.get_demand_us()
                 << " us/exp, 后台预取DMA=" << sc.get_prefetch_us() << " us/exp, GPU计算=" << sc.get_gpu_us(b)
                 << " us, CPU(1/4/8)=" << sc.get_cpu_us(1, costs.cpu_threads) << "/"
                 << sc.get_cpu_us(4, costs.cpu_threads) << "/" << sc.get_cpu_us(8, costs.cpu_threads) << " us\n";
        }
        *log << "\n";
        log->flush();
    }

    // Stage 3: Stateful 2D (p, c) C++ cache replay search.
    const auto t_rep0 = Clock::now();
    auto ranking = st.autotune.rank_policies();
    const double replay_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_rep0).count();
    if (ranking.empty())
        throw std::runtime_error("Insufficient decode rounds recorded for stateful cache replay; increase --tokens");

    if (log) {
        const int show = std::min(10, int(ranking.size()));
        *log << "[3/4] 有状态 C++ 专家缓存重放完成 (评估 " << ranking.size() << " 组 (p, c) 策略, 耗时 " << std::fixed
             << std::setprecision(2) << replay_ms << " ms)\n";
        *log << "  排名  预取(p)  CPU上限(c)  预测TPOT(ms)  预测吞吐(tok/s)  暴露拷贝(ms/tok)  预取次数  按需未命中  "
                "CPU分流\n";
        for (int i = 0; i < show; ++i) {
            const auto &r = ranking[i];
            *log << "  #" << std::setw(2) << (i + 1) << "   " << std::setw(5) << r.policy.prefetch << "    "
                 << std::setw(8) << r.policy.cpu_cap << "    " << std::setw(10) << std::fixed << std::setprecision(3)
                 << r.predicted_tpot_ms << "    " << std::setw(13) << std::fixed << std::setprecision(2)
                 << r.predicted_tok_s << "    " << std::setw(14) << std::fixed << std::setprecision(3)
                 << r.exposed_copy_ms << "    " << std::setw(6) << r.prefetch_copies << "    " << std::setw(8)
                 << r.demand_misses << "    " << std::setw(6) << r.cpu_assignments << "\n";
        }
        *log << "\n";
        log->flush();
    }

    // Stage 4: In-process uninstrumented device confirmation trials on Top-K finalists + (0,0) baseline.
    SavedTuneProfile saved{};
    saved.hardware = st.hw_plan;
    saved.hardware.pin_layers = st.o.pin_layers >= 0 ? st.o.pin_layers : st.hw_plan.pin_layers;
    saved.hardware.mtp_vocab_tiles = st.model.mtp_vocab_tiles;
    saved.hardware.draft_tokens = st.width;
    saved.costs = std::move(costs);
    saved.replay_ranking = ranking;
    saved.selected = ranking.front().policy;

    {
        const PolicyPair init_pol{st.o.prefetch, st.o.cpu_expert_cap < 0 ? 8 : st.o.cpu_expert_cap};
        const auto finalists = st.autotune.pick_trial_finalists(ranking, init_pol, max_finalists);
        if (log) {
            *log << "[4/4] Top-" << max_finalists << " 候选策略 + 基线同进程无插桩实机复验 (" << finalists.size()
                 << " 组 x " << confirm_tokens << " tokens)...\n";
            log->flush();
        }
        for (size_t idx = 0; idx < finalists.size(); ++idx) {
            const auto cand = finalists[idx];
            st.reset_for_trial(cand.prefetch, cand.cpu_cap);
            const auto res = session.append(cal.prompt, confirm_tokens);
            const int decode_toks = std::max(1, res.generated - 1);
            const double tpot_ms = res.decode_ms / double(decode_toks);
            const double tok_s = 1000.0 / std::max(1e-6, tpot_ms);

            PolicyEvaluation ev{};
            ev.policy = cand;
            for (const auto &r : ranking) {
                if (r.policy == cand) {
                    ev = r;
                    break;
                }
            }
            ev.measured = true;
            ev.measured_tpot_ms = tpot_ms;
            ev.measured_tok_s = tok_s;
            ev.cpu_assignments = st.last_decode_cpu_assignments;
            saved.device_trials.push_back(ev);

            if (log) {
                *log << "  试验 " << (idx + 1) << "/" << finalists.size() << " (p=" << std::setw(2) << cand.prefetch
                     << ", c=" << std::setw(2) << cand.cpu_cap << ")"
                     << " -> 实测 Decode: " << std::setw(7) << std::fixed << std::setprecision(2) << tok_s
                     << " tok/s (TPOT " << std::fixed << std::setprecision(3) << tpot_ms << " ms/tok"
                     << ", 预测 " << std::setprecision(2) << ev.predicted_tok_s << " tok/s"
                     << ", Decode CPU分流=" << st.last_decode_cpu_assignments << ")\n";
                log->flush();
            }
        }
        std::stable_sort(saved.device_trials.begin(), saved.device_trials.end(),
                         [](const PolicyEvaluation &a, const PolicyEvaluation &b) {
                             return a.measured_tpot_ms < b.measured_tpot_ms;
                         });
        if (!saved.device_trials.empty()) saved.selected = saved.device_trials.front().policy;
    }

    if (!opts.output_path.empty()) {
        save_tune_profile_json(opts.output_path, saved);
    }

    if (log) {
        const double total_sec = std::chrono::duration<double>(Clock::now() - t_start).count();
        *log << "\n========================================================================\n";
        *log << "  硬件感知调优完成 (总耗时 " << std::fixed << std::setprecision(2) << total_sec << " s)\n";
        *log << "  最优策略: --pin-expert-layers " << saved.hardware.pin_layers << " --gpu-experts "
             << saved.hardware.gpu_experts << " --expert-prefetch " << saved.selected.prefetch << " --cpu-expert-cap "
             << saved.selected.cpu_cap << " --threads " << saved.hardware.threads << " --expert-threads "
             << saved.hardware.expert_threads;
        if (saved.hardware.mtp_vocab_tiles > 0) *log << " --mtp-vocab-tiles " << saved.hardware.mtp_vocab_tiles;
        *log << "\n";
        if (!opts.output_path.empty()) {
            *log << "  已导出配置文件: " << opts.output_path << "\n";
            *log << "  直接加载运行  : qwenedge-cli generate --model \"" << st.o.model << "\" --tune-profile \""
                 << opts.output_path << "\" --ctx " << st.o.context << " --prompt \"...\"\n";
        }
        *log << "========================================================================\n";
        log->flush();
    }
    return saved;
}

} // namespace qwenedge
