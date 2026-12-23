#include "command.hpp"
#include "runtime/options.hpp"
#include "model/model.hpp"
#include "gguf.h"
#include "ggml.h"
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string_view>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace qwenedge {
namespace {
GenerationOptions cli_defaults() {
    GenerationOptions o;
    o.prefill_rows = 2048;
    return o;
}

double sampling_value(std::string_view key, std::string_view value, bool unit = false) {
    double x;
    const auto [end, err] = std::from_chars(value.data(), value.data() + value.size(), x);
    if (err != std::errc{} || end != value.data() + value.size() || !std::isfinite(x) ||
        x < 0 || (unit && x > 1))
        throw std::invalid_argument("Invalid value for " + std::string(key) + ": " + std::string(value));
    return x;
}

void inspect(const char *path) {
    using Header = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
    std::map<std::string, int> types;
    uint64_t total_bytes = 0;
    int64_t tensors = 0;
    int parts = 1, expected = -1;
    for (int part = 0; part < parts; ++part) {
        auto file = native::shard_path(path, part + 1, parts);
        const auto bytes =
            std::filesystem::file_size(std::filesystem::path(std::u8string(file.begin(), file.end())));
        Header header(gguf_init_from_file(file.c_str(), {true, nullptr}), gguf_free);
        if (!header)
            throw std::runtime_error("Invalid GGUF metadata or tensor directory");
        auto *h = header.get();
        const auto count = gguf_get_n_tensors(h);
        const auto start = gguf_get_data_offset(h);
        if (!part) {
            auto split = gguf_find_key(h, "split.count");
            if (split >= 0) {
                if (gguf_get_kv_type(h, split) != GGUF_TYPE_UINT16)
                    throw std::runtime_error("Invalid GGUF split metadata");
                parts = gguf_get_val_u16(h, split);
                if (!parts)
                    throw std::runtime_error("Empty shard set");
            }
            if (parts > 1) {
                auto id = gguf_find_key(h, "split.tensors.count");
                if (id < 0 || gguf_get_kv_type(h, id) != GGUF_TYPE_INT32)
                    throw std::runtime_error("Missing shard tensor count");
                expected = gguf_get_val_i32(h, id);
            }
            std::cout << "GGUF v" << gguf_get_version(h) << "\n";
            for (const char *key : {"general.name", "general.architecture"}) {
                const auto id = gguf_find_key(h, key);
                if (id >= 0 && gguf_get_kv_type(h, id) == GGUF_TYPE_STRING)
                    std::cout << key << " " << gguf_get_val_str(h, id) << "\n";
            }
        }
        if (parts > 1) {
            auto id = gguf_find_key(h, "split.no");
            if (id < 0 || gguf_get_kv_type(h, id) != GGUF_TYPE_UINT16 || gguf_get_val_u16(h, id) != part)
                throw std::runtime_error("Inconsistent GGUF shard numbering");
        }
        if (start > bytes)
            throw std::runtime_error("Incomplete GGUF directory");
        for (int64_t i = 0; i < count; ++i) {
            auto off = gguf_get_tensor_offset(h, i);
            if (off > bytes - start || gguf_get_tensor_size(h, i) > bytes - start - off)
                throw std::runtime_error(std::string("Truncated tensor: ") + gguf_get_tensor_name(h, i));
            ++types[ggml_type_name(gguf_get_tensor_type(h, i))];
        }
        total_bytes += bytes;
        tensors += count;
    }
    if (!tensors || (expected >= 0 && expected != tensors))
        throw std::runtime_error("Incomplete GGUF tensor set");
    std::cout << "bytes " << total_bytes << "\ntensors " << tensors << "\n";
    if (parts > 1)
        std::cout << "shards " << parts << "\n";
    for (const auto &[type, n] : types)
        std::cout << type << " " << n << "\n";
}
int integer(std::string_view value, int min, int max) {
    int n;
    auto [end, err] = std::from_chars(value.data(), value.data() + value.size(), n);
    if (err != std::errc{} || end != value.data() + value.size() || n < min || n > max)
        throw std::invalid_argument("Integer outside supported range: " + std::string(value));
    return n;
}
int kv_budget_value(std::string_view value, int max_mb) {
    if (value == "auto") return QWENEDGE_KV_BUDGET_AUTO;
    return integer(value, QWENEDGE_KV_BUDGET_UNLIMITED, max_mb);
}
size_t memory_bytes(std::string_view value) {
    double gib = 0;
    const auto [end, err] = std::from_chars(value.data(), value.data() + value.size(), gib);
    const double bytes = std::ldexp(gib, 30);
    if (err != std::errc{} || end != value.data() + value.size() || !std::isfinite(bytes) ||
        bytes < 0 || bytes >= std::ldexp(1.0, std::numeric_limits<size_t>::digits))
        throw std::invalid_argument("Invalid GiB value for --available-memory-gib: " + std::string(value));
    return static_cast<size_t>(bytes);
}
struct Output {
#ifdef _WIN32
    bool console = _isatty(_fileno(stdout));
    std::string pending;
#endif
    Output() {
#ifdef _WIN32
        if (!console)
            _setmode(_fileno(stdout), _O_BINARY);
#endif
    }
    void write(const char *data, size_t n) {
#ifdef _WIN32
        // A byte-level BPE token may end halfway through a console character.
        if (console) {
            pending.append(data, n);
            size_t whole = pending.size();
            if (whole) {
                size_t start = whole - 1;
                while (start && (static_cast<unsigned char>(pending[start]) & 0xc0) == 0x80)
                    --start;
                unsigned lead = static_cast<unsigned char>(pending[start]);
                size_t count = lead < 0xc0 ? 1 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
                if (whole - start < count)
                    whole = start;
            }
            std::cout.write(pending.data(), whole).flush();
            pending.erase(0, whole);
            return;
        }
#endif
        std::cout.write(data, n).flush();
    }
};
} // namespace
int gguf_command(int argc, char **argv) {
    ggml_log_set(
        [](ggml_log_level level, const char *message, void *) {
            if (level != GGML_LOG_LEVEL_DEBUG)
                std::fputs(message, stderr);
        },
        nullptr);
    if (std::string_view(argv[1]) == "inspect") {
        if (argc != 3)
            throw std::invalid_argument("Usage: qwenedge-cli inspect MODEL.gguf");
        inspect(argv[2]);
        return 0;
    }
    auto o = cli_defaults();
    std::optional<bool> greedy;
    bool sampling_requested = false;
    bool json_stdout = false;
    std::string output_json_path;
    auto read_file_bytes = [](const char *path_str, const char *flag_name) {
        std::ifstream in(std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t *>(path_str))),
                         std::ios::binary);
        if (!in)
            throw std::runtime_error(std::string("Failed to open ") + flag_name + ": " + path_str);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    for (int i = 2; i < argc; ++i) {
        std::string_view key(argv[i]);
        if (key == "--help" || key == "-h") {
            std::cout
                << "qwenedge-cli generate --model MODEL.gguf (--prompt TEXT | --prompt-file FILE) [--chat]\n"
                   "  --draft FILE.gguf      matching DFlash or trained MTP weights\n"
                   "                         default: embedded MTP when present, otherwise history "
                   "lookup\n"
                   "  --draft-tokens N       maximum proposals per round, 0..15 (0: target only)\n"
                   "  --draft-min-p P        truncate linear DFlash at cumulative probability < P (0..1, default 0)\n"
                   "  -h, --help             show this help\n"
                   "  --debug                print effective runtime settings to stderr\n"
                   "  --greedy 0|1           1: argmax (default), 0: sample target probabilities\n"
                   "  --temperature T        T >= 0 (default 1, 0 forces greedy)\n"
                   "  --top-k N              keep N highest logits (0 disables, default 0)\n"
                   "  --top-p P              nucleus mass (0 < P <= 1, default 1)\n"
                   "  --min-p P              probability relative to best token (0..1, default 0)\n"
                   "                         these four options imply sampling unless --greedy is set\n"
                   "  --seed N               unsigned 64-bit sampling seed (default random)\n"
                   "  --repeat-penalty R     R > 0, last 64 tokens including prompt (default 1)\n"
                   "  --dflash-strategy S    Qwen4 DFlash2: tree (resident Metal default) or linear (SSD/CUDA/CPU default)\n"
                   "                         tree uses 1..7 --draft-tokens on CUDA or Metal\n"
                   "  --memory-report        log Metal allocations at startup and during generation\n"
                   "  --kv-q8 0|1           QSA KV format alias: 0 FP16, 1 Q8 (CUDA/Metal)\n"
                   "  --kv-format F         QSA KV format: fp16 (default), q8, k8v4, nvfp4 (CUDA)\n"
                   "  --tokens N --ctx N     generation limit and context capacity (defaults: 32, 512)\n"
                   "  --ubatch N|auto        prompt rows per physical batch (auto, 1..2048, default: 2048, grouped Metal QSA also 4096)\n"
                   "  --thinking             enable reasoning in the chat template\n"
                   "  --reasoning-effort L   set chat reasoning effort: off, low, medium, high, xhigh\n"
                   "  --tools JSON           inline JSON tool schema array or function object\n"
                   "  --tools-file FILE      JSON file containing tool definitions\n"
                   "  --json                 print structured JSON output (reasoning, content, tool_calls)\n"
                   "  --output-json FILE     write structured JSON output to FILE\n"
                   "  --mtp-vocab-tiles N    restrict GPU MTP / CUDA DFlash proposals to N dynamic vocabulary tiles\n"
                   "                         (default: auto, 0: full vocabulary for MTP only)\n"
                   "  --gpu-layers N         override automatic placement (0 forces CPU)\n"
                   "  --gpu-experts N        resident expert slots per layer (0: all routed experts on CPU)\n"
                   "  --pin-expert-layers N  number of leading layers pinned in GPU VRAM (CUDA dynamic cache)\n"
                   "  --available-memory-gib N  available device memory at startup for automatic expert slots\n"
                   "                         (fractional GiB allowed, default: detect, excludes --gpu-experts)\n"
                   "  --expert-prefetch N    maximum predicted expert loads per layer (default: 8)\n"
                   "  --cpu-expert-cap N     maximum CPU misses per decode layer when slots suffice (default: 8)\n"
                   "  --expert-threads N     CPU expert workers (auto for CUDA offload, else --threads)\n"
                   "  --kv-ssd-dir DIR       archive QSA KV or Metal target-only hybrid KV to SSD (invalid path disables)\n"
                   "  --kv-gpu-mb N|auto     GPU KV budget in MiB (auto: optimal [default], -1: unlimited, 0: off, >0: cap)\n"
                   "  --kv-host-mb N|auto    host KV budget in MiB (auto: safe max / Metal plan [default], -1: unlimited, 0: off, >0: cap)\n"
                   "  --tune-profile FILE    load hardware-aware autotune JSON profile (硬件感知调优配置)\n"
                   "  --no-online-tune       disable default online (p, c) adaptation in dynamic cache mode\n"
                   "  --cpu-kv               keep attention KV and its attention computation on CPU\n"
                   "  --threads N            CPU threads (GPU backbone: 1, CPU: 8)\n";
            return 0;
        }
        if (key == "--debug") {
            o.debug = true;
            continue;
        }
        if (key == "--chat") {
            o.chat = true;
            continue;
        }
        if (key == "--thinking") {
            o.thinking = o.chat = true;
            continue;
        }
        if (key == "--json") {
            json_stdout = true;
            continue;
        }
        if (key == "--memory-report") {
            o.memory_report = true;
            continue;
        }
        if (key == "--cpu-kv") {
            o.cpu_kv = true;
            continue;
        }
        if (key == "--no-online-tune") {
            o.no_online_tune = true;
            continue;
        }
        if (i + 1 >= argc)
            throw std::invalid_argument("Missing value for " + std::string(key));
        const char *v = argv[++i];
        if (key == "--model")
            o.model = v;
        else if (key == "--draft")
            o.draft = v;
        else if (key == "--greedy")
            greedy = integer(v, 0, 1) != 0;
        else if (key == "--temperature") {
            o.sampling.temperature = sampling_value(key, v);
            sampling_requested = true;
        }
        else if (key == "--top-k") {
            o.sampling.top_k = integer(v, 0, std::numeric_limits<int>::max());
            sampling_requested = true;
        }
        else if (key == "--top-p") {
            o.sampling.top_p = sampling_value(key, v, true);
            if (o.sampling.top_p == 0) throw std::invalid_argument("--top-p must be in (0, 1]");
            sampling_requested = true;
        }
        else if (key == "--min-p") {
            o.sampling.min_p = sampling_value(key, v, true);
            sampling_requested = true;
        }
        else if (key == "--repeat-penalty") {
            o.sampling.repeat_penalty = sampling_value(key, v);
            if (o.sampling.repeat_penalty == 0) throw std::invalid_argument("--repeat-penalty must be positive");
        }
        else if (key == "--seed") {
            const std::string_view value(v);
            uint64_t seed;
            const auto [end, err] = std::from_chars(value.data(), value.data() + value.size(), seed);
            if (err != std::errc{} || end != value.data() + value.size())
                throw std::invalid_argument("--seed requires an unsigned 64-bit integer");
            o.sampling.seed = seed;
        }
        else if (key == "--kv-q8") {
            if (std::string_view(v) != "0" && std::string_view(v) != "1")
                throw std::invalid_argument("--kv-q8 must be 0 or 1");
            o.kv_format = std::string_view(v) == "1" ? QsaKvFormat::Q8 : QsaKvFormat::F16;
        }
        else if (key == "--kv-format") {
            const std::string_view fmt(v);
            if (fmt == "fp16" || fmt == "f16") o.kv_format = QsaKvFormat::F16;
            else if (fmt == "q8" || fmt == "int8") o.kv_format = QsaKvFormat::Q8;
            else if (fmt == "k8v4") o.kv_format = QsaKvFormat::K8V4;
            else if (fmt == "nvfp4" || fmt == "fp4" || fmt == "k4v4") o.kv_format = QsaKvFormat::NVFP4;
            else throw std::invalid_argument("--kv-format must be fp16, q8, k8v4, or nvfp4");
        }
        else if (key == "--dflash-strategy") {
            const std::string_view strategy(v);
            if (strategy == "tree") o.dflash_strategy = DFlashStrategy::Tree;
            else if (strategy == "linear") o.dflash_strategy = DFlashStrategy::Linear;
            else throw std::invalid_argument("--dflash-strategy must be tree or linear");
        }
        else if (key == "--prompt")
            o.prompt = v;
        else if (key == "--prompt-file")
            o.prompt = read_file_bytes(v, "--prompt-file");
        else if (key == "--reasoning-effort") {
            (void)parse_reasoning_effort(v);
            o.reasoning_effort = v;
            o.chat = true;
        }
        else if (key == "--tools") {
            (void)native::parse_tools_json(v);
            o.tools_json = v;
            o.chat = true;
        }
        else if (key == "--tools-file") {
            o.tools_json = read_file_bytes(v, "--tools-file");
            (void)native::parse_tools_json(o.tools_json);
            o.chat = true;
        }
        else if (key == "--output-json")
            output_json_path = v;
        else if (key == "--ubatch") {
            const bool is_auto = std::string_view(v) == "auto";
            o.prefill_rows = is_auto ? 0 : integer(v, 1, 16384);
            o.prefill_rows_explicit = !is_auto;
        }
        else if (key == "--mtp-vocab-tiles") {
            o.mtp_vocab_tiles = integer(v, 0, 2048);
            o.mtp_tiles_explicit = true;
        }
        else if (key == "--tokens")
            o.tokens = integer(v, 1, std::numeric_limits<int>::max());
        else if (key == "--ctx")
            o.context = integer(v, 16, std::numeric_limits<int>::max());
        else if (key == "--threads") {
            o.threads = integer(v, 1, 1024);
            o.threads_explicit = true;
        }
        else if (key == "--draft-tokens")
            o.width = integer(v, 0, 15);
        else if (key == "--draft-min-p") {
            const std::string_view value(v);
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), o.draft_min_p);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
                !std::isfinite(o.draft_min_p) || o.draft_min_p < 0 || o.draft_min_p > 1)
                throw std::invalid_argument("--draft-min-p must be a number between 0 and 1");
        }
        else if (key == "--gpu-layers")
            o.gpu_layers = integer(v, 0, 1000);
        else if (key == "--gpu-experts")
            o.resident = integer(v, 0, 1024);
        else if (key == "--pin-expert-layers")
            o.pin_layers = integer(v, 0, 1000);
        else if (key == "--available-memory-gib")
            o.available_memory = memory_bytes(v);
        else if (key == "--expert-prefetch") {
            o.prefetch = integer(v, 0, 1024);
            o.prefetch_explicit = true;
        }
        else if (key == "--cpu-expert-cap") {
            o.cpu_expert_cap = integer(v, 0, 1024);
            o.cpu_cap_explicit = true;
        }
        else if (key == "--expert-threads") {
            o.expert_threads = integer(v, 1, 1024);
            o.expert_threads_explicit = true;
        }
        else if (key == "--kv-ssd-dir")
            o.kv_ssd_dir = v;
        else if (key == "--kv-gpu-mb")
            o.kv_gpu_mb = kv_budget_value(v, 65536);
        else if (key == "--kv-host-mb")
            o.kv_host_mb = kv_budget_value(v, 262144);
        else if (key == "--tune-profile")
            o.tune_profile = v;
        else if (key == "--psi-weights")
            o.psi_weights = v;
        else
            throw std::invalid_argument("Unknown option " + std::string(key));
    }
    o.sampling.greedy = o.sampling.temperature == 0 || greedy.value_or(!sampling_requested);
    if (o.prefill_rows > 2048 && o.prefill_rows != 4096 && o.prefill_rows != 8192 && o.prefill_rows != 16384)
        throw std::invalid_argument("--ubatch above 2048 requires 4096 with Metal QSA");
    o.require_metal_batch = o.prefill_rows > 2048;
    if (o.available_memory && o.resident >= 0)
        throw std::invalid_argument("--available-memory-gib and --gpu-experts cannot be used together");
    if (o.model.empty() || o.prompt.empty())
        throw std::invalid_argument("--model and --prompt are required");
    if (!o.width && !o.draft.empty())
        throw std::invalid_argument("--draft requires a positive --draft-tokens");

    Output output;
    qwenedge_callbacks cb{};
    if (!json_stdout) {
        cb.user = &output;
        cb.token = [](void *user, int32_t, const char *bytes, size_t n) {
            static_cast<Output *>(user)->write(bytes, n);
            return 1;
        };
    }
    Session session(o, cb);
    auto r = session.append(o.prompt, o.tokens);
#ifdef _WIN32
    if (!json_stdout && !output.pending.empty())
        std::cout.write(output.pending.data(), output.pending.size()).flush();
#endif
    const auto &parsed = session.last_output();
    if (json_stdout || !output_json_path.empty()) {
        const std::string json_str = native::format_parsed_output_json(
            parsed, r.prompt_tokens, r.generated, r.prefill_ms, r.decode_ms);
        if (json_stdout)
            std::cout << json_str << "\n";
        if (!output_json_path.empty()) {
            std::ofstream out(std::filesystem::path(
                std::u8string_view(reinterpret_cast<const char8_t *>(output_json_path.c_str()))),
                std::ios::binary | std::ios::trunc);
            if (!out)
                throw std::runtime_error("Failed to open --output-json: " + output_json_path);
            out << json_str << "\n";
        }
    }
    const auto pol = session.active_policy();
    const auto &events = session.adaptation_events();
    std::cerr << "mode=" << r.mode << " backend=native prompt=" << r.prompt_tokens
              << " generated=" << r.generated << " finish=" << parsed.finish_reason;
    if (!parsed.tool_calls.empty())
        std::cerr << " tool_calls=" << parsed.tool_calls.size();
    std::cerr << " rounds=" << r.rounds << " proposed=" << r.proposed
              << " verified=" << r.verified << " accepted=" << r.accepted << " rollbacks=" << r.rollbacks
              << " target_plans=" << r.target_plans << " target_runs=" << r.target_runs
              << " cpu_assignments=" << r.cpu_assignments << " gpu_assignments=" << r.gpu_assignments
              << " captured_passes=" << r.captured_passes << " prefill_ms=" << r.prefill_ms
              << " decode_ms=" << r.decode_ms;
    if (session.has_dynamic_tuning()) {
        std::cerr << " active_prefetch=" << pol.prefetch << " active_cpu_cap=" << pol.cpu_cap
                  << " online_adaptations=" << events.size();
    }
    std::cerr << "\n";
    return 0;
}

int autotune_command(int argc, char **argv, int first_arg) {
    ggml_log_set(
        [](ggml_log_level level, const char *message, void *) {
            if (level != GGML_LOG_LEVEL_DEBUG)
                std::fputs(message, stderr);
        },
        nullptr);

    AutotuneOptions opts;
    opts.base = cli_defaults();
    opts.base.context = 10240;

    if (first_arg < argc) {
        const std::string_view sub(argv[first_arg]);
        if (sub == "autotune")
            ++first_arg;
    }

    for (int i = first_arg; i < argc; ++i) {
        std::string_view key(argv[i]);
        if (key == "--help" || key == "-h") {
            std::cout
                << "QwenEdge 硬件感知调优 (Hardware-Aware MoE Offload Autotuner, tau = 0)\n"
                   "用法: qwenedge-autotune --model MODEL.gguf [--output hardware-tune.json] [选项]\n"
                   "  或: qwenedge-cli autotune --model MODEL.gguf [--output hardware-tune.json] [选项]\n\n"
                   "核心选项:\n"
                   "  --model FILE.gguf      目标 GGUF 模型路径（分片模型传第 1 片）\n"
                   "  --draft FILE.gguf      可选外部草稿模型（省略则自动使用内置 MTP）\n"
                   "  -h, --help             显示帮助\n"
                   "  --debug                在 stderr 打印实际运行配置\n"
                   "  -o, --output FILE.json 导出调优配置文件路径 (默认: hardware-tune.json)\n"
                   "  --prompt TEXT          可选校准提示词（默认内置算法与推理综合提示词）\n"
                   "  --prompt-file FILE     从文件读取校准提示词\n"
                   "  --chat / --thinking    使用对话模板 / 开启思考模式\n"
                   "  --ctx N                目标部署上下文容量，决定 KV 显存预留 (默认: 10240)\n"
                   "  --ubatch N             Prefill 批大小 (默认: 2048)\n"
                   "  --tokens N             阶段2 轨迹与微探针采集输出长度 (默认: 192)\n"
                   "可选硬件边界覆盖（不传则由硬件感知引擎自动探测最优值）:\n"
                   "  --gpu-layers N         指定 GPU 层数（调优需要 CUDA 动态专家缓存）\n"
                   "  --cpu-kv               在 CPU 存放 KV 并执行注意力计算\n"
                   "  --expert-prefetch N    每层专家预取上限 (默认: 8)\n"
                   "  --cpu-expert-cap N     每层 CPU 专家分流上限 (默认: 8)\n"
                   "  --kv-gpu-mb N|auto     GPU KV 预算 MiB (auto 自动最优 [默认]，-1 不限，0 禁用，>0 上限)\n"
                   "  --kv-host-mb N|auto    主存 KV 预算 MiB (auto 安全自动 [默认]，-1 不限，0 禁用，>0 上限)\n"
                   "  --pin-expert-layers N  固定常驻显存的首层数 (默认自动: 1)\n"
                   "  --gpu-experts N        其余层 GPU 专家缓存槽位数 (默认自动按剩余显存测算)\n"
                   "  --threads N            主干 CPU 线程数 (GPU 主干 1，CPU 8)\n"
                   "  --expert-threads N     CPU 专家并发线程数 (默认自动按物理核心测算)\n"
                   "  --draft-tokens N       每轮投机草稿步数上限 (默认: 3)\n"
                   "  --mtp-vocab-tiles N    MTP 草稿词表分块裁剪数 (Qwen4 默认自动: 256)\n"
                   "  --kv-q8 0|1           QSA KV: 0 FP16 (default), 1 Q8 (CUDA/Metal)\n"
                   "  --kv-format F         QSA KV format: fp16 (default), q8, k8v4, nvfp4 (CUDA)\n"
                   "  --kv-ssd-dir DIR       配合 QSA KV SSD 分层卸载测算显存（无效路径则不开启）\n";
            return 0;
        }
        if (key == "--debug") {
            opts.base.debug = true;
            continue;
        }
        if (key == "--chat") {
            opts.base.chat = true;
            continue;
        }
        if (key == "--thinking") {
            opts.base.thinking = opts.base.chat = true;
            continue;
        }
        if (key == "--cpu-kv") {
            opts.base.cpu_kv = true;
            continue;
        }
        if (i + 1 >= argc)
            throw std::invalid_argument("Missing value for " + std::string(key));
        const char *v = argv[++i];
        if (key == "--model")
            opts.base.model = v;
        else if (key == "--draft")
            opts.base.draft = v;
        else if (key == "--kv-q8") {
            if (std::string_view(v) != "0" && std::string_view(v) != "1")
                throw std::invalid_argument("--kv-q8 must be 0 or 1");
            opts.base.kv_format = std::string_view(v) == "1" ? QsaKvFormat::Q8 : QsaKvFormat::F16;
        }
        else if (key == "--kv-format") {
            const std::string_view fmt(v);
            if (fmt == "fp16" || fmt == "f16") opts.base.kv_format = QsaKvFormat::F16;
            else if (fmt == "q8" || fmt == "int8") opts.base.kv_format = QsaKvFormat::Q8;
            else if (fmt == "k8v4") opts.base.kv_format = QsaKvFormat::K8V4;
            else if (fmt == "nvfp4" || fmt == "fp4" || fmt == "k4v4") opts.base.kv_format = QsaKvFormat::NVFP4;
            else throw std::invalid_argument("--kv-format must be fp16, q8, k8v4, or nvfp4");
        }
        else if (key == "--output" || key == "-o")
            opts.output_path = v;
        else if (key == "--prompt")
            opts.base.prompt = v;
        else if (key == "--prompt-file") {
            std::ifstream in(std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t *>(v))),
                             std::ios::binary);
            if (!in)
                throw std::runtime_error(std::string("Failed to open --prompt-file: ") + v);
            opts.base.prompt.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        else if (key == "--ctx")
            opts.base.context = integer(v, 256, std::numeric_limits<int>::max());
        else if (key == "--ubatch")
            opts.base.prefill_rows = integer(v, 1, 2048);
        else if (key == "--tokens")
            opts.calibration_tokens = integer(v, 48, 32768);
        else if (key == "--draft-tokens")
            opts.base.width = integer(v, 0, 15);
        else if (key == "--mtp-vocab-tiles") {
            opts.base.mtp_vocab_tiles = integer(v, 0, 2048);
            opts.base.mtp_tiles_explicit = true;
        }
        else if (key == "--gpu-layers")
            opts.base.gpu_layers = integer(v, 0, 1000);
        else if (key == "--gpu-experts")
            opts.base.resident = integer(v, 1, 1024);
        else if (key == "--pin-expert-layers")
            opts.base.pin_layers = integer(v, 0, 1000);
        else if (key == "--expert-prefetch") {
            opts.base.prefetch = integer(v, 0, 1024);
            opts.base.prefetch_explicit = true;
        }
        else if (key == "--cpu-expert-cap") {
            opts.base.cpu_expert_cap = integer(v, 0, 1024);
            opts.base.cpu_cap_explicit = true;
        }
        else if (key == "--threads") {
            opts.base.threads = integer(v, 1, 1024);
            opts.base.threads_explicit = true;
        }
        else if (key == "--expert-threads") {
            opts.base.expert_threads = integer(v, 1, 1024);
            opts.base.expert_threads_explicit = true;
        }
        else if (key == "--kv-ssd-dir")
            opts.base.kv_ssd_dir = v;
        else if (key == "--kv-gpu-mb")
            opts.base.kv_gpu_mb = kv_budget_value(v, 65536);
        else if (key == "--kv-host-mb")
            opts.base.kv_host_mb = kv_budget_value(v, 262144);
        else
            throw std::invalid_argument("Unknown autotune option: " + std::string(key));
    }
    if (opts.base.model.empty())
        throw std::invalid_argument("--model is required (use --help for usage)");
    run_hardware_autotune(opts, &std::cout);
    return 0;
}
} // namespace qwenedge
