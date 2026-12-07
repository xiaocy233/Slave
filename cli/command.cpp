#include "command.hpp"
#include "runtime/options.hpp"
#include "model/model.hpp"
#include "gguf.h"
#include "ggml.h"
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string_view>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace slave {
namespace {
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
            throw std::invalid_argument("Usage: slave-cli inspect MODEL.gguf");
        inspect(argv[2]);
        return 0;
    }
    GenerationOptions o;
    for (int i = 2; i < argc; ++i) {
        std::string_view key(argv[i]);
        if (key == "--help") {
            std::cout
                << "slave-cli generate --model MODEL.gguf (--prompt TEXT | --prompt-file FILE) [--chat]\n"
                   "  --draft FILE.gguf      matching DFlash or trained MTP weights\n"
                   "                         default: embedded MTP when present, otherwise history "
                   "lookup\n"
                   "  --draft-tokens N       maximum proposals per round, 0..15 (0: target only)\n"
                   "  --tokens N --ctx N     generation limit and context capacity (defaults: 32, 512)\n"
                   "  --ubatch N             prompt rows per physical batch (1..2048, default: 128)\n"
                   "  --thinking             enable reasoning in the chat template\n"
                   "  --mtp-vocab-tiles N    restrict GPU MTP proposals to N predicted vocabulary tiles\n"
                   "                         target verification always scores the full vocabulary\n"
                   "  --gpu-layers N         override automatic placement (0 forces CPU)\n"
                   "  --gpu-experts N        resident expert slots per layer (0: all routed experts on CPU)\n"
                   "  --pin-expert-layers N  enable dynamic expert caching and keep the first N MoE layers resident\n"
                   "  --expert-prefetch N    maximum predicted expert loads per layer (default: 8)\n"
                   "  --cpu-expert-cap N     maximum CPU misses per decode layer when slots suffice (default: 8)\n"
                   "  --expert-threads N     CPU expert workers including their coordinator (default: --threads)\n"
                   "  --kv-ssd-dir DIR       archive QSA attention KV pages to SSD directory DIR\n"
                   "  --kv-gpu-mb N          GPU QSA KV slot cache budget in MiB (-1: auto, 0: stage only)\n"
                   "  --kv-host-mb N         host QSA KV page cache budget in MiB (-1: auto, 0: off)\n"
                   "  --cpu-kv               keep attention KV and its attention computation on CPU\n"
                   "  --threads N            CPU threads (default: 8)\n";
            return 0;
        }
        if (key == "--chat") {
            o.chat = true;
            continue;
        }
        if (key == "--thinking") {
            o.thinking = o.chat = true;
            continue;
        }
        if (key == "--cpu-kv") {
            o.cpu_kv = true;
            continue;
        }
        if (i + 1 >= argc)
            throw std::invalid_argument("Missing value for " + std::string(key));
        const char *v = argv[++i];
        if (key == "--model")
            o.model = v;
        else if (key == "--draft")
            o.draft = v;
        else if (key == "--prompt")
            o.prompt = v;
        else if (key == "--prompt-file") {
            std::ifstream in(std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t *>(v))),
                             std::ios::binary);
            if (!in)
                throw std::runtime_error(std::string("Failed to open --prompt-file: ") + v);
            o.prompt.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        else if (key == "--ubatch")
            o.prefill_rows = integer(v, 1, 2048);
        else if (key == "--mtp-vocab-tiles")
            o.mtp_vocab_tiles = integer(v, 0, 2048);
        else if (key == "--tokens")
            o.tokens = integer(v, 1, 262144);
        else if (key == "--ctx")
            o.context = integer(v, 16, 262144);
        else if (key == "--threads")
            o.threads = integer(v, 1, 1024);
        else if (key == "--draft-tokens")
            o.width = integer(v, 0, 15);
        else if (key == "--gpu-layers")
            o.gpu_layers = integer(v, 0, 1000);
        else if (key == "--gpu-experts")
            o.resident = integer(v, 0, 1024);
        else if (key == "--pin-expert-layers")
            o.pin_layers = integer(v, 0, 1000);
        else if (key == "--expert-prefetch")
            o.prefetch = integer(v, 0, 1024);
        else if (key == "--cpu-expert-cap")
            o.cpu_expert_cap = integer(v, 0, 1024);
        else if (key == "--expert-threads")
            o.expert_threads = integer(v, 1, 1024);
        else if (key == "--kv-ssd-dir")
            o.kv_ssd_dir = v;
        else if (key == "--kv-gpu-mb")
            o.kv_gpu_mb = integer(v, -1, 65536);
        else if (key == "--kv-host-mb")
            o.kv_host_mb = integer(v, -1, 262144);
        else
            throw std::invalid_argument("Unknown option " + std::string(key));
    }
    if (o.model.empty() || o.prompt.empty())
        throw std::invalid_argument("--model and --prompt are required");
    if (!o.width && !o.draft.empty())
        throw std::invalid_argument("--draft requires a positive --draft-tokens");
    Output output;
    slave_callbacks cb{};
    cb.user = &output;
    cb.token = [](void *user, int32_t, const char *bytes, size_t n) {
        static_cast<Output *>(user)->write(bytes, n);
        return 1;
    };
    auto r = generate(o, cb);
#ifdef _WIN32
    if (!output.pending.empty())
        std::cout.write(output.pending.data(), output.pending.size()).flush();
#endif
    std::cerr << "mode=" << r.mode << " backend=native prompt=" << r.prompt_tokens
              << " generated=" << r.generated << " rounds=" << r.rounds << " proposed=" << r.proposed
              << " verified=" << r.verified << " accepted=" << r.accepted << " rollbacks=" << r.rollbacks
              << " target_plans=" << r.target_plans << " target_runs=" << r.target_runs
              << " cpu_assignments=" << r.cpu_assignments << " gpu_assignments=" << r.gpu_assignments
              << " captured_passes=" << r.captured_passes << " prefill_ms=" << r.prefill_ms
              << " decode_ms=" << r.decode_ms << "\n";
    return 0;
}
} // namespace slave
