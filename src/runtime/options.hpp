#pragma once
#include <string>
#include <memory>
#include "slave/inference.h"

namespace slave {
struct GenerationOptions {
    std::string model, draft, prompt, kv_ssd_dir;
    int tokens = 32, context = 512, threads = 8, width = -1, gpu_layers = -1, resident = -1;
    int pin_layers = -1, prefetch = 8, cpu_expert_cap = -1;
    int prefill_rows = 128;
    int expert_threads = 0;
    int mtp_vocab_tiles = 0;
    int kv_gpu_mb = -1, kv_host_mb = -1;
    bool cpu_kv = false, chat = false, thinking = false;
};
class Session {
    struct State;
    std::unique_ptr<State> state;

  public:
    Session(const GenerationOptions &, const slave_callbacks &);
    ~Session();
    slave_result append(const std::string &text, int max_tokens);
    void reset();
};
slave_result generate(const GenerationOptions &options, const slave_callbacks &callbacks);
} // namespace slave
