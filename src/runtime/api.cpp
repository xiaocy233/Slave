#include "options.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

struct qwenedge_session {
    qwenedge::Session engine;
    qwenedge_session(const qwenedge::GenerationOptions &options, const qwenedge_callbacks &callbacks)
        : engine(options, callbacks) {}
};

namespace {
template <class Work> int checked(char *error, size_t capacity, Work work) {
    if (error && capacity) error[0] = 0;
    try {
        work();
        return 0;
    } catch (const std::exception &e) {
        if (error && capacity) {
            size_t n = std::min(capacity - 1, std::strlen(e.what()));
            std::memcpy(error, e.what(), n);
            error[n] = 0;
        }
    } catch (...) {
        if (error && capacity > 1) {
            constexpr char unknown[] = "Unknown inference error";
            size_t n = std::min(capacity - 1, sizeof(unknown) - 1);
            std::memcpy(error, unknown, n);
            error[n] = 0;
        }
    }
    return 1;
}
qwenedge::GenerationOptions options(const qwenedge_options *p, const qwenedge_runtime_options *runtime) {
    if (!p || !p->model || !*p->model || p->context < 16 || p->threads < 1 ||
        p->threads > 1024 || p->draft_tokens < -1 || p->draft_tokens > 15 || p->gpu_layers < -1 ||
        p->gpu_layers > 1000 || p->gpu_experts < -1 || p->gpu_experts > 1024 ||
        (!p->draft_tokens && p->draft && *p->draft))
        throw std::invalid_argument("Invalid model, capacity or placement options");
    qwenedge::GenerationOptions o;
    // The C entry points use linear DFlash. CLI and Session also expose tree selection.
    o.dflash_strategy = qwenedge::DFlashStrategy::Linear;
    o.model = p->model;
    if (p->draft) o.draft = p->draft;
    o.context = p->context;
    o.threads = p->threads;
    o.threads_explicit = true;
    o.width = p->draft_tokens;
    o.gpu_layers = p->gpu_layers;
    o.resident = p->gpu_experts;
    o.cpu_kv = p->cpu_kv;
    o.chat = p->chat;
    if (runtime) {
        if (runtime->struct_size < sizeof(qwenedge_runtime_options) || runtime->expert_prefetch < 0 ||
            runtime->expert_prefetch > 1024 || runtime->cpu_expert_cap < 0 || runtime->cpu_expert_cap > 1024 ||
            runtime->expert_threads < 0 || runtime->expert_threads > 1024 || runtime->prefill_rows < 0 ||
            runtime->prefill_rows > 4096 || runtime->mtp_vocab_tiles < -1 || runtime->mtp_vocab_tiles > 2048)
            throw std::invalid_argument("Invalid extended runtime options");
        o.prefetch = runtime->expert_prefetch;
        o.cpu_expert_cap = runtime->cpu_expert_cap;
        o.expert_threads = runtime->expert_threads;
        o.expert_threads_explicit = true;
        o.prefill_rows = runtime->prefill_rows;
        o.mtp_vocab_tiles = runtime->mtp_vocab_tiles;
        o.thinking = runtime->thinking != 0;
        if (runtime->kv_gpu_mb < QWENEDGE_KV_BUDGET_AUTO || runtime->kv_gpu_mb > 65536)
            throw std::invalid_argument("Invalid GPU KV cache budget");
        if (runtime->kv_host_mb < QWENEDGE_KV_BUDGET_AUTO || runtime->kv_host_mb > 262144)
            throw std::invalid_argument("Invalid host KV cache budget");
        o.kv_gpu_mb = runtime->kv_gpu_mb;
        o.kv_host_mb = runtime->kv_host_mb;
        o.no_online_tune = runtime->no_online_tune != 0;
        if (runtime->kv_ssd_dir) o.kv_ssd_dir = runtime->kv_ssd_dir;
        if (runtime->tune_profile) o.tune_profile = runtime->tune_profile;
        if (runtime->reasoning_effort) o.reasoning_effort = runtime->reasoning_effort;
        if (runtime->tools_json) o.tools_json = runtime->tools_json;
    }
    return o;
}
} // namespace
extern "C" qwenedge_options qwenedge_default_options(void) {
    qwenedge_options options{};
    options.tokens = 32;
    options.context = 512;
    options.threads = 8;
    options.draft_tokens = -1;
    options.gpu_layers = -1;
    options.gpu_experts = -1;
    return options;
}
extern "C" qwenedge_runtime_options qwenedge_default_runtime_options(void) {
    qwenedge_runtime_options options{};
    options.struct_size = sizeof(options);
    options.expert_prefetch = 8;
    options.cpu_expert_cap = 8;
    options.prefill_rows = 2048;
    options.mtp_vocab_tiles = -1;
    options.kv_gpu_mb = QWENEDGE_KV_BUDGET_AUTO;
    options.kv_host_mb = QWENEDGE_KV_BUDGET_AUTO;
    return options;
}
extern "C" int qwenedge_session_open(const qwenedge_options *p, const qwenedge_callbacks *cb, qwenedge_session **handle,
                                     char *error, size_t capacity) {
    return qwenedge_session_open_ex(p, nullptr, cb, handle, error, capacity);
}
extern "C" int qwenedge_session_open_ex(const qwenedge_options *p, const qwenedge_runtime_options *runtime,
                                        const qwenedge_callbacks *cb, qwenedge_session **handle, char *error,
                                        size_t capacity) {
    if (handle) *handle = nullptr;
    return checked(error, capacity, [&] {
        if (!handle) throw std::invalid_argument("Missing session output");
        *handle = new qwenedge_session(options(p, runtime), cb ? *cb : qwenedge_callbacks{});
    });
}
extern "C" int qwenedge_session_append(qwenedge_session *session, const char *text, int32_t tokens,
                                       qwenedge_result *result, char *error, size_t capacity) {
    if (result) *result = {};
    return checked(error, capacity, [&] {
        if (!session || !text || !result) throw std::invalid_argument("Missing session, prompt or result");
        *result = session->engine.append(text, tokens);
    });
}
extern "C" int qwenedge_session_reset(qwenedge_session *session, char *error, size_t capacity) {
    return checked(error, capacity, [&] {
        if (!session) throw std::invalid_argument("Missing session");
        session->engine.reset();
    });
}
extern "C" void qwenedge_session_close(qwenedge_session *session) {
    delete session;
}
extern "C" int qwenedge_generate(const qwenedge_options *p, const qwenedge_callbacks *cb, qwenedge_result *result,
                                 char *error, size_t capacity) {
    return qwenedge_generate_ex(p, nullptr, cb, result, error, capacity);
}
extern "C" int qwenedge_generate_ex(const qwenedge_options *p, const qwenedge_runtime_options *runtime,
                                    const qwenedge_callbacks *cb, qwenedge_result *result, char *error,
                                    size_t capacity) {
    if (result) *result = {};
    return checked(error, capacity, [&] {
        auto o = options(p, runtime);
        if (!result || !p->prompt || !*p->prompt || p->tokens < 1 || p->tokens > o.context)
            throw std::invalid_argument("Invalid prompt, generation limit or result");
        o.prompt = p->prompt;
        o.tokens = p->tokens;
        *result = qwenedge::generate(o, cb ? *cb : qwenedge_callbacks{});
    });
}
