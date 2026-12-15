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
    if (error && capacity)
        error[0] = 0;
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
    if (!p || !p->model || !*p->model || p->context < 16 || p->context > 262144 || p->threads < 1 ||
        p->threads > 1024 || p->draft_tokens < -1 || p->draft_tokens > 15 || p->gpu_layers < -1 ||
        p->gpu_layers > 1000 || p->gpu_experts < -1 || p->gpu_experts > 1024 ||
        (!p->draft_tokens && p->draft && *p->draft))
        throw std::invalid_argument("Invalid model, capacity or placement options");
    qwenedge::GenerationOptions o;
    // Keep the existing C ABI and its linear DFlash default. The CLI and
    // C++ Session options expose the explicit tree/linear strategy selector.
    o.dflash_strategy = qwenedge::DFlashStrategy::Linear;
    o.model = p->model;
    if (p->draft)
        o.draft = p->draft;
    o.context = p->context;
    o.threads = p->threads;
    o.threads_explicit = true;
    o.width = p->draft_tokens;
    o.gpu_layers = p->gpu_layers;
    // The last byte of the v1 options ABI used to request zero resident experts.
    o.resident = p->reserved_v1 ? 0 : p->gpu_experts;
    o.cpu_kv = p->cpu_kv;
    o.chat = p->chat;
    if (runtime) {
        if (runtime->struct_size < offsetof(qwenedge_runtime_options, thinking) + sizeof(runtime->thinking) ||
            runtime->expert_prefetch < 0 || runtime->expert_prefetch > 1024 ||
            runtime->cpu_expert_cap < 0 || runtime->cpu_expert_cap > 1024 ||
            runtime->expert_threads < 0 || runtime->expert_threads > 1024 ||
            runtime->prefill_rows < 1 || runtime->prefill_rows > 262144 ||
            runtime->mtp_vocab_tiles < -1 || runtime->mtp_vocab_tiles > 2048)
            throw std::invalid_argument("Invalid extended runtime options");
        o.prefetch = runtime->expert_prefetch;
        o.cpu_expert_cap = runtime->cpu_expert_cap;
        o.expert_threads = runtime->expert_threads;
        o.expert_threads_explicit = true;
        o.prefill_rows = runtime->prefill_rows;
        o.mtp_vocab_tiles = runtime->mtp_vocab_tiles;
        o.thinking = runtime->thinking != 0;
        if (runtime->struct_size >= offsetof(qwenedge_runtime_options, kv_ssd_dir) + sizeof(runtime->kv_ssd_dir) &&
            runtime->kv_ssd_dir && *runtime->kv_ssd_dir)
            o.kv_ssd_dir = runtime->kv_ssd_dir;
        if (runtime->struct_size >= offsetof(qwenedge_runtime_options, kv_gpu_mb) + sizeof(runtime->kv_gpu_mb)) {
            if (runtime->kv_gpu_mb < -1 || runtime->kv_gpu_mb > 65536)
                throw std::invalid_argument("Invalid GPU KV cache budget");
            o.kv_gpu_mb = runtime->kv_gpu_mb;
        }
        if (runtime->struct_size >= offsetof(qwenedge_runtime_options, kv_host_mb) + sizeof(runtime->kv_host_mb)) {
            if (runtime->kv_host_mb < -1 || runtime->kv_host_mb > 262144)
                throw std::invalid_argument("Invalid host KV cache budget");
            o.kv_host_mb = runtime->kv_host_mb;
        }
        if (runtime->struct_size >= offsetof(qwenedge_runtime_options, no_online_tune) + sizeof(runtime->no_online_tune)) {
            o.no_online_tune = runtime->no_online_tune != 0;
        }
        if (runtime->struct_size >= offsetof(qwenedge_runtime_options, tune_profile) + sizeof(runtime->tune_profile) &&
            runtime->tune_profile && *runtime->tune_profile) {
            o.tune_profile = runtime->tune_profile;
        }
        if (runtime->struct_size >= offsetof(qwenedge_runtime_options, reasoning_effort) + sizeof(runtime->reasoning_effort) &&
            runtime->reasoning_effort && *runtime->reasoning_effort) {
            o.reasoning_effort = runtime->reasoning_effort;
        }
        if (runtime->struct_size >= offsetof(qwenedge_runtime_options, tools_json) + sizeof(runtime->tools_json) &&
            runtime->tools_json && *runtime->tools_json) {
            o.tools_json = runtime->tools_json;
        }
    }
    return o;
}
} // namespace
extern "C" qwenedge_options qwenedge_default_options(void) {
    return {nullptr, nullptr, nullptr, 32, 512, 8, -1, -1, -1, 0, 0, 0};
}
extern "C" qwenedge_runtime_options qwenedge_default_runtime_options(void) {
    return {sizeof(qwenedge_runtime_options), 0, 8, 8, 0, 128, -1, 0, nullptr, -1, -1, 0, nullptr, nullptr, nullptr};
}
extern "C" int qwenedge_session_open(const qwenedge_options *p, const qwenedge_callbacks *cb,
                                  qwenedge_session **handle, char *error, size_t capacity) {
    return qwenedge_session_open_ex(p, nullptr, cb, handle, error, capacity);
}
extern "C" int qwenedge_session_open_ex(const qwenedge_options *p, const qwenedge_runtime_options *runtime,
                                     const qwenedge_callbacks *cb, qwenedge_session **handle,
                                     char *error, size_t capacity) {
    if (handle)
        *handle = nullptr;
    return checked(error, capacity, [&] {
        if (!handle)
            throw std::invalid_argument("Missing session output");
        *handle = new qwenedge_session(options(p, runtime), cb ? *cb : qwenedge_callbacks{});
    });
}
extern "C" int qwenedge_session_append(qwenedge_session *session, const char *text, int32_t tokens,
                                    qwenedge_result *result, char *error, size_t capacity) {
    if (result)
        *result = {};
    return checked(error, capacity, [&] {
        if (!session || !text || !result)
            throw std::invalid_argument("Missing session, prompt or result");
        *result = session->engine.append(text, tokens);
    });
}
extern "C" int qwenedge_session_reset(qwenedge_session *session, char *error, size_t capacity) {
    return checked(error, capacity, [&] {
        if (!session)
            throw std::invalid_argument("Missing session");
        session->engine.reset();
    });
}
extern "C" void qwenedge_session_close(qwenedge_session *session) { delete session; }
extern "C" int qwenedge_generate(const qwenedge_options *p, const qwenedge_callbacks *cb, qwenedge_result *result,
                              char *error, size_t capacity) {
    return qwenedge_generate_ex(p, nullptr, cb, result, error, capacity);
}
extern "C" int qwenedge_generate_ex(const qwenedge_options *p, const qwenedge_runtime_options *runtime,
                                 const qwenedge_callbacks *cb, qwenedge_result *result, char *error, size_t capacity) {
    if (result)
        *result = {};
    return checked(error, capacity, [&] {
        auto o = options(p, runtime);
        if (!result || !p->prompt || !*p->prompt || p->tokens < 1 || p->tokens > o.context)
            throw std::invalid_argument("Invalid prompt, generation limit or result");
        o.prompt = p->prompt;
        o.tokens = p->tokens;
        *result = qwenedge::generate(o, cb ? *cb : qwenedge_callbacks{});
    });
}
