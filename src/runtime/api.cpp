#include "options.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

struct slave_session {
    slave::Session engine;
    slave_session(const slave::GenerationOptions &options, const slave_callbacks &callbacks)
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
slave::GenerationOptions options(const slave_options *p) {
    if (!p || !p->model || !*p->model || p->context < 16 || p->context > 262144 || p->threads < 1 ||
        p->threads > 1024 || p->draft_tokens < -1 || p->draft_tokens > 15 || p->gpu_layers < -1 ||
        p->gpu_layers > 1000 || p->gpu_experts < -1 || p->gpu_experts > 1024 ||
        (!p->draft_tokens && p->draft && *p->draft))
        throw std::invalid_argument("Invalid model, capacity or placement options");
    slave::GenerationOptions o;
    o.model = p->model;
    if (p->draft)
        o.draft = p->draft;
    o.context = p->context;
    o.threads = p->threads;
    o.width = p->draft_tokens;
    o.gpu_layers = p->gpu_layers;
    // The last byte of the v1 options ABI used to request zero resident experts.
    o.resident = p->reserved_v1 ? 0 : p->gpu_experts;
    o.cpu_kv = p->cpu_kv;
    o.chat = p->chat;
    return o;
}
} // namespace
extern "C" slave_options slave_default_options(void) {
    return {nullptr, nullptr, nullptr, 32, 512, 8, -1, -1, -1, 0, 0, 0};
}
extern "C" int slave_session_open(const slave_options *p, const slave_callbacks *cb,
                                  slave_session **handle, char *error, size_t capacity) {
    if (handle)
        *handle = nullptr;
    return checked(error, capacity, [&] {
        if (!handle)
            throw std::invalid_argument("Missing session output");
        *handle = new slave_session(options(p), cb ? *cb : slave_callbacks{});
    });
}
extern "C" int slave_session_append(slave_session *session, const char *text, int32_t tokens,
                                    slave_result *result, char *error, size_t capacity) {
    if (result)
        *result = {};
    return checked(error, capacity, [&] {
        if (!session || !text || !result)
            throw std::invalid_argument("Missing session, prompt or result");
        *result = session->engine.append(text, tokens);
    });
}
extern "C" void slave_session_close(slave_session *session) { delete session; }
extern "C" int slave_generate(const slave_options *p, const slave_callbacks *cb, slave_result *result,
                              char *error, size_t capacity) {
    if (result)
        *result = {};
    return checked(error, capacity, [&] {
        auto o = options(p);
        if (!result || !p->prompt || !*p->prompt || p->tokens < 1 || p->tokens > o.context)
            throw std::invalid_argument("Invalid prompt, generation limit or result");
        o.prompt = p->prompt;
        o.tokens = p->tokens;
        *result = slave::generate(o, cb ? *cb : slave_callbacks{});
    });
}
