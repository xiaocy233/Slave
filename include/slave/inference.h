#ifndef SLAVE_INFERENCE_H
#define SLAVE_INFERENCE_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct slave_options {
    const char *model;
    const char *draft; /* optional matching DFlash or MTP GGUF */
    const char *prompt;
    int32_t tokens, context, threads, draft_tokens; /* -1 chooses the draft width */
    int32_t gpu_layers, gpu_experts; /* -1 selects automatic placement */
    uint8_t chat, cpu_kv;
    uint8_t reserved_v1; /* initialize to zero via slave_default_options() */
} slave_options;

/* Optional tuning for the native runtime. Keep the original options ABI
 * usable by callers that were compiled before expert offload was added. */
typedef struct slave_runtime_options {
    uint32_t struct_size;
    int32_t pin_expert_layers; /* deprecated/ignored: dynamic expert caching is always enabled */
    int32_t expert_prefetch, cpu_expert_cap, expert_threads;
    int32_t prefill_rows, mtp_vocab_tiles; /* MTP / CUDA DFlash dynamic tiles: -1 auto, 0 full vocabulary */
    uint8_t thinking;
    const char *kv_ssd_dir; /* optional directory for SSD-backed QSA KV archive */
    int32_t kv_gpu_mb;      /* -1 automatic GPU QSA KV slot budget, 0 disables persistent slots */
    int32_t kv_host_mb;     /* -1 automatic host QSA KV page cache budget, 0 disables host cache */
    uint8_t no_online_tune; /* nonzero disables default online (p, c) search in dynamic cache mode */
    const char *tune_profile; /* optional path to hardware-aware autotune JSON profile */
    const char *reasoning_effort; /* optional: "off", "low", "medium", "high", "xhigh" */
    const char *tools_json;       /* optional JSON array/object of function tool definitions */
} slave_runtime_options;

typedef struct slave_callbacks {
    void *user;
    /* Return zero to cancel after receiving this token. UTF-8 can cross token boundaries. */
    int (*token)(void *, int32_t id, const char *bytes, size_t size);
    /* Called between completed passes. Edit slot -> expert IDs in place; -1 empties a slot. */
    void (*place)(void *, int32_t round, int32_t layer, int32_t *slots, size_t capacity);
    /* Keep a prefix of these proposed IDs, including a zero-length prefix. */
    size_t (*keep)(void *, int32_t position, const int32_t *proposal, size_t count);
    /* At allocation, return nonzero to keep this attention layer's KV and attention on the CPU. */
    int (*host_kv)(void *, int32_t layer, uint8_t is_draft);
} slave_callbacks;

typedef struct slave_result {
    const char *mode;
    int32_t prompt_tokens, generated, rounds, proposed, verified, accepted, rollbacks, target_plans,
        target_runs;
    uint64_t cpu_assignments, gpu_assignments, captured_passes;
    double prefill_ms, decode_ms;
} slave_result;

slave_options slave_default_options(void);
slave_runtime_options slave_default_runtime_options(void);
typedef struct slave_session slave_session;
/* One caller, one sequence. The callbacks and their user data live until close.
 * Each append reuses the model, graph plans and committed conversation state.
 * The prompt and tokens fields of options are only used by slave_generate. */
int slave_session_open(const slave_options *, const slave_callbacks *, slave_session **, char *error,
                       size_t error_capacity);
int slave_session_open_ex(const slave_options *, const slave_runtime_options *, const slave_callbacks *,
                          slave_session **, char *error, size_t error_capacity);
int slave_session_append(slave_session *, const char *text, int32_t max_tokens, slave_result *,
                         char *error, size_t error_capacity);
int slave_session_reset(slave_session *, char *error, size_t error_capacity);
void slave_session_close(slave_session *);
/* Synchronous single-sequence entry point. Returns zero on success. */
int slave_generate(const slave_options *, const slave_callbacks *, slave_result *, char *error,
                   size_t error_capacity);
int slave_generate_ex(const slave_options *, const slave_runtime_options *, const slave_callbacks *,
                      slave_result *, char *error, size_t error_capacity);

#ifdef __cplusplus
}
#endif
#endif
