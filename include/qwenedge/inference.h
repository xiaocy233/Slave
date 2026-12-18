#ifndef QWENEDGE_INFERENCE_H
#define QWENEDGE_INFERENCE_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct qwenedge_options {
    const char *model;
    const char *draft; /* optional matching DFlash or MTP GGUF */
    const char *prompt;
    int32_t tokens, context, threads, draft_tokens; /* -1 chooses the draft width */
    int32_t gpu_layers, gpu_experts;                /* -1 selects automatic placement */
    uint8_t chat, cpu_kv;
} qwenedge_options;

/* Special budget sentinels for qwenedge_runtime_options.kv_gpu_mb and kv_host_mb: */
#define QWENEDGE_KV_BUDGET_UNLIMITED (-1) /* no explicit cap; fill this tier before spilling */
#define QWENEDGE_KV_BUDGET_AUTO      (-2) /* automatic optimal/safe budget (default) */

/* Initialize with qwenedge_default_runtime_options() before overriding fields. */
typedef struct qwenedge_runtime_options {
    uint32_t struct_size;
    int32_t expert_prefetch, cpu_expert_cap, expert_threads;
    int32_t prefill_rows, mtp_vocab_tiles; /* prefill_rows: 0 auto, 1..4096; mtp_vocab_tiles: -1 auto, 0 full vocab (MTP) */
    uint8_t thinking;
    const char *kv_ssd_dir;       /* optional directory for SSD-backed QSA KV archive (NULL/empty or invalid disables) */
    int32_t kv_gpu_mb;            /* GPU KV MiB: QWENEDGE_KV_BUDGET_AUTO (-2, default), -1 unlimited, 0 off, >0 cap */
    int32_t kv_host_mb;           /* host KV MiB: QWENEDGE_KV_BUDGET_AUTO (-2, default), -1 unlimited, 0 off, >0 cap */
    uint8_t no_online_tune;       /* nonzero disables default online (p, c) search in dynamic cache mode */
    const char *tune_profile;     /* optional path to hardware-aware autotune JSON profile */
    const char *reasoning_effort; /* optional: "off", "low", "medium", "high", "xhigh" */
    const char *tools_json;       /* optional JSON array/object of function tool definitions */
} qwenedge_runtime_options;

typedef struct qwenedge_callbacks {
    void *user;
    /* Return zero to cancel after receiving this token. UTF-8 can cross token boundaries. */
    int (*token)(void *, int32_t id, const char *bytes, size_t size);
    /* Called between completed passes. Edit slot -> expert IDs in place; -1 empties a slot. */
    void (*place)(void *, int32_t round, int32_t layer, int32_t *slots, size_t capacity);
    /* Keep a prefix of these proposed IDs, including a zero-length prefix. */
    size_t (*keep)(void *, int32_t position, const int32_t *proposal, size_t count);
    /* At allocation, return nonzero to keep this attention layer's KV and attention on the CPU. */
    int (*host_kv)(void *, int32_t layer, uint8_t is_draft);
} qwenedge_callbacks;

typedef struct qwenedge_result {
    const char *mode;
    int32_t prompt_tokens, generated, rounds, proposed, verified, accepted, rollbacks, target_plans, target_runs;
    uint64_t cpu_assignments, gpu_assignments, captured_passes;
    double prefill_ms, decode_ms;
} qwenedge_result;

qwenedge_options qwenedge_default_options(void);
qwenedge_runtime_options qwenedge_default_runtime_options(void);
typedef struct qwenedge_session qwenedge_session;
/* One caller, one sequence. The callbacks and their user data live until close.
 * Each append reuses the model, graph plans and committed conversation state.
 * The prompt and tokens fields of options are only used by qwenedge_generate. */
int qwenedge_session_open(const qwenedge_options *, const qwenedge_callbacks *, qwenedge_session **, char *error,
                          size_t error_capacity);
int qwenedge_session_open_ex(const qwenedge_options *, const qwenedge_runtime_options *, const qwenedge_callbacks *,
                             qwenedge_session **, char *error, size_t error_capacity);
int qwenedge_session_append(qwenedge_session *, const char *text, int32_t max_tokens, qwenedge_result *, char *error,
                            size_t error_capacity);
int qwenedge_session_reset(qwenedge_session *, char *error, size_t error_capacity);
void qwenedge_session_close(qwenedge_session *);
/* Synchronous single-sequence entry point. Returns zero on success. */
int qwenedge_generate(const qwenedge_options *, const qwenedge_callbacks *, qwenedge_result *, char *error,
                      size_t error_capacity);
int qwenedge_generate_ex(const qwenedge_options *, const qwenedge_runtime_options *, const qwenedge_callbacks *,
                         qwenedge_result *, char *error, size_t error_capacity);

#ifdef __cplusplus
}
#endif
#endif
