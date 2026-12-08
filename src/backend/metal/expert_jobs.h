#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
struct sm_expert_job {
    void *layer;
    void *storage;
    int index;
    int live;
};
struct sm_dispatched_job {
    void *layer;
    int *routed_out;
    float *work_buf;
    int rows;
    int live;
    int pred_mode;
    int flags;
    uint64_t seq;
};
void *sm_storage_create(size_t bytes);
bool sm_storage_resize(void *storage, size_t bytes);
void sm_storage_free(void *storage);
int *sm_storage_layer_map(void *storage, int layer_idx);
bool sm_storage_next_job(void *storage, struct sm_dispatched_job *out, const volatile bool *active);
void sm_storage_signal_ready(void *storage, uint64_t seq);
void sm_storage_signal_done(void *storage, uint64_t seq);
uint64_t sm_storage_arm_ple(void *storage, const void *input);
void sm_storage_disarm_ple(void *storage);
void sm_storage_signal_ple(void *storage, uint64_t seq);
#ifdef __cplusplus
}
#endif
