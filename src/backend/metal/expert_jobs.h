#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
struct sm_expert_job {
    void *context, *storage, *event;
    uint64_t epoch;
    int live;
    void (*compute)(void *context, float *buffer, int rows, int live);
};
void *sm_storage_create(size_t bytes);
void sm_storage_free(void *);
void sm_storage_drain(void *);
void *sm_event_create(void);
void sm_event_free(void *);
#ifdef __cplusplus
}
#endif
