#import <Metal/Metal.h>
#include "ggml-metal-device.h"
#include "dispatch.h"
#include "replay.h"
#include "slave-metal-shader.h"

extern "C" void *slave_metal_native_encoder(ggml_metal_encoder_t);
static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, int op) {
    static id<MTLComputePipelineState> states[SM_GATE_UP];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
      NSError *error = nil;
      id<MTLLibrary> library = [device newLibraryWithSource:@(slave_shader) options:nil error:&error];
      if (!library)
          GGML_ABORT("%s", error.localizedDescription.UTF8String);
      NSArray *names = @[
          @"sm_mask", @"sm_prefix", @"sm_top_tiles", @"sm_top_reduce", @"sm_expert_begin", @"sm_expert_end",
          @"sm_live_ids", @"sm_expert_sum", @"sm_conv4", @"sm_gate_norm", @"sm_add_norm", @"sm_features",
          @"sm_mtp_rerank", @"sm_gdn128", @"sm_gdn_restore", @"sm_hc_combine",
          @"sm_ple_iq4_nl", @"sm_ple_conv", @"sm_qsa_mask",
          @"sm_select_tiles", @"sm_mtp_subset_q6k", @"sm_route_top8", @"sm_hc_activate", @"sm_hc_combine_norm",
          @"sm_hc_q8_mix", @"sm_expert_hc_combine"
      ];
      for (NSUInteger i = 0; i < names.count; ++i) {
          id<MTLFunction> function = [library newFunctionWithName:names[i]];
          states[i] = sm_make_pipeline(device, function, &error);
          [function release];
          if (!states[i])
              GGML_ABORT("%s", error.localizedDescription.UTF8String);
      }
      [library release];
    });
    return states[op];
}
static void encode_expert(ggml_metal_encoder_t, const ggml_tensor *, const ggml_metal_buffer_id *);
extern "C" void slave_metal_encode(ggml_metal_encoder_t encoder, const ggml_tensor *t,
                                   const ggml_metal_buffer_id *b) {
    if (t->op_params[6] == SM_EXPERT_BEGIN || t->op_params[6] == SM_EXPERT_END) {
        if (!sm_record_expert(t, b))
            encode_expert(encoder, t, b);
        return;
    }
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)slave_metal_native_encoder(encoder);
    int op = t->op_params[6];
    [enc setComputePipelineState:pipeline(enc.device, op)];
    if (op == SM_GDN_RESTORE) {
        uint32_t args[] = {uint32_t(t->ne[0] / (128 * 128)), uint32_t(t->op_params[7])};
        for (int i = 0; i < 3; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32, args[0], 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return;
    }
    if (op == SM_GDN128) {
        const auto *q = t->src[0], *k = t->src[1], *v = t->src[2];
        uint32_t args[] = {uint32_t(q->ne[1]), uint32_t(v->ne[1]), uint32_t(v->ne[2]),
                           uint32_t(q->nb[2] / 16), uint32_t(k->nb[2] / 16),
                           uint32_t(t->src[3]->nb[1] / 4), uint32_t(t->src[4]->nb[1] / 4),
                           uint32_t(v->nb[2] / 4), uint32_t(t->op_params[7])};
        for (int i = 0; i < 10; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(32, args[1], 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return;
    }
    if (op == SM_MTP_RERANK) {
        auto *head = t->src[1];
        uint32_t args[] = {uint32_t(head->ne[0]), uint32_t(head->ne[1]), uint32_t(t->op_params[7])};
        for (int i = 0; i < 4; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:4];
        const NSUInteger tiles = t->ne[0] / 3;
        [enc dispatchThreadgroups:MTLSizeMake((tiles + 3) / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (op == SM_FEATURES) {
        uint32_t count = t->op_params[7], args[10] = {(uint32_t)t->src[0]->ne[0], count};
        for (int i = 0; i <= 8; ++i) {
            auto buf = b[i <= count ? i : 1];
            [enc setBuffer:(id<MTLBuffer>)buf.metal offset:buf.offs atIndex:i];
            if (i && i <= count)
                args[i + 1] = t->src[i - 1]->nb[1] / 4;
        }
        [enc setBytes:args length:sizeof(args) atIndex:9];
        [enc dispatchThreads:MTLSizeMake(args[0], count, t->ne[1])
            threadsPerThreadgroup:MTLSizeMake(MIN(256, args[0]), 1, 1)];
        return;
    }
    if (op == SM_PLE_IQ4) {
        uint32_t args[4] = {uint32_t(t->ne[0]), uint32_t(t->ne[1]), 0, 0};
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        [enc setBytes:args length:sizeof(args) atIndex:2];
        NSUInteger threads_x = NSUInteger(t->ne[0] / 2);
        [enc dispatchThreads:MTLSizeMake(threads_x, t->ne[1], 1)
            threadsPerThreadgroup:MTLSizeMake(MIN(256, threads_x), 1, 1)];
        return;
    }
    if (op == SM_PLE_CONV) {
        uint32_t channels = uint32_t(t->ne[0] * t->ne[1]);
        uint32_t args[4] = {channels, uint32_t(t->ne[2]), uint32_t(t->op_params[7]), uint32_t(t->op_params[8])};
        for (int i = 0; i < 7; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:7];
        [enc dispatchThreads:MTLSizeMake(channels, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(MIN(256, channels), 1, 1)];
        return;
    }
    if (op == SM_QSA_MASK) {
        uint32_t args[5] = {uint32_t(t->ne[0]), uint32_t(t->src[0]->ne[0]),
                            uint32_t(t->src[0]->nb[1] / sizeof(float)), uint32_t(t->op_params[7]),
                            uint32_t(t->op_params[8])};
        for (int i = 0; i < 3; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(t->ne[1], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (op == SM_SELECT_TILES) {
        uint32_t n_tiles = uint32_t(t->op_params[7]);
        uint32_t args[4] = {n_tiles, uint32_t(t->op_params[8]), uint32_t(t->ne[0]), 0};
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        [enc setBytes:args length:sizeof(args) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n_tiles + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    if (op == SM_MTP_SUBSET) {
        uint32_t args[4] = {uint32_t(t->src[0]->ne[0]), uint32_t(t->src[0]->ne[1]),
                            uint32_t(t->src[2]->ne[0]), 0};
        for (int i = 0; i < 4; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:4];
        NSUInteger groups = NSUInteger(t->ne[0] / 3);
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (op == SM_HC_ACTIVATE) {
        uint32_t rank = uint32_t(t->op_params[7]), hc = uint32_t(t->op_params[8]);
        uint32_t rows = uint32_t(t->op_params[9]), has_inj = uint32_t(t->op_params[10]);
        uint32_t stride = uint32_t(t->src[0]->nb[1] / sizeof(float));
        uint32_t args[5] = {rank, hc, rows, stride, has_inj};
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        [enc setBytes:args length:sizeof(args) atIndex:2];
        NSUInteger cols = rank + (has_inj ? hc : 0);
        [enc dispatchThreads:MTLSizeMake(cols, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(MIN(256, cols), 1, 1)];
        return;
    }
    if (op == SM_HC_COMBINE_NORM) {
        uint32_t hidden = uint32_t(t->op_params[7]), hc = uint32_t(t->op_params[8]), rows = uint32_t(t->op_params[9]);
        uint32_t inj_stride = uint32_t(t->src[2]->nb[1] / sizeof(float));
        uint32_t br_stride = uint32_t(t->src[1]->nb[1] / sizeof(float));
        uint32_t eps_bits = uint32_t(t->op_params[10]);
        uint32_t args[6] = {hidden, hc, rows, inj_stride, br_stride, eps_bits};
        for (int i = 0; i < 5; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(hc, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (op == SM_HC_Q8_MIX) {
        uint32_t rows = uint32_t(t->ne[1]);
        uint32_t lo_stride = uint32_t(t->src[1]->nb[1] / sizeof(float));
        uint32_t args[4] = {rows, lo_stride, 0, 0};
        for (int i = 0; i < 4; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (op == SM_EXPERT_HC_COMBINE) {
        uint32_t rows = uint32_t(t->op_params[7]);
        uint32_t has_norm = uint32_t(t->op_params[8]);
        uint32_t eps_bits = uint32_t(t->op_params[9]);
        uint32_t w_stride = uint32_t(t->src[2]->nb[1] / sizeof(float));
        uint32_t sg_stride = uint32_t(t->src[4]->nb[1] / sizeof(float));
        uint32_t inj_stride = uint32_t(t->src[5]->nb[1] / sizeof(float));
        uint32_t args[6] = {rows, w_stride, sg_stride, inj_stride, has_norm, eps_bits};
        for (int i = 0; i < 8; ++i) {
            auto buf = (i < 7 || has_norm) && b[i].metal ? b[i] : b[0];
            [enc setBuffer:(id<MTLBuffer>)buf.metal offset:buf.offs atIndex:i];
        }
        [enc setBytes:args length:sizeof(args) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(4, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (op == SM_ROUTE_TOP8) {
        uint32_t rows = uint32_t(t->src[0]->ne[1]);
        uint32_t stride = uint32_t(t->src[0]->nb[1] / sizeof(float));
        uint32_t dedup = uint32_t(t->ne[0] > int64_t(16 * rows));
        uint32_t args[4] = {rows, stride, dedup, uint32_t(t->op_params[7])};
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        [enc setBytes:args length:sizeof(args) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(rows * 32, 1, 1)];
        return;
    }
    if (op >= SM_LIVE_IDS) {
        uint32_t args[5]{};
        int count = 0;
        MTLSize grid = MTLSizeMake(t->ne[0], t->ne[1], 1), group = MTLSizeMake(MIN(256, t->ne[0]), 1, 1);
        if (op == SM_HC_COMBINE) {
            count = 4;
            args[0] = t->ne[0];
            args[1] = t->ne[1];
            args[2] = t->src[2]->nb[1] / sizeof(float);
            args[3] = t->src[1]->nb[1] / sizeof(float);
            grid = MTLSizeMake(t->ne[0], t->ne[2], 1);
        } else if (op == SM_LIVE_IDS) {
            count = 3;
            args[0] = t->ne[0];
            args[1] = t->src[0]->nb[1] / 4;
        } else if (op == SM_EXPERT_SUM) {
            count = 5;
            args[0] = t->ne[0];
            args[1] = t->src[0]->ne[1];
            args[2] = t->src[1]->nb[1] / 4;
            args[3] = t->src[3] != nullptr;
        } else if (op == SM_CONV4) {
            auto *x = t->src[0];
            count = 5;
            args[0] = x->ne[0];
            args[1] = x->ne[1];
            args[2] = x->nb[1] / 4;
            grid = MTLSizeMake(x->ne[0], 1, 1);
        } else if (op == SM_ADD_NORM) {
            count = 4;
            args[0] = t->src[0]->ne[0];
            args[1] = t->src[0]->ne[1];
            args[2] = t->op_params[7];
        } else {
            count = 4;
            args[0] = t->ne[0];
            args[1] = t->ne[1];
            args[2] = t->src[1]->nb[2] / 4;
            args[3] = t->op_params[7];
            args[4] = t->op_params[8];
        }
        for (int i = 0; i < count; ++i) {
            auto buf = b[i].metal ? b[i] : b[0];
            [enc setBuffer:(id<MTLBuffer>)buf.metal offset:buf.offs atIndex:i];
        }
        [enc setBytes:args length:sizeof(args) atIndex:count];
        if (op == SM_ADD_NORM)
            [enc dispatchThreadgroups:MTLSizeMake(args[1], 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        else if (op == SM_GATE_NORM)
            [enc dispatchThreadgroups:MTLSizeMake(t->ne[1], t->ne[2], 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        else
            [enc dispatchThreads:grid threadsPerThreadgroup:group];
        return;
    }
    [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
    const uint32_t *a = (const uint32_t *)(t->op_params + 7);
    [enc setBytes:a length:4 * sizeof(uint32_t) atIndex:2];
    if (op == SM_TOP_TILES || op == SM_TOP_REDUCE) {
        NSUInteger rows = op == SM_TOP_TILES ? t->ne[1] : a[1];
        [enc dispatchThreadgroups:MTLSizeMake(op == SM_TOP_TILES ? a[2] : rows, op == SM_TOP_TILES ? rows : 1,
                                              1)
            threadsPerThreadgroup:MTLSizeMake(op == SM_TOP_REDUCE ? 256 : 32, 1, 1)];
    } else {
        [enc dispatchThreads:MTLSizeMake(t->ne[0], t->ne[1], 1)
            threadsPerThreadgroup:MTLSizeMake(MIN(t->ne[0], 256), 1, 1)];
    }
}

#include "expert_jobs.h"
#include <cstring>
extern "C" void slave_metal_event(ggml_metal_encoder_t, id<MTLSharedEvent>, uint64_t, bool);
struct ExpertStorage {
    id<MTLBuffer> buffer;
    MTLSharedEventListener *listener;
    dispatch_queue_t queue;
};
extern "C" void *sm_storage_create(size_t bytes) {
    @autoreleasepool {
        auto *s = new ExpertStorage{};
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        s->buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        [device release];
        s->queue = dispatch_queue_create("slave.experts", DISPATCH_QUEUE_SERIAL);
        s->listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:s->queue];
        if (!s->listener || !s->buffer) {
            sm_storage_free(s);
            return nullptr;
        }
        return s;
    }
}
extern "C" void sm_storage_free(void *ptr) {
    auto *s = static_cast<ExpertStorage *>(ptr);
    if (s) {
        [s->buffer release];
        [s->listener release];
        dispatch_release(s->queue);
        delete s;
    }
}
extern "C" void sm_storage_drain(void *ptr) {
    if (auto *s = static_cast<ExpertStorage *>(ptr))
        dispatch_sync(s->queue, ^{
                      });
}
extern "C" void *sm_event_create() {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    auto event = [device newSharedEvent];
    [device release];
    return event;
}
extern "C" void sm_event_free(void *event) { [(id<MTLSharedEvent>)event release]; }

static void encode_expert(ggml_metal_encoder_t encoder, const ggml_tensor *t, const ggml_metal_buffer_id *b) {
    sm_expert_job *job;
    memcpy(&job, t->op_params + 10, sizeof(job));
    auto *s = static_cast<ExpertStorage *>(job->storage);
    auto event = (id<MTLSharedEvent>)job->event;
    uint64_t ready = 2 * job->epoch - 1;
    const bool begin = t->op_params[6] == SM_EXPERT_BEGIN;
    const uint32_t width = t->op_params[7], top = t->op_params[8], rows = t->ne[1];
    const int live = MIN((int)rows, job->live);
    if (!begin)
        slave_metal_event(encoder, event, ready + 1, false);
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)slave_metal_native_encoder(encoder);
    [enc setComputePipelineState:pipeline(enc.device, t->op_params[6])];
    unsigned int a[] = {width,
                        top,
                        rows,
                        (uint32_t)live,
                        (uint32_t)(t->src[begin ? 0 : 1]->nb[1] / 4),
                        begin ? (uint32_t)(t->src[1]->nb[1] / 4) : 0,
                        begin ? (uint32_t)(t->src[2]->nb[1] / 4) : 0,
                        (uint32_t)(!begin && t->src[2] != nullptr)};
    int count = begin ? 5 : 4;
    for (int i = 0; i < count; ++i) {
        auto id = b[i];
        if (!id.metal)
            id = b[0]; // unused 'down' binding when all routed jobs are on CPU
        [enc setBuffer:(__typeof__(s->buffer))id.metal offset:id.offs atIndex:i];
    }
    [enc setBuffer:s->buffer offset:0 atIndex:count];
    [enc setBytes:a length:sizeof(a) atIndex:count + 1];
    [enc dispatchThreads:MTLSizeMake(begin ? MAX(top, width) : width, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(MIN(width, 256), 1, 1)];
    if (begin) {
        [event notifyListener:s->listener
                      atValue:ready
                        block:^(id<MTLSharedEvent> signaled, uint64_t value) {
                          job->compute(job->context, (float *)s->buffer.contents, rows, live);
                          signaled.signaledValue = ready + 1;
                        }];
        slave_metal_event(encoder, event, ready, true);
    }
}
