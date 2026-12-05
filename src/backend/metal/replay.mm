#import <Metal/Metal.h>
#include "replay.h"
#include "ggml-metal-device.h"
#include "dispatch.h"
#include <array>
#include <algorithm>
#include <vector>

// A Plan owns all ICBs and their constants. GGML keeps weights, KV and graph
// scratch allocations at fixed addresses until that Plan is destroyed.
constexpr NSUInteger chunk_size = 256, max_bindings = 31;
struct Binding {
    id<MTLBuffer> buffer;
    NSUInteger offset;
};
@interface SMRecordingEncoder : NSObject {
  @public
    id<MTLDevice> device_;
    NSMutableArray *chunks_, *owners_;
    NSMutableSet *resources_;
    std::array<Binding, max_bindings> bindings_;
    std::array<NSUInteger, 8> local_;
    id<MTLComputePipelineState> pipeline_;
    id<MTLBuffer> constants_;
    NSUInteger cursor_, count_;
    BOOL barrier_, valid_;
}
@end
@implementation SMRecordingEncoder
- (instancetype)initWithDevice:(id<MTLDevice>)device {
    if ((self = [super init])) {
        device_ = device;
        chunks_ = [NSMutableArray new];
        owners_ = [NSMutableArray new];
        resources_ = [NSMutableSet new];
        valid_ = YES;
    }
    return self;
}
- (void)dealloc {
    [resources_ release];
    [owners_ release];
    [chunks_ release];
    [super dealloc];
}
- (id<MTLDevice>)device {
    return device_;
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p {
    pipeline_ = p;
    bindings_.fill({nil, 0});
    local_.fill(0);
    if (!p.supportIndirectCommandBuffers)
        valid_ = NO;
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    if (i >= bindings_.size() || offset > UINT32_MAX) {
        valid_ = NO;
        return;
    }
    bindings_[i] = {buffer, offset};
    if (buffer)
        [resources_ addObject:buffer];
}
- (void)setBytes:(const void *)data length:(NSUInteger)n atIndex:(NSUInteger)i {
    if (!valid_)
        return;
    // The same buffer holds constant arguments from many kernels. Keep offsets
    // at Metal's constant-buffer alignment, including after variable-size args.
    if (!constants_ || cursor_ + n > constants_.length) {
        constants_ = [device_ newBufferWithLength:MAX(65536, n) options:MTLResourceStorageModeShared];
        if (!constants_) {
            valid_ = NO;
            return;
        }
        [owners_ addObject:constants_];
        [constants_ release];
        cursor_ = 0;
    }
    memcpy((char *)constants_.contents + cursor_, data, n);
    [self setBuffer:constants_ offset:cursor_ atIndex:i];
    cursor_ = (cursor_ + n + 255) & ~NSUInteger(255);
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)i {
    if (i < local_.size())
        local_[i] = length;
    else
        valid_ = NO;
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    barrier_ = YES;
}
- (void)endEncoding {
}
- (void)dispatch:(MTLSize)grid threads:(MTLSize)group exact:(BOOL)exact {
    if (!valid_)
        return;
    if (count_ % chunk_size == 0) {
        MTLIndirectCommandBufferDescriptor *desc = [MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes =
            MTLIndirectCommandTypeConcurrentDispatch | MTLIndirectCommandTypeConcurrentDispatchThreads;
        desc.inheritBuffers = NO;
        desc.inheritPipelineState = NO;
        desc.maxKernelBufferBindCount = max_bindings;
        id<MTLIndirectCommandBuffer> icb =
            [device_ newIndirectCommandBufferWithDescriptor:desc
                                            maxCommandCount:chunk_size
                                                    options:MTLResourceStorageModeShared];
        [desc release];
        if (!icb) {
            valid_ = NO;
            return;
        }
        [chunks_ addObject:icb];
        [icb release];
    }
    id<MTLIndirectCommandBuffer> icb = [chunks_ lastObject];
    id<MTLIndirectComputeCommand> cmd = [icb indirectComputeCommandAtIndex:count_ % chunk_size];
    [cmd setComputePipelineState:pipeline_];
    if (barrier_) {
        [cmd setBarrier];
        barrier_ = NO;
    }
    for (NSUInteger i = 0; i < bindings_.size(); ++i)
        if (bindings_[i].buffer)
            [cmd setKernelBuffer:bindings_[i].buffer offset:bindings_[i].offset atIndex:i];
    for (NSUInteger i = 0; i < local_.size(); ++i)
        if (local_[i])
            [cmd setThreadgroupMemoryLength:local_[i] atIndex:i];
    if (exact)
        [cmd concurrentDispatchThreads:grid threadsPerThreadgroup:group];
    else
        [cmd concurrentDispatchThreadgroups:grid threadsPerThreadgroup:group];
    ++count_;
}
- (void)dispatchThreadgroups:(MTLSize)grid threadsPerThreadgroup:(MTLSize)group {
    [self dispatch:grid threads:group exact:NO];
}
- (void)dispatchThreads:(MTLSize)grid threadsPerThreadgroup:(MTLSize)group {
    [self dispatch:grid threads:group exact:YES];
}
@end

struct MetalPlan {
    struct HostBoundary {
        NSUInteger position;
        const ggml_tensor *node;
        std::array<ggml_metal_buffer_id, GGML_MAX_SRC + 1> buffers;
    };
    SMRecordingEncoder *encoder = nil;
    std::vector<HostBoundary> boundaries;
    std::vector<id<MTLResource>> resources;
    id<MTLResidencySet> residency = nil;
};
static thread_local MetalPlan *active = nullptr;
static thread_local bool capture = false;
extern "C" void *sm_plan_create() { return new MetalPlan; }
extern "C" void sm_plan_free(void *ptr) {
    auto *p = static_cast<MetalPlan *>(ptr);
    if (p) {
        [p->residency release];
        [p->encoder release];
        delete p;
    }
}
extern "C" void sm_plan_bind(void *ptr, bool record_only) {
    active = static_cast<MetalPlan *>(ptr);
    capture = record_only;
}
extern "C" bool sm_plan_bound() { return active != nullptr; }
extern "C" bool sm_plan_record_only() { return capture; }
extern "C" bool sm_plan_ready(void *ptr) {
    auto *p = static_cast<MetalPlan *>(ptr);
    return p && p->encoder && p->encoder->valid_ && p->encoder->count_ > 0;
}
extern "C" id sm_recording_encoder() { return active && capture ? active->encoder : nil; }
extern "C" void sm_plan_start(id<MTLDevice> device) {
    active->encoder = [[SMRecordingEncoder alloc] initWithDevice:device];
}
extern "C" void sm_plan_finish() {
    if (!sm_plan_ready(active))
        return;
    for (id<MTLResource> r in active->encoder->resources_)
        active->resources.push_back(r);
    MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
    desc.initialCapacity = active->resources.size();
    active->residency = [active->encoder->device_ newResidencySetWithDescriptor:desc error:nil];
    [desc release];
    if (active->residency) {
        for (auto r : active->resources)
            [active->residency addAllocation:r];
        [active->residency commit];
    }
}
extern "C" bool sm_record_expert(const ggml_tensor *node, const ggml_metal_buffer_id *buffers) {
    if (!capture || !active)
        return false;
    MetalPlan::HostBoundary boundary{active->encoder->count_, node, {}};
    std::copy_n(buffers, boundary.buffers.size(), boundary.buffers.begin());
    active->boundaries.push_back(boundary);
    return true;
}

static void execute_range(id<MTLComputeCommandEncoder> enc, NSUInteger begin, NSUInteger end) {
    auto *stored = active->encoder;
    if (begin == end)
        return;
    if (!active->residency)
        [enc useResources:active->resources.data()
                    count:active->resources.size()
                    usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    while (begin < end) {
        NSUInteger offset = begin % chunk_size, length = MIN(end - begin, chunk_size - offset);
        id<MTLIndirectCommandBuffer> chunk = stored->chunks_[begin / chunk_size];
        [enc executeCommandsInBuffer:chunk withRange:NSMakeRange(offset, length)];
        begin += length;
        if (begin < end)
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}
extern "C" bool sm_plan_submit(id<MTLCommandBuffer> cb) {
    if (!sm_plan_ready(active))
        return false;
    if (active->residency)
        [cb useResidencySet:active->residency];
    auto wrapper = ggml_metal_encoder_init(cb, true);
    auto encoder = [&]() { return (id<MTLComputeCommandEncoder>)slave_metal_native_encoder(wrapper); };
    NSUInteger begin = 0;
    for (const auto &b : active->boundaries) {
        execute_range(encoder(), begin, b.position);
        [encoder() memoryBarrierWithScope:MTLBarrierScopeBuffers];
        slave_metal_encode(wrapper, b.node, b.buffers.data());
        [encoder() memoryBarrierWithScope:MTLBarrierScopeBuffers];
        begin = b.position;
    }
    execute_range(encoder(), begin, active->encoder->count_);
    ggml_metal_encoder_end_encoding(wrapper);
    ggml_metal_encoder_free(wrapper);
    return true;
}
extern "C" id<MTLComputePipelineState> sm_make_pipeline(id<MTLDevice> dev, id<MTLFunction> fn,
                                                        NSError **error) {
    MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.supportIndirectCommandBuffers = YES;
    id<MTLComputePipelineState> state = [dev newComputePipelineStateWithDescriptor:desc
                                                                           options:MTLPipelineOptionNone
                                                                        reflection:nil
                                                                             error:error];
    [desc release];
    return state ? state : [dev newComputePipelineStateWithFunction:fn error:error];
}
