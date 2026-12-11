#import <Metal/Metal.h>
#include "replay.h"
#include "ggml-metal-device.h"
#include "dispatch.h"
#include <array>
#include <algorithm>
#include <vector>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <chrono>
#include <condition_variable>

// The system-scope release protocol follows Splash's host_step_wait kernel
// (runtime/metal/kernels/host_step.metal), Apache-2.0; see LICENSE.splash.txt.
extern "C" id<MTLComputePipelineState> sm_expert_awake_pipeline(id<MTLDevice> device) {
    const char *enabled=std::getenv("SLAVE_EXPERT_AWAKE");
    const char *host = std::getenv("SLAVE_EXPERT_HOST_STEP");
    if ((!enabled || !std::atoi(enabled)) && (!host || !std::atoi(host))) return nil;
    static id<MTLComputePipelineState> pipeline=nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source=@R"MSL(
#pragma METAL internals : enable
#include <metal_stdlib>
using namespace metal;
kernel void slave_host_wait(volatile coherent(system) device const uint *released [[buffer(0)]],
                           constant uint2 &args [[buffer(1)]], device uint *seen [[buffer(2)]]) {
    for(uint i=0;i<args.y;++i) {
        atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,static_cast<thread_scope>(3));
        if(as_type<int>(released[0]-args.x)>=0) { seen[1]=i; seen[0]=args.x; return; }
    }
}
)MSL";
        NSError *error=nil;
        id<MTLLibrary> library=[device newLibraryWithSource:source options:nil error:&error];
        id<MTLFunction> function=[library newFunctionWithName:@"slave_host_wait"];
        id<MTLComputePipelineState> candidate=function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
        [function release]; [library release];
        if (!candidate) { fprintf(stderr,"SLAVE_EXPERT_AWAKE unsupported: %s\n",error.localizedDescription.UTF8String); return; }
        id<MTLCommandQueue> queue=[device newCommandQueue];
        id<MTLBuffer> counter=[device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        bool passed=false;
        if (counter && queue) for(int delay : {2,10}) {
            memset(counter.contents,0,4096);
            id<MTLCommandBuffer> cb=[queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
            const uint32_t args[]={1,1u<<18};
            [enc setComputePipelineState:candidate];
            [enc setBuffer:counter offset:0 atIndex:0];
            [enc setBytes:args length:sizeof(args) atIndex:1];
            [enc setBuffer:counter offset:256 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilScheduled];
            std::this_thread::sleep_for(std::chrono::milliseconds(delay));
            __atomic_store_n(static_cast<uint32_t *>(counter.contents),1u,__ATOMIC_RELEASE);
            [cb waitUntilCompleted];
            const auto *seen=reinterpret_cast<const uint32_t *>(static_cast<const char *>(counter.contents)+256);
            if (cb.status==MTLCommandBufferStatusCompleted && seen[0]==1 && seen[1]>0) { passed=true; break; }
        }
        [counter release]; [queue release];
        if (passed) pipeline=candidate; else [candidate release];
        fprintf(stderr,"SLAVE_EXPERT_AWAKE coherence_probe=%s\n",passed ? "passed" : "failed; event-only fallback");
    });
    return pipeline;
}

// Host writes are published before the consumer buffer is committed. Keep
// the preceding bounded spin alive until that commit, following Splash's
// HostSteps::stepReturned / HostStepRunner release order (Apache-2.0).
namespace {
struct HostPending {
    id<MTLCommandBuffer> command;
    id<MTLSharedEvent> event;
    uint64_t value;
    id<MTLBuffer> counter;
    size_t offset;
};
std::mutex host_submit_mutex;
std::condition_variable host_submitted;
std::vector<HostPending> host_pending;
void host_commit(const HostPending &p) {
    [p.command commit];
    if (p.counter) __atomic_store_n(reinterpret_cast<uint32_t *>(
        static_cast<char *>(p.counter.contents)+p.offset),uint32_t(p.value),__ATOMIC_RELEASE);
}
}
extern "C" void sm_hoststep_submit(id<MTLCommandBuffer> command, id<MTLSharedEvent> event,
                                  uint64_t value, id<MTLBuffer> counter, size_t offset) {
    if (!event) { [command commit]; return; }
    std::lock_guard lock(host_submit_mutex);
    HostPending p{command,event,value,counter,offset};
    if (event.signaledValue >= value) host_commit(p);
    else {
        [command retain]; [event retain]; [counter retain];
        host_pending.push_back(p);
    }
    host_submitted.notify_all();
}
extern "C" void sm_hoststep_signal(id<MTLSharedEvent> event) {
    std::lock_guard lock(host_submit_mutex);
    for (size_t i=0;i<host_pending.size();) {
        auto p=host_pending[i];
        if (p.event != event || event.signaledValue < p.value) { ++i; continue; }
        host_commit(p);
        [p.command release]; [p.event release]; [p.counter release];
        host_pending.erase(host_pending.begin()+i);
    }
    host_submitted.notify_all();
}
extern "C" void sm_hoststep_wait_submitted(id<MTLCommandBuffer> command) {
    if (command.status >= MTLCommandBufferStatusCommitted) return;
    std::unique_lock lock(host_submit_mutex);
    host_submitted.wait(lock,[&] { return command.status >= MTLCommandBufferStatusCommitted; });
}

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
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buffer
                         indirectBufferOffset:(NSUInteger)offset
                        threadsPerThreadgroup:(MTLSize)group {
    // The ICB recorder supports fixed grids. Let the caller fall back to
    // ordinary encoding when an expert pass reads its grid from the GPU.
    valid_ = NO;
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
