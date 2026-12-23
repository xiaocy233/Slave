#pragma once
#include "memory.hpp"
#include "pass.hpp"
#include <map>

namespace qwenedge::native {

class Plan;

class Runner {
    Devices &devices;
    Weights &model, &target;
    const Memory *source;
    Experts *split;
    int bucket = 0;
    bool capture_decode = false;

  public:
    uint64_t replays = 0;
    Shape shape;
    Memory memory;

  private:
    // Shared backing buffer must outlive all plans that alias into it.
    ggml_backend_buffer_type_t shared_decode_buft = nullptr;
    // Graphs reference state buffers. Release the graphs first.
    std::map<std::pair<Pass, int>, std::unique_ptr<Plan>> plans;
    Schedule recycled_prefill_sched;
    int recycled_prefill_nodes = 0;
    std::future<void> ple_prefetch_future;
    std::vector<int> next_ple_tokens;
    int next_ple_pos = 0;
    int prefill_window_hint = 0;
    int decode_window_hint = 0;

    int graph_window(Pass, int pos, int rows) const;
    Plan &acquire_plan(Pass, int pos, int rows, Runner *draft);

  public:
    int builds = 0, runs = 0;
    ~Runner();
    static void warmup(Devices &, Weights &, const Shape &, int rows, const RunnerConfig &);
    void release_plans();
    void release_prefill_plans();
    void recycle_prefill_plans();
    void reset();
    void advise_ple(int pos, std::span<const int> tokens);
    void prefetch_inputs(int pos, std::span<const int> tokens);
    void queue_ple_prefetch(int pos, std::span<const int> tokens);
    void wait_ple_prefetch();
    void set_prefill_window_hint(int hint) { prefill_window_hint = hint; }
    void set_decode_window_hint(int hint) { decode_window_hint = hint; }
    bool has_plan(Pass pass, int rows) const { return plans.contains({pass, rows}); }
    void set_experts(Experts *ex) { split = ex; }
#ifdef QWENEDGE_HAS_CUDA
    void set_live_rule(float slope_ratio, float acc_scale) {
        memory.live_slope_ratio = slope_ratio;
        memory.live_acc_scale = acc_scale;
    }
#endif
    size_t measure_graph(Pass, int rows, Experts *ex = nullptr, Runner *proposal = nullptr);
    void prewarm_plan(Pass p, int rows, bool recycle_to_pool = false);
    void commit_mtp(Runner &draft, int accepted_rows);
    void commit_tree(int pos, std::span<const int> path, Runner *draft = nullptr);
    Runner(Devices &, Weights &, Weights &, const qwenedge_callbacks &, const RunnerConfig &);
    std::vector<int> run(Pass, int pos, int rollback, std::span<const int>, std::vector<float> *confidence = nullptr,
                         Runner *draft = nullptr, int seed_offset = 0);
};

} // namespace qwenedge::native
