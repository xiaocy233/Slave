#pragma once
#include "architecture.hpp"
#include "chat_tools.hpp"
#include "ggml.h"
#include "gguf.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <memory>
#include <span>
#include <string>
#include <vector>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace qwenedge::native {
using Tensor = ggml_tensor;
template <class T, auto Free> struct Deleter {
    void operator()(T *p) const { Free(p); }
};
template <class T, auto Free> using Owner = std::unique_ptr<T, Deleter<T, Free>>;
using Arena = Owner<ggml_context, ggml_free>;
using Buffer = Owner<ggml_backend_buffer, ggml_backend_buffer_free>;
using Device = Owner<ggml_backend, ggml_backend_free>;
using Schedule = Owner<ggml_backend_sched, ggml_backend_sched_free>;
Arena arena(size_t bytes);
size_t expert_pack_budget();
void discard_mapped_pages(const Tensor &tensor);
std::string shard_path(const std::string &first, int one_based_index, int count);
struct Devices {
    Device cpu, gpu;
    std::vector<ggml_backend_t> order;
    Devices(int threads, int layers);
    ggml_backend_t fast() const { return order.front(); }
};
class Mapping;
class GpuMoe;
class DraftExpertCache;
class MappedEmbedding;
class MappedDflashCodebooks;
#ifdef __APPLE__
class PleRowCache;
#endif
class PleWarmer;
#ifdef _WIN32
class WindowsPleReader;
class WindowsPlePool;
#endif
enum class EmbeddedMtp { Load, Skip };
struct Part {
    std::unique_ptr<Mapping> file;
    Owner<gguf_context, gguf_free> header;
    Arena directory;
    Buffer host;
    std::vector<Buffer> device_buffers;
    explicit Part(const std::string &path);
    ~Part();
};
struct Weights : Part {
    std::vector<std::unique_ptr<Part>> parts;
    bool canonical_q6 = false, resident_backbone = false, mtp_full_vocab = false;
    size_t skipped_mtp_bytes = 0;
    int mtp_vocab_tiles = 0, mtp_tile_width = 128;
    int minimum_graph_window = 0;
    std::unique_ptr<GpuMoe> gpu_moe;
    std::shared_ptr<DraftExpertCache> mtp_cache;
    std::unique_ptr<Mapping> embedding_file_view;
    std::shared_ptr<MappedEmbedding> mapped_embedding;
    std::shared_ptr<MappedDflashCodebooks> mapped_dflash_codebooks;
    Arena dflash_codebook_views;
    Buffer dflash_codebook_buffer;
    Tensor *host_token_embedding = nullptr;
    size_t host_token_embedding_bytes = 0;
#ifdef __APPLE__
    mutable std::unique_ptr<PleRowCache> ple_cache;
#endif
    std::unique_ptr<PleWarmer> ple_warmer;
#ifdef _WIN32
    std::unique_ptr<WindowsPleReader> windows_ple;
    std::unique_ptr<WindowsPlePool> windows_ple_pool;
    bool gather_windows_ple(const Tensor &, std::span<const int>, void *) const;
    bool windows_ple_missing(std::span<const int>) const;
    bool has_windows_ple() const { return bool(windows_ple) || bool(windows_ple_pool); }
#endif
    struct ProjectionSlice {
        Tensor *matrix;
        int64_t offset;
    };
    Arena projection_views, router_word_views, dflash_affine_views;
    Buffer dflash_affine_buffer;
    Arena dense_plane_views;
    Buffer dense_plane_buffer;
    size_t dense_plane_host_bytes = 0;
    std::unordered_map<const Tensor *, Tensor *> dense_plane_weights;
    size_t dflash_affine_host_bytes = 0;
    std::unordered_map<const Tensor *, Tensor *> dflash_affine_weights;
    Buffer router_word_buffer;
    std::unordered_map<const Tensor *, Tensor *> router_words;
    std::unordered_map<const Tensor *, ProjectionSlice> projections, kv_projections;
    std::unordered_map<std::string, Tensor *> by_name;
    const Architecture &architecture;
    const ModelDimensions dimensions;
    explicit Weights(const std::string &path);
    Weights(const std::string &path, Devices &dev, int gpu_layers, bool cpu_experts, bool draft = false);
    void place_tensors(Devices &dev, int gpu_layers, bool cpu_experts, bool draft = false,
                       EmbeddedMtp embedded_mtp = EmbeddedMtp::Load, bool compact_ple = false);
    size_t embedded_mtp_weight_bytes() const;
    size_t dflash_codebook_device_bytes(Devices &) const;
    bool place_dflash_codebooks_on_device(Devices &);
    void warm_host_ple();
    void wait_host_ple();
    bool is_ple_warm() const;
    ~Weights();
    static std::string layer_name(int i, const char *tensor);
    Tensor *find(const std::string &name) const;
    Tensor *get(const std::string &name) const;
    struct TensorSource {
        std::string path;
        size_t offset = 0;
    };
    TensorSource tensor_source(const Tensor &t) const;
    Tensor *output_weight() const;
    size_t device_weight_bytes() const;
    size_t allocated_device_bytes() const;
#ifdef __APPLE__
    void prefetch_rows(const Tensor &, std::vector<int> rows) const;
    void advise_ple_uncached(const Tensor &, std::span<const int> rows) const;
    bool gather_ple_rows(const Tensor &, std::span<const int> rows, void *dst) const;
#endif
    int number(const std::string &key, int fallback = -1) const;
    float real(const std::string &key, float fallback) const;
    std::string text(const std::string &key) const;
    std::vector<int> integers(const std::string &key) const;
    std::vector<uint64_t> longs(const std::string &key) const;
};
class Vocab {
    std::vector<std::string> words;
    std::unordered_map<std::string, int> ids;
    std::unordered_map<uint64_t, int> ranks;
    const std::vector<std::string> &expression;
    const ChatFormat *chat_format;
    bool ignore_merges;
    int eos, eot, eom, endtext, start, end, think_start, think_end;
    int tool_call_start = -1, tool_call_end = -1, tool_response_start = -1, tool_response_end = -1;
    void append(const std::string &text, std::vector<int> &out) const;

  public:
    explicit Vocab(const Weights &m);
    std::vector<int> tokenize(const std::string &text, bool chat, bool following = false, bool thinking = false) const;
    std::vector<int> tokenize(const std::string &text, bool chat, bool following, bool thinking,
                              ReasoningEffort effort, const ToolRegistry *tools,
                              std::string_view role = "user") const;
    std::string piece(int id) const;
    bool stop(int id) const { return id == eos || id == eot || id == eom || id == endtext || id == end; }
    int size() const { return int(words.size()); }
    int think_start_id() const { return think_start; }
    int think_end_id() const { return think_end; }
    int tool_call_start_id() const { return tool_call_start; }
    int tool_call_end_id() const { return tool_call_end; }
};
} // namespace qwenedge::native
