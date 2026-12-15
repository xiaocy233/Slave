#include "expert_planes.hpp"
#include "gguf.h"
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <memory>
#include <sys/file.h>
#include <unistd.h>

namespace qwenedge::native::expert_planes {
namespace {
struct File {
    int fd;
    explicit File(int value) : fd(value) {
        if (fd < 0) throw std::runtime_error("Expert plane cache open: " + std::string(std::strerror(errno)));
    }
    ~File() { close(fd); }
    File(const File &) = delete;
    File &operator=(const File &) = delete;
};
struct Temporary {
    std::filesystem::path path;
    ~Temporary() {
        if (!path.empty()) {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    }
};
bool valid_cache(const std::filesystem::path &path, const CacheHeader &expected) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    File file(fd);
    struct stat st{};
    CacheHeader got{};
    return fstat(fd, &st) == 0 && uint64_t(st.st_size) == expected.source_bytes &&
           pread(fd, &got, sizeof(got), 0) == sizeof(got) &&
           std::memcmp(&got, &expected, sizeof(got)) == 0;
}
void read_all(int fd, void *data, size_t bytes, size_t offset) {
    for (size_t done = 0; done < bytes;) {
        const auto n = pread(fd, static_cast<char *>(data) + done, bytes - done, off_t(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("Cannot read expert plane source");
        done += size_t(n);
    }
}
void write_all(int fd, const void *data, size_t bytes, size_t offset) {
    for (size_t done = 0; done < bytes;) {
        const auto n = pwrite(fd, static_cast<const char *>(data) + done, bytes - done, off_t(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("Cannot write expert plane cache: " + std::string(std::strerror(errno)));
        done += size_t(n);
    }
}
} // namespace

void prepare_cache(const std::string &source) {
    File input(open(source.c_str(), O_RDONLY | O_CLOEXEC));
    struct stat before{};
    if (fstat(input.fd, &before) != 0) throw std::runtime_error("Cannot stat expert plane source");
    const auto expected = header(before);
    const auto destination = cache_path(source);
    if (valid_cache(destination, expected)) return;

    std::filesystem::create_directories(destination.parent_path());
    File lock(open((destination.string() + ".lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600));
    while (flock(lock.fd, LOCK_EX) != 0) {
        if (errno != EINTR) throw std::runtime_error("Cannot lock expert plane cache");
    }
    if (valid_cache(destination, expected)) return;

    ggml_context *raw_context = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(
        gguf_init_from_file(source.c_str(), {true, &raw_context}), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(raw_context, ggml_free);
    if (!metadata || !tensors) throw std::runtime_error("Cannot read expert plane GGUF directory");

    std::string temporary = destination.string() + ".tmp-XXXXXX";
    File output(mkstemp(temporary.data()));
    Temporary cleanup{temporary};
    fcntl(output.fd, F_SETFD, FD_CLOEXEC);
    fcntl(input.fd, F_NOCACHE, 1);
    fcntl(output.fd, F_NOCACHE, 1);
    // Preserve original tensor offsets in a sparse file. Nonexpert regions
    // are never read from this cache; CPU expert work uses the original GGUF.
    if (ftruncate(output.fd, before.st_size) != 0)
        throw std::runtime_error("Cannot size expert plane cache");
    std::fprintf(stderr, "Preparing expert planes: %s\n", destination.c_str());
    const size_t data_offset = gguf_get_data_offset(metadata.get());
    for (int64_t i = 0; i < gguf_get_n_tensors(metadata.get()); ++i) {
        const std::string_view name = gguf_get_tensor_name(metadata.get(), i);
        if (!name.ends_with("_exps.weight")) continue;
        const auto *tensor = ggml_get_tensor(tensors.get(), name.data());
        if (!supported(tensor)) continue;
        const size_t relative = gguf_get_tensor_offset(metadata.get(), i);
        if (data_offset > expected.source_bytes || relative > expected.source_bytes - data_offset)
            throw std::runtime_error("Invalid expert plane source offset");
        const size_t offset = data_offset + relative;
        if (offset < sizeof(CacheHeader) || ggml_nbytes(tensor) > expected.source_bytes - offset)
            throw std::runtime_error("Truncated expert plane source");
        const size_t stride = tensor->nb[2];
        std::vector<uint8_t> raw(stride);
        for (int64_t expert = 0; expert < tensor->ne[2]; ++expert) {
            const size_t at = offset + size_t(expert) * stride;
            read_all(input.fd, raw.data(), stride, at);
            const auto packed = pack(raw.data(), tensor->type, tensor->ne[0], tensor->ne[1]);
            if (packed.size() != stride) throw std::runtime_error("Expert plane byte count changed");
            write_all(output.fd, packed.data(), packed.size(), at);
        }
    }
    struct stat after{}, current{};
    if (fstat(input.fd, &after) != 0 || stat(source.c_str(), &current) != 0)
        throw std::runtime_error("Cannot recheck expert plane source");
    const auto final_header = header(after), current_header = header(current);
    if (after.st_ino != current.st_ino || after.st_dev != current.st_dev ||
        std::memcmp(&expected, &final_header, sizeof(expected)) ||
        std::memcmp(&expected, &current_header, sizeof(expected)))
        throw std::runtime_error("Expert plane source changed during preparation");
    write_all(output.fd, &expected, sizeof(expected), 0);
    if (fsync(output.fd) != 0) throw std::runtime_error("Cannot flush expert plane cache");
    std::filesystem::rename(cleanup.path, destination);
    cleanup.path.clear();
    std::fprintf(stderr, "Expert planes ready: %s\n", destination.c_str());
}
} // namespace qwenedge::native::expert_planes
