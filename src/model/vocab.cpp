#include "model.hpp"
#include "unicode.h"
#include <queue>
#include <tuple>
#include <functional>

namespace slave::native {
namespace {
uint64_t pair_key(int left, int right) { return (uint64_t(uint32_t(left)) << 32) | uint32_t(right); }
const std::vector<std::string> &bpe_expression(const Weights &m) {
    const auto model = m.text("tokenizer.ggml.model");
    const auto pre = m.text("tokenizer.ggml.pre");
    if (!model.empty() && model != "gpt2")
        throw std::runtime_error("Unsupported GGUF tokenizer model: " + model);
    static const std::vector<std::string> qwen35 = {
        R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"};
    static const std::vector<std::string> qwen2 = {
        R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"};
    if (pre == "qwen35" || pre == "qwen4") return qwen35;
    if (pre == "qwen2") return qwen2;
    throw std::runtime_error("Unsupported GGUF BPE pre-tokenizer: " + pre);
}
} // namespace
Vocab::Vocab(const Weights &m) : expression(bpe_expression(m)), chat_format(m.architecture.chat),
                                ignore_merges(m.text("tokenizer.ggml.pre") == "qwen4") {
    auto *h = m.header.get();
    auto strings = [&](const char *key) {
        auto i = gguf_find_key(h, key);
        if (i < 0 || gguf_get_kv_type(h, i) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(h, i) != GGUF_TYPE_STRING)
            throw std::runtime_error(std::string("Missing vocabulary array ") + key);
        return i;
    };
    auto t = strings("tokenizer.ggml.tokens"), merges = strings("tokenizer.ggml.merges");
    words.reserve(gguf_get_arr_n(h, t));
    ids.reserve(gguf_get_arr_n(h, t));
    ranks.reserve(gguf_get_arr_n(h, merges));
    for (size_t i = 0; i < gguf_get_arr_n(h, t); ++i) {
        words.emplace_back(gguf_get_arr_str(h, t, i));
        ids.emplace(words.back(), int(i));
    }
    for (size_t i = 0; i < gguf_get_arr_n(h, merges); ++i) {
        std::string s = gguf_get_arr_str(h, merges, i);
        auto p = s.find(' ');
        if (p == s.npos)
            throw std::runtime_error("Malformed BPE merge");
        int a = ids.at(s.substr(0, p)), b = ids.at(s.substr(p + 1));
        ranks.emplace(pair_key(a, b), int(i));
    }
    eos = m.number("tokenizer.ggml.eos_token_id");
    eot = m.number("tokenizer.ggml.eot_token_id");
    eom = m.number("tokenizer.ggml.eom_token_id");
    auto special = [&](const char *name) {
        if (name)
            if (auto it = ids.find(name); it != ids.end()) return it->second;
        return -1;
    };
    start = special(chat_format ? chat_format->start : nullptr);
    end = special(chat_format ? chat_format->end : nullptr);
    endtext = special(chat_format ? chat_format->end_text : nullptr);
    think_start = special(chat_format ? chat_format->think_start : nullptr);
    think_end = special(chat_format ? chat_format->think_end : nullptr);
}
void Vocab::append(const std::string &text, std::vector<int> &out) const {
    struct Symbol {
        int id, prev, next;
    };
    using Edge = std::tuple<int, int, int, int>; // rank, left position, original left/right IDs
    for (const auto &word : unicode_regex_split(text, expression)) {
        if (ignore_merges) {
            const auto whole = ids.find(word);
            if (whole != ids.end()) {
                out.push_back(whole->second);
                continue;
            }
        }
        std::vector<Symbol> s;
        for (size_t j = 0; j < word.size();) {
            auto n = unicode_len_utf8(word[j]);
            int i = int(s.size());
            s.push_back({ids.at(word.substr(j, n)), i - 1, i + 1});
            j += n;
        }
        if (s.empty())
            continue;
        s.back().next = -1;
        std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>> edges;
        auto offer = [&](int i) {
            if (i < 0 || s[i].next < 0)
                return;
            int a = s[i].id, b = s[s[i].next].id;
            if (auto it = ranks.find(pair_key(a, b)); it != ranks.end())
                edges.emplace(it->second, i, a, b);
        };
        for (int i = 0; i < int(s.size()); ++i)
            offer(i);
        while (!edges.empty()) {
            auto [rank, i, a, b] = edges.top();
            edges.pop();
            (void)rank;
            int j = s[i].next;
            if (j < 0 || s[i].id != a || s[j].id != b)
                continue;
            s[i].id = ids.at(words[a] + words[b]);
            s[i].next = s[j].next;
            s[j].id = -1;
            if (s[i].next >= 0)
                s[s[i].next].prev = i;
            offer(s[i].prev);
            offer(i);
        }
        for (int i = 0; i >= 0; i = s[i].next)
            out.push_back(s[i].id);
    }
}
std::vector<int> Vocab::tokenize(const std::string &s, bool chat, bool following, bool thinking) const {
    std::vector<int> out;
    if (chat && (!chat_format || start < 0 || end < 0 ||
                 (chat_format->think_start && (think_start < 0 || think_end < 0))))
        throw std::runtime_error("Chat format or required chat markers unavailable for this vocabulary");
    if (chat && following) {
        out.push_back(end);
        append("\n", out);
    }
    if (chat) {
        if (chat_format->reasoning_effort && !following) {
            out.push_back(start);
            append(thinking ? "system\nReasoning effort is set to high." : "system\nReasoning effort is set to off.", out);
            out.push_back(end);
            append("\n", out);
        }
        out.push_back(start);
        append(chat_format->user_prefix, out);
    }
    if (chat && !chat_format->reasoning_effort) {
        size_t first = s.size(), last = 0;
        for (size_t i = 0; i < s.size();) {
            const size_t start_byte = i;
            if (!unicode_cpt_flags_from_cpt(unicode_cpt_from_utf8(s, i)).is_whitespace) {
                first = std::min(first, start_byte);
                last = i;
            }
        }
        if (last) append(s.substr(first, last - first), out);
    } else {
        append(s, out);
    }
    if (chat) {
        out.push_back(end);
        append("\n", out);
        out.push_back(start);
        append(chat_format->assistant_prefix, out);
        if (chat_format->think_start) {
            out.push_back(think_start);
            if (chat_format->reasoning_effort) {
                if (!thinking) out.push_back(think_end);
            } else if (thinking) {
                append("\n", out);
            } else {
                append("\n\n", out);
                out.push_back(think_end);
                append("\n\n", out);
            }
        }
    }
    return out;
}
std::string Vocab::piece(int id) const {
    const auto &s = words.at(id);
    std::string bytes;
    for (size_t p = 0; p < s.size();) {
        auto n = unicode_len_utf8(s[p]);
        bytes.push_back(char(unicode_utf8_to_byte(s.substr(p, n))));
        p += n;
    }
    return bytes;
}
} // namespace slave::native
