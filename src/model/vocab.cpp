#include "model.hpp"
#include "unicode.h"
#include <queue>
#include <tuple>
#include <functional>

namespace qwenedge::native {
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
    tool_call_start = special(chat_format ? chat_format->tool_call_start : nullptr);
    tool_call_end = special(chat_format ? chat_format->tool_call_end : nullptr);
    tool_response_start = special(chat_format ? chat_format->tool_response_start : nullptr);
    tool_response_end = special(chat_format ? chat_format->tool_response_end : nullptr);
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
    return tokenize(s, chat, following, thinking, ReasoningEffort::Auto, nullptr, "user");
}
std::vector<int> Vocab::tokenize(const std::string &s, bool chat, bool following, bool thinking,
                                 ReasoningEffort effort, const ToolRegistry *tools,
                                 std::string_view role) const {
    std::vector<int> out;
    if (chat && (!chat_format || start < 0 || end < 0 ||
                 (chat_format->think_start && (think_start < 0 || think_end < 0))))
        throw std::runtime_error("Chat format or required chat markers unavailable for this vocabulary");
    const bool think_on = chat ? resolve_thinking_enabled(effort, thinking) : thinking;
    auto push_or_append = [&](int special_id, const char *literal) {
        if (special_id >= 0)
            out.push_back(special_id);
        else if (literal)
            append(literal, out);
    };
    if (chat && following) {
        out.push_back(end);
        append("\n", out);
    }
    if (chat && !following) {
        const bool has_tools = tools && !tools->empty();
        if (chat_format->reasoning_effort) {
            const char *eff_word = resolve_qwen4_effort_word(effort, thinking);
            out.push_back(start);
            std::string sys_head = std::string("system\nReasoning effort is set to ") + eff_word + ".";
            if (has_tools) {
                sys_head += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
                for (const auto &t : tools->tools) {
                    sys_head += t.rendered_json;
                    sys_head.push_back('\n');
                }
                sys_head += "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
                append(sys_head, out);
                push_or_append(tool_call_start, chat_format->tool_call_start);
                append("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
                       out);
                push_or_append(tool_call_end, chat_format->tool_call_end);
            } else {
                append(sys_head, out);
            }
            out.push_back(end);
            append("\n", out);
        } else if (has_tools) {
            out.push_back(start);
            std::string sys_head = "system\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
            for (const auto &t : tools->tools) {
                sys_head.push_back('\n');
                sys_head += t.rendered_json;
            }
            sys_head += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n";
            append(sys_head, out);
            push_or_append(tool_call_start, chat_format->tool_call_start);
            append("\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                   "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\n"
                   "multiple lines\n</parameter>\n</function>\n",
                   out);
            push_or_append(tool_call_end, chat_format->tool_call_end);
            append("\n\n<IMPORTANT>\nReminder:\n"
                   "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
                   "- Required parameters MUST be specified\n"
                   "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                   "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                   "</IMPORTANT>",
                   out);
            out.push_back(end);
            append("\n", out);
        }
    }
    if (!chat) {
        append(s, out);
        return out;
    }
    if (role == "tool") {
        out.push_back(start);
        if (chat_format->reasoning_effort) {
            append("tool\n" + s + "\n", out);
        } else {
            append("user\n", out);
            push_or_append(tool_response_start, chat_format->tool_response_start);
            append("\n" + s + "\n", out);
            push_or_append(tool_response_end, chat_format->tool_response_end);
        }
    } else {
        out.push_back(start);
        std::string body;
        if (!chat_format->reasoning_effort) {
            size_t first = s.size(), last = 0;
            for (size_t i = 0; i < s.size();) {
                const size_t start_byte = i;
                if (!unicode_cpt_flags_from_cpt(unicode_cpt_from_utf8(s, i)).is_whitespace) {
                    first = std::min(first, start_byte);
                    last = i;
                }
            }
            if (last)
                body = s.substr(first, last - first);
        } else {
            body = s;
        }
        append(std::string(chat_format->user_prefix) + body, out);
    }
    out.push_back(end);
    append("\n", out);
    out.push_back(start);
    append(chat_format->assistant_prefix, out);
    if (chat_format->think_start) {
        out.push_back(think_start);
        if (chat_format->reasoning_effort) {
            if (!think_on)
                out.push_back(think_end);
        } else if (think_on) {
            append("\n", out);
        } else {
            append("\n\n", out);
            out.push_back(think_end);
            append("\n\n", out);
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
} // namespace qwenedge::native
