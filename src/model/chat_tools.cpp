#include "chat_tools.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace qwenedge {
namespace {

using ordered_json = nlohmann::ordered_json;

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char &ch : out) {
        if (ch >= 'A' && ch <= 'Z')
            ch = char(ch - 'A' + 'a');
    }
    return out;
}

std::string_view trim_ascii(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
        s.remove_suffix(1);
    return s;
}

// Formats ordered_json identically to Python's json.dumps(x, ensure_ascii=False)
// used by Jinja's `tojson` filter in Qwen3.5 / Qwen4 chat templates:
// insertion key order preserved, `": "` after keys, `", "` between items, raw UTF-8.
void dump_python_json_impl(const ordered_json &v, std::string &out) {
    if (v.is_object()) {
        out.push_back('{');
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first)
                out.append(", ");
            first = false;
            out.append(ordered_json(it.key()).dump(-1, ' ', false));
            out.append(": ");
            dump_python_json_impl(it.value(), out);
        }
        out.push_back('}');
    } else if (v.is_array()) {
        out.push_back('[');
        bool first = true;
        for (const auto &elem : v) {
            if (!first)
                out.append(", ");
            first = false;
            dump_python_json_impl(elem, out);
        }
        out.push_back(']');
    } else {
        out.append(v.dump(-1, ' ', false));
    }
}

std::string dump_python_json(const ordered_json &v) {
    std::string out;
    dump_python_json_impl(v, out);
    return out;
}

bool collect_declared_types(const ordered_json &prop, std::vector<std::string> &out, int depth = 0) {
    if (!prop.is_object() || depth > 8)
        return false;
    auto add_unique = [&](const std::string &t) {
        if (std::find(out.begin(), out.end(), t) == out.end())
            out.push_back(t);
    };
    if (prop.contains("type")) {
        const auto &t = prop["type"];
        if (t.is_string()) {
            add_unique(t.get<std::string>());
            return true;
        }
        if (t.is_array()) {
            for (const auto &item : t) {
                if (!item.is_string())
                    return false;
                add_unique(item.get<std::string>());
            }
            return !out.empty();
        }
    }
    for (const char *union_key : {"anyOf", "oneOf"}) {
        if (prop.contains(union_key) && prop[union_key].is_array() && !prop[union_key].empty()) {
            std::vector<std::string> branch_types;
            bool ok = true;
            for (const auto &branch : prop[union_key]) {
                if (!collect_declared_types(branch, branch_types, depth + 1)) {
                    ok = false;
                    break;
                }
            }
            if (ok && !branch_types.empty()) {
                for (const auto &bt : branch_types)
                    add_unique(bt);
                return true;
            }
        }
    }
    return false;
}

bool parse_strict_int64(std::string_view s, int64_t &val) {
    if (s.empty())
        return false;
    if (s.front() == '+')
        s.remove_prefix(1);
    if (s.empty())
        return false;
    auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
    return ec == std::errc{} && ptr == s.data() + s.size();
}

bool parse_strict_double(std::string_view s, double &val) {
    if (s.empty())
        return false;
    std::string copy(s);
    char *end = nullptr;
    val = std::strtod(copy.c_str(), &end);
    return end == copy.c_str() + copy.size() && std::isfinite(val);
}

enum class CoerceStatus { Ok, Skip };

CoerceStatus coerce_param_value(std::string_view raw_value, const native::ToolParamSchema *schema,
                                ordered_json &out) {
    const bool has_schema = schema && !schema->types.empty();
    if (has_schema && schema->only_string()) {
        out = std::string(raw_value);
        return CoerceStatus::Ok;
    }

    const std::string_view trimmed = trim_ascii(raw_value);
    const std::string lower = to_lower_ascii(trimmed);

    if (has_schema && schema->declares("boolean") && !schema->declares("string")) {
        if (lower == "true" || lower == "false") {
            out = (lower == "true");
            return CoerceStatus::Ok;
        }
    }

    if (has_schema && !schema->declares("string") &&
        (trimmed.empty() || lower == "null" || lower == "none")) {
        if (schema->declares("null")) {
            out = nullptr;
            return CoerceStatus::Ok;
        }
        return CoerceStatus::Skip;
    }

    try {
        ordered_json parsed = ordered_json::parse(raw_value.begin(), raw_value.end());
        if (parsed.is_string() && has_schema &&
            (schema->declares("array") || schema->declares("object"))) {
            const auto inner = parsed.get<std::string>();
            const auto inner_trim = trim_ascii(inner);
            if (!inner_trim.empty() && (inner_trim.front() == '[' || inner_trim.front() == '{')) {
                try {
                    out = ordered_json::parse(inner.begin(), inner.end());
                    return CoerceStatus::Ok;
                } catch (...) {
                }
            }
        }
        out = std::move(parsed);
        return CoerceStatus::Ok;
    } catch (...) {
    }

    if (!has_schema || !schema->declares("string")) {
        int64_t iv = 0;
        if ((!has_schema || schema->declares("integer") || schema->declares("number")) &&
            parse_strict_int64(trimmed, iv)) {
            out = iv;
            return CoerceStatus::Ok;
        }
        double dv = 0.0;
        if (has_schema && schema->declares("number") && parse_strict_double(trimmed, dv)) {
            out = dv;
            return CoerceStatus::Ok;
        }
    }

    out = std::string(raw_value);
    return CoerceStatus::Ok;
}

bool parse_single_xml_tool_call(std::string_view body, const native::ToolRegistry *tools,
                                size_t call_index, ParsedToolCall &out_call) {
    std::string_view s = trim_ascii(body);
    constexpr std::string_view kFuncOpen = "<function=";
    constexpr std::string_view kFuncClose = "</function>";
    constexpr std::string_view kParamOpen = "<parameter=";
    constexpr std::string_view kParamClose = "</parameter>";

    if (!s.starts_with(kFuncOpen))
        return false;
    const size_t func_gt = s.find('>');
    if (func_gt == std::string_view::npos)
        return false;

    std::string raw_name(trim_ascii(s.substr(kFuncOpen.size(), func_gt - kFuncOpen.size())));
    if (raw_name.empty())
        return false;

    const native::ToolDefinition *tool_def = nullptr;
    std::string canonical_name = raw_name;
    if (tools && !tools->empty()) {
        tool_def = tools->find(raw_name, &canonical_name);
        if (!tool_def)
            return false; // Undeclared tool name when tools were explicitly provided stays plain text.
    }

    std::string_view rest = s.substr(func_gt + 1);
    if (const size_t fc = rest.rfind(kFuncClose); fc != std::string_view::npos) {
        const std::string_view after_fc = trim_ascii(rest.substr(fc + kFuncClose.size()));
        if (after_fc.empty())
            rest = rest.substr(0, fc);
    }

    ordered_json args = ordered_json::object();
    while (true) {
        const size_t p_open = rest.find(kParamOpen);
        if (p_open == std::string_view::npos)
            break;
        rest.remove_prefix(p_open);
        const size_t p_gt = rest.find('>');
        if (p_gt == std::string_view::npos)
            return false;

        const std::string pname(trim_ascii(rest.substr(kParamOpen.size(), p_gt - kParamOpen.size())));
        rest.remove_prefix(p_gt + 1);

        const native::ToolParamSchema *param_schema = nullptr;
        if (tool_def) {
            if (auto it = tool_def->properties.find(pname); it != tool_def->properties.end())
                param_schema = &it->second;
        }
        const bool allow_reopen = !param_schema || param_schema->types.empty() || param_schema->declares("string");

        // Find matching </parameter>. For string parameters, a literal </parameter> inside the string
        // not followed by whitespace + (<parameter= | </function> | end) is skipped.
        size_t search_from = 0;
        size_t p_close = std::string_view::npos;
        while (true) {
            const size_t cand = rest.find(kParamClose, search_from);
            if (cand == std::string_view::npos)
                break;
            const std::string_view after = trim_ascii(rest.substr(cand + kParamClose.size()));
            if (after.empty() || after.starts_with(kParamOpen) || after.starts_with(kFuncClose)) {
                if (allow_reopen && after.starts_with(kParamOpen)) {
                    // Check if the reopened tag has the exact same parameter name: for non-strings later write wins,
                    // while valid subsequent parameters normally have a different name.
                    p_close = cand;
                    break;
                }
                p_close = cand;
                break;
            }
            search_from = cand + kParamClose.size();
        }

        std::string_view val_view;
        if (p_close != std::string_view::npos) {
            val_view = rest.substr(0, p_close);
            rest.remove_prefix(p_close + kParamClose.size());
        } else {
            val_view = rest;
            rest = {};
        }

        if (!val_view.empty() && val_view.front() == '\r')
            val_view.remove_prefix(1);
        if (!val_view.empty() && val_view.front() == '\n')
            val_view.remove_prefix(1);
        if (!val_view.empty() && val_view.back() == '\n')
            val_view.remove_suffix(1);
        if (!val_view.empty() && val_view.back() == '\r')
            val_view.remove_suffix(1);

        if (!pname.empty()) {
            ordered_json coerced;
            if (coerce_param_value(val_view, param_schema, coerced) == CoerceStatus::Ok)
                args[pname] = std::move(coerced);
        }
    }

    out_call.id = "call_" + std::to_string(call_index);
    out_call.name = std::move(canonical_name);
    out_call.arguments_json = args.dump(-1, ' ', false);
    return true;
}

} // namespace

ReasoningEffort parse_reasoning_effort(std::string_view value) {
    const std::string lower = to_lower_ascii(trim_ascii(value));
    if (lower.empty() || lower == "auto")
        return ReasoningEffort::Auto;
    if (lower == "off" || lower == "none" || lower == "false" || lower == "disabled" || lower == "minimal")
        return ReasoningEffort::Off;
    if (lower == "low")
        return ReasoningEffort::Low;
    if (lower == "medium")
        return ReasoningEffort::Medium;
    if (lower == "high")
        return ReasoningEffort::High;
    if (lower == "xhigh" || lower == "max" || lower == "maximum")
        return ReasoningEffort::XHigh;
    throw std::invalid_argument("Unsupported --reasoning-effort '" + std::string(value) +
                                "' (expected off, low, medium, high, or xhigh)");
}

bool resolve_thinking_enabled(ReasoningEffort effort, bool thinking_flag) {
    if (effort == ReasoningEffort::Off) {
        if (thinking_flag)
            throw std::invalid_argument("Conflicting options: --thinking cannot be combined with --reasoning-effort off");
        return false;
    }
    if (effort != ReasoningEffort::Auto)
        return true;
    return thinking_flag;
}

const char *resolve_qwen4_effort_word(ReasoningEffort effort, bool thinking_flag) {
    const bool enabled = resolve_thinking_enabled(effort, thinking_flag);
    if (!enabled)
        return "off";
    switch (effort) {
    case ReasoningEffort::Low:
        return "low";
    case ReasoningEffort::Medium:
    case ReasoningEffort::High:
    case ReasoningEffort::Auto:
        return "high";
    case ReasoningEffort::XHigh:
        return "xhigh";
    case ReasoningEffort::Off:
        return "off";
    }
    return "high";
}

namespace native {

bool ToolParamSchema::declares(std::string_view kind) const {
    return std::find(types.begin(), types.end(), kind) != types.end();
}

bool ToolParamSchema::only_string() const {
    return types.size() == 1 && types[0] == "string";
}

const ToolDefinition *ToolRegistry::find(std::string_view raw_name, std::string *canonical_name) const {
    const std::string key(raw_name);
    if (auto it = by_name.find(key); it != by_name.end()) {
        if (canonical_name)
            *canonical_name = tools[it->second].name;
        return &tools[it->second];
    }
    if (auto it = aliases.find(key); it != aliases.end()) {
        if (canonical_name)
            *canonical_name = tools[it->second].name;
        return &tools[it->second];
    }
    return nullptr;
}

ToolRegistry parse_tools_json(std::string_view json_text) {
    ToolRegistry reg;
    const std::string_view trimmed = trim_ascii(json_text);
    if (trimmed.empty())
        return reg;

    ordered_json root;
    try {
        root = ordered_json::parse(trimmed.begin(), trimmed.end());
    } catch (const std::exception &e) {
        throw std::invalid_argument(std::string("Invalid tools JSON: ") + e.what());
    }

    ordered_json list = ordered_json::array();
    if (root.is_array()) {
        list = std::move(root);
    } else if (root.is_object()) {
        if (root.contains("tools") && root["tools"].is_array())
            list = root["tools"];
        else
            list.push_back(std::move(root));
    } else {
        throw std::invalid_argument("Tools JSON must be an array of tool definitions or a tool object");
    }

    std::unordered_map<std::string, int> alias_counts;
    std::vector<std::pair<std::string, size_t>> candidate_aliases;

    for (size_t idx = 0; idx < list.size(); ++idx) {
        const auto &item = list[idx];
        if (!item.is_object())
            throw std::invalid_argument("Each tool definition must be a JSON object");

        ordered_json normalized;
        ordered_json fn_obj;
        if (item.contains("type") && item["type"].is_string() && item["type"].get<std::string>() == "function" &&
            item.contains("function") && item["function"].is_object()) {
            normalized = item;
            fn_obj = item["function"];
        } else if (item.contains("function") && item["function"].is_object()) {
            fn_obj = item["function"];
            normalized = ordered_json::object();
            normalized["type"] = "function";
            normalized["function"] = fn_obj;
        } else {
            fn_obj = item;
            normalized = ordered_json::object();
            normalized["type"] = "function";
            normalized["function"] = fn_obj;
        }

        if (!fn_obj.contains("name") || !fn_obj["name"].is_string() || fn_obj["name"].get<std::string>().empty())
            throw std::invalid_argument("Tool definition at index " + std::to_string(idx) +
                                        " is missing a non-empty string 'name'");

        ToolDefinition def;
        def.name = fn_obj["name"].get<std::string>();
        def.rendered_json = dump_python_json(normalized);

        if (fn_obj.contains("parameters") && fn_obj["parameters"].is_object()) {
            const auto &params = fn_obj["parameters"];
            if (params.contains("properties") && params["properties"].is_object()) {
                for (auto pit = params["properties"].begin(); pit != params["properties"].end(); ++pit) {
                    ToolParamSchema schema;
                    if (collect_declared_types(pit.value(), schema.types))
                        def.properties.emplace(pit.key(), std::move(schema));
                }
            }
        }

        const size_t pos = reg.tools.size();
        reg.by_name[def.name] = pos;
        if (const size_t dot = def.name.find('.'); dot != std::string::npos) {
            std::string ns = def.name.substr(0, dot);
            std::string member = def.name.substr(dot + 1);
            for (const std::string &al : {ns + "__" + member, ns + "_" + member, ns + "=" + member, member}) {
                ++alias_counts[al];
                candidate_aliases.emplace_back(al, pos);
            }
        }
        reg.tools.push_back(std::move(def));
    }

    for (const auto &[al, pos] : candidate_aliases) {
        if (alias_counts[al] == 1 && reg.by_name.find(al) == reg.by_name.end())
            reg.aliases.emplace(al, pos);
    }

    return reg;
}

AssistantDeltaTracker::AssistantDeltaTracker(bool start_in_thinking, int think_start_id, int think_end_id,
                                             int tool_start_id, int tool_end_id)
    : in_reasoning_(start_in_thinking),
      think_start_id_(think_start_id),
      think_end_id_(think_end_id),
      tool_start_id_(tool_start_id),
      tool_end_id_(tool_end_id) {}

void AssistantDeltaTracker::observe(int token_id, std::string_view piece, double elapsed_ms) {
    if (think_start_id_ >= 0 && token_id == think_start_id_) {
        in_reasoning_ = true;
        return;
    }
    if (think_end_id_ >= 0 && token_id == think_end_id_) {
        in_reasoning_ = false;
        pending_text_.clear();
        return;
    }
    if (!in_reasoning_ && tool_start_id_ >= 0 && token_id == tool_start_id_) {
        in_tool_call_ = true;
        if (first_delta_kind_.empty()) {
            ttft_ms_ = elapsed_ms;
            first_delta_kind_ = "tool_call";
        }
        if (first_answer_ms_ <= 0.0)
            first_answer_ms_ = elapsed_ms;
        return;
    }
    if (!in_reasoning_ && tool_end_id_ >= 0 && token_id == tool_end_id_) {
        in_tool_call_ = false;
        return;
    }

    if (piece.empty())
        return;

    if (first_delta_kind_.empty()) {
        ttft_ms_ = elapsed_ms;
        first_delta_kind_ = in_reasoning_ ? "reasoning" : (in_tool_call_ ? "tool_call" : "answer");
    }

    pending_text_.append(piece);
    if (in_reasoning_) {
        if (const size_t end_pos = pending_text_.find("</think>"); end_pos != std::string::npos) {
            in_reasoning_ = false;
            std::string_view rem = std::string_view(pending_text_).substr(end_pos + 8);
            if (!trim_ascii(rem).empty() && first_answer_ms_ <= 0.0)
                first_answer_ms_ = elapsed_ms;
            pending_text_.clear();
        }
        return;
    }

    if (first_answer_ms_ <= 0.0) {
        if (in_tool_call_ || !trim_ascii(piece).empty())
            first_answer_ms_ = elapsed_ms;
    }
}

ParsedOutput parse_assistant_output(std::string_view raw_text, bool started_in_thinking,
                                    const ToolRegistry *tools, bool hit_length_cap) {
    ParsedOutput out;
    out.raw_text.assign(raw_text);

    std::string_view rest = raw_text;
    constexpr std::string_view kThinkOpen = "<think>";
    constexpr std::string_view kThinkClose = "</think>";
    constexpr std::string_view kToolOpen = "<tool_call>";
    constexpr std::string_view kToolClose = "</tool_call>";

    if (started_in_thinking) {
        if (const size_t close_pos = rest.find(kThinkClose); close_pos != std::string_view::npos) {
            out.reasoning_content.assign(rest.substr(0, close_pos));
            rest.remove_prefix(close_pos + kThinkClose.size());
        } else {
            out.reasoning_content.assign(rest);
            rest = {};
        }
    } else if (trim_ascii(rest).starts_with(kThinkOpen)) {
        const size_t open_pos = rest.find(kThinkOpen);
        rest.remove_prefix(open_pos + kThinkOpen.size());
        if (const size_t close_pos = rest.find(kThinkClose); close_pos != std::string_view::npos) {
            out.reasoning_content.assign(rest.substr(0, close_pos));
            rest.remove_prefix(close_pos + kThinkClose.size());
        } else {
            out.reasoning_content.assign(rest);
            rest = {};
        }
    }

    // Strip leading newlines between </think> and final answer / tool calls.
    while (!rest.empty() && (rest.front() == '\r' || rest.front() == '\n'))
        rest.remove_prefix(1);

    std::string content_acc;
    while (!rest.empty()) {
        const size_t open_pos = rest.find(kToolOpen);
        if (open_pos == std::string_view::npos) {
            content_acc.append(rest);
            break;
        }
        content_acc.append(rest.substr(0, open_pos));
        const std::string_view after_open = rest.substr(open_pos + kToolOpen.size());
        const size_t close_pos = after_open.find(kToolClose);
        if (close_pos == std::string_view::npos) {
            // Unclosed <tool_call> (e.g., truncated at max_tokens): keep in content rather than emitting partial call.
            content_acc.append(rest.substr(open_pos));
            break;
        }
        const std::string_view call_body = after_open.substr(0, close_pos);
        ParsedToolCall call;
        if (parse_single_xml_tool_call(call_body, tools, out.tool_calls.size(), call)) {
            out.tool_calls.push_back(std::move(call));
        } else {
            content_acc.append(rest.substr(open_pos, kToolOpen.size() + close_pos + kToolClose.size()));
        }
        rest = after_open.substr(close_pos + kToolClose.size());
    }

    if (!out.tool_calls.empty() && trim_ascii(content_acc).empty())
        out.content.clear();
    else
        out.content = std::move(content_acc);

    if (hit_length_cap)
        out.finish_reason = "length";
    else if (!out.tool_calls.empty())
        out.finish_reason = "tool_calls";
    else
        out.finish_reason = "stop";

    return out;
}

std::string format_parsed_output_json(const ParsedOutput &parsed, int32_t prompt_tokens,
                                      int32_t generated_tokens, double prefill_ms, double decode_ms) {
    ordered_json j = ordered_json::object();
    j["finish_reason"] = parsed.finish_reason;
    j["reasoning_content"] = parsed.reasoning_content;
    j["content"] = parsed.content;

    ordered_json calls = ordered_json::array();
    for (const auto &tc : parsed.tool_calls) {
        ordered_json c = ordered_json::object();
        c["id"] = tc.id;
        c["type"] = "function";
        ordered_json fn = ordered_json::object();
        fn["name"] = tc.name;
        fn["arguments"] = tc.arguments_json;
        c["function"] = std::move(fn);
        calls.push_back(std::move(c));
    }
    j["tool_calls"] = std::move(calls);

    ordered_json tok = ordered_json::object();
    tok["prompt_tokens"] = prompt_tokens;
    tok["completion_tokens"] = generated_tokens;
    tok["total_tokens"] = prompt_tokens + generated_tokens;
    j["usage"] = std::move(tok);

    ordered_json tim = ordered_json::object();
    tim["prefill_ms"] = prefill_ms;
    tim["decode_ms"] = decode_ms;
    tim["ttft_ms"] = parsed.ttft_ms;
    if (parsed.first_answer_ms > 0.0)
        tim["first_answer_ms"] = parsed.first_answer_ms;
    else
        tim["first_answer_ms"] = nullptr;
    tim["total_ms"] = parsed.total_ms;
    tim["first_delta_kind"] = parsed.first_delta_kind.empty() ? ordered_json(nullptr)
                                                              : ordered_json(parsed.first_delta_kind);
    const double prompt_s = prefill_ms / 1000.0;
    const double decode_s = decode_ms / 1000.0;
    tim["prompt_per_second"] = (prompt_tokens > 0 && prompt_s > 0.0) ? ordered_json(prompt_tokens / prompt_s)
                                                                     : ordered_json(nullptr);
    // In QwenEdge, token #1 is produced by prefill (at `first`), and the remaining (generated - 1) tokens are produced
    // during `decode_ms` (`end - first`). Also expose both exact decode_tokens (generated - 1) and total completion count.
    const int32_t decode_tokens = std::max<int32_t>(0, generated_tokens - 1);
    tim["decode_tokens"] = decode_tokens;
    tim["predicted_per_second"] = (decode_tokens > 0 && decode_s > 0.0) ? ordered_json(decode_tokens / decode_s)
                                                                        : ordered_json(nullptr);
    j["timings"] = std::move(tim);
    return j.dump(-1, ' ', false);
}

} // namespace native
} // namespace qwenedge
