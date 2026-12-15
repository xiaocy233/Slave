#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace qwenedge {

enum class ReasoningEffort {
    Auto,
    Off,
    Low,
    Medium,
    High,
    XHigh,
};

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // strict JSON object string
};

struct ParsedOutput {
    std::string raw_text;
    std::string reasoning_content;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
    std::string finish_reason = "stop"; // "stop", "tool_calls", or "length"
    std::string first_delta_kind;       // "reasoning", "answer", or "tool_call"
    double ttft_ms = 0.0;
    double first_answer_ms = 0.0;
    double total_ms = 0.0;
};

ReasoningEffort parse_reasoning_effort(std::string_view value);
bool resolve_thinking_enabled(ReasoningEffort effort, bool thinking_flag);
const char *resolve_qwen4_effort_word(ReasoningEffort effort, bool thinking_flag);

namespace native {

struct ToolParamSchema {
    std::vector<std::string> types; // e.g. {"string"}, {"integer"}, {"boolean", "null"}
    bool declares(std::string_view kind) const;
    bool only_string() const;
};

struct ToolDefinition {
    std::string name;
    std::string rendered_json; // normalized {"type": "function", "function": ...} in Jinja tojson format
    std::unordered_map<std::string, ToolParamSchema> properties;
};

struct ToolRegistry {
    std::vector<ToolDefinition> tools;
    std::unordered_map<std::string, size_t> by_name;
    std::unordered_map<std::string, size_t> aliases;

    bool empty() const { return tools.empty(); }
    const ToolDefinition *find(std::string_view raw_name, std::string *canonical_name = nullptr) const;
};

ToolRegistry parse_tools_json(std::string_view json_text);

class AssistantDeltaTracker {
    bool in_reasoning_ = false;
    bool in_tool_call_ = false;
    int think_start_id_ = -1;
    int think_end_id_ = -1;
    int tool_start_id_ = -1;
    int tool_end_id_ = -1;
    double ttft_ms_ = 0.0;
    double first_answer_ms_ = 0.0;
    std::string first_delta_kind_;
    std::string pending_text_;

  public:
    AssistantDeltaTracker(bool start_in_thinking, int think_start_id, int think_end_id,
                          int tool_start_id, int tool_end_id);
    void observe(int token_id, std::string_view piece, double elapsed_ms);
    double ttft_ms() const { return ttft_ms_; }
    double first_answer_ms() const { return first_answer_ms_; }
    const std::string &first_delta_kind() const { return first_delta_kind_; }
};

ParsedOutput parse_assistant_output(std::string_view raw_text, bool started_in_thinking,
                                    const ToolRegistry *tools, bool hit_length_cap);

std::string format_parsed_output_json(const ParsedOutput &parsed, int32_t prompt_tokens,
                                      int32_t generated_tokens, double prefill_ms, double decode_ms);

} // namespace native
} // namespace qwenedge
