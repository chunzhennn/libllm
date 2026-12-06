#pragma once

#include <llm/endpoint.hpp>
#include <llm/stream.hpp>
#include <llm/types.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace llm {
class client;
}
namespace llm::detail {
struct client_core;
}

namespace llm::proto::gemini {

struct text_part {
  std::string text;
  bool thought = false;
  std::string thought_signature;
};

struct inline_data_part {
  std::string mime_type;
  std::string data_base64;
  std::string thought_signature;
};

struct file_data_part {
  std::string mime_type;
  std::string file_uri;
  std::string thought_signature;
};

struct function_call_part {
  std::string id;
  std::string name;
  json args = json::object();
  std::string thought_signature;
};

struct function_response_part {
  std::string id;
  std::string name;
  json response = json::object();
  std::vector<inline_data_part> parts;
};

struct raw_part {
  json payload;
};

using part = std::variant<text_part, inline_data_part, file_data_part, function_call_part,
                          function_response_part, raw_part>;

struct content {
  std::string role;
  std::vector<part> parts;
};

struct function_declaration {
  std::string name;
  std::string description;
  json parameters_json_schema = json{{"type", "object"}, {"properties", json::object()}};
};

struct function_declarations_tool {
  std::vector<function_declaration> function_declarations;
};
struct google_search_tool {};
struct code_execution_tool {};
struct url_context_tool {};
struct raw_tool {
  json payload;
};

using tool_def = std::variant<function_declarations_tool, google_search_tool, code_execution_tool,
                              url_context_tool, raw_tool>;

struct tool_config {
  std::string mode = "AUTO";
  std::vector<std::string> allowed_function_names;
};

struct thinking_config {
  param<bool> include_thoughts;
  param<std::int32_t> thinking_budget;
  param<std::string> thinking_level;
};

struct generation_config {
  param<std::int32_t> max_output_tokens;
  param<std::int32_t> top_k;
  param<std::int32_t> candidate_count;
  param<std::int32_t> seed;
  param<double> temperature;
  param<double> top_p;
  param<double> presence_penalty;
  param<double> frequency_penalty;
  param<std::vector<std::string>> stop_sequences;
  param<std::string> response_mime_type;
  param<json> response_json_schema;
  param<std::vector<std::string>> response_modalities;
  thinking_config thinking;
};

struct request {
  param<std::string> model;
  param<content> system_instruction;
  std::vector<content> contents;
  param<std::vector<tool_def>> tools;
  param<tool_config> tool_cfg;
  generation_config generation;
  param<std::vector<gemini_safety_setting>> safety_settings;
  param<std::string> cached_content;
  param<json> extra_body;
  param<bool> capture_raw;
  std::vector<http_header> extra_headers;
  param<timeout_policy> timeout;
  param<retry_policy> retry;
  bool inherit_defaults = true;
};

struct candidate {
  std::int32_t index = 0;
  gemini::content content;
  stop_reason finish_reason = stop_reason::none;
  std::string native_finish_reason;
  std::optional<json> safety_ratings;
  std::optional<json> grounding_metadata;
  std::optional<json> citation_metadata;
};

struct prompt_feedback {
  std::string block_reason;
  std::optional<json> safety_ratings;
};

struct usage_metadata_info {
  std::int64_t prompt_token_count = 0;
  std::int64_t candidates_token_count = 0;
  std::int64_t total_token_count = 0;
  std::int64_t cached_content_token_count = 0;
  std::int64_t thoughts_token_count = 0;
};

struct response {
  std::string response_id;
  std::string model_version;
  std::vector<candidate> candidates;
  std::optional<gemini::prompt_feedback> prompt_feedback;
  usage_metadata_info usage_metadata;
  std::string request_id;
  std::optional<json> raw;
};

using gemini_stream = async_stream<response, response>;

class client_view {
 public:
  [[nodiscard]] task<result<response>> generate_content(request req) const;
  [[nodiscard]] task<result<gemini_stream>> stream_generate_content(request req) const;

  template <stream_handler<response> F>
  [[nodiscard]] task<result<response>> stream_generate_content(request req, F&& handler) const {
    auto stream_result = co_await stream_generate_content(std::move(req));
    if (!stream_result) {
      co_return std::unexpected(stream_result.error());
    }
    co_return co_await stream_result->collect(std::forward<F>(handler));
  }

  [[nodiscard]] client_view with_defaults(request defaults) const;
  [[nodiscard]] client_view with_default_headers(std::vector<http_header> headers) const;
  [[nodiscard]] client_view with_timeout(timeout_policy timeout) const;
  [[nodiscard]] client_view with_retry(retry_policy retry) const;

 private:
  friend class llm::client;
  client_view(std::shared_ptr<detail::client_core> core, endpoint ep, request defaults = {})
      : core_(std::move(core)), endpoint_(std::move(ep)), defaults_(std::move(defaults)) {}

  std::shared_ptr<detail::client_core> core_;
  endpoint endpoint_;
  request defaults_;
};

}  // namespace llm::proto::gemini
