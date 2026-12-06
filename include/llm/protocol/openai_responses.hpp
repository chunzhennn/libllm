#pragma once

#include <llm/endpoint.hpp>
#include <llm/stream.hpp>
#include <llm/types.hpp>

#include <cstddef>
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

namespace llm::proto::openai_responses {

struct input_text {
  std::string text;
};
struct input_image {
  std::string url;
  std::string file_id;
  image_detail detail = image_detail::automatic;
};
struct input_file {
  std::string file_id;
  std::string file_data;
  std::string file_url;
  std::string filename;
};
struct output_text {
  std::string text;
  json annotations = json::array();
};
struct refusal_content {
  std::string refusal;
};

using input_content =
    std::variant<input_text, input_image, input_file, output_text, refusal_content>;

struct message_item {
  using role_type = llm::role;
  std::string id;
  role_type role = llm::role::user;
  std::vector<input_content> content;
};
struct function_call_item {
  std::string id;
  std::string call_id;
  std::string name;
  std::string arguments;
  std::string status;
};
struct function_call_output_item {
  std::string call_id;
  std::variant<std::string, std::vector<input_content>> output;
  std::string status;
};
struct reasoning_item {
  std::string id;
  std::string encrypted_content;
  std::string status;
  std::vector<std::string> summary;
};
struct item_reference_item {
  std::string id;
};
struct raw_item {
  std::string type;
  json payload;
};

using input_item = std::variant<message_item, function_call_item, function_call_output_item,
                                reasoning_item, item_reference_item, raw_item>;

struct function_tool {
  std::string name;
  std::string description;
  json parameters = json{{"type", "object"}, {"properties", json::object()}};
  std::optional<bool> strict;
};
struct web_search_tool {
  std::string type = "web_search_preview";
  std::string search_context_size;
  json user_location;
};
struct file_search_tool {
  std::vector<std::string> vector_store_ids;
  std::optional<int> max_num_results;
};
struct code_interpreter_tool {
  json container;
};
struct mcp_tool {
  std::string server_label;
  std::string server_url;
  std::vector<http_header> headers;
  std::vector<std::string> allowed_tools;
  std::string require_approval;
};
struct raw_tool {
  json payload;
};

using tool_def = std::variant<function_tool, web_search_tool, file_search_tool,
                              code_interpreter_tool, mcp_tool, raw_tool>;

struct reasoning_param {
  param<reasoning_effort> effort;
  param<std::string> summary;
};

struct text_config {
  param<response_format> format;
};

struct request {
  param<std::string> model;
  param<std::string> instructions;
  param<std::string> previous_response_id;
  param<std::string> conversation;
  param<std::string> truncation;
  param<std::string> service_tier;
  param<std::string> user;
  std::variant<std::string, std::vector<input_item>> input = std::string{};
  param<std::int32_t> max_output_tokens;
  param<std::int32_t> max_tool_calls;
  param<std::int32_t> top_logprobs;
  param<double> temperature;
  param<double> top_p;
  param<bool> parallel_tool_calls;
  param<bool> store;
  param<bool> background;
  param<reasoning_param> reasoning;
  param<text_config> text;
  param<std::vector<tool_def>> tools;
  param<tool_choice> choice;
  param<std::vector<std::string>> include;
  param<json> metadata;
  param<json> extra_body;
  param<bool> capture_raw;
  std::vector<http_header> extra_headers;
  param<timeout_policy> timeout;
  param<retry_policy> retry;
  bool inherit_defaults = true;
};

struct output_message_item {
  using role_type = llm::role;
  std::string id;
  std::string status;
  role_type role = llm::role::assistant;
  std::vector<input_content> content;
};
struct output_reasoning_item {
  std::string id;
  std::string status;
  std::string encrypted_content;
  std::vector<std::string> summary;
};
struct output_function_call_item {
  std::string id;
  std::string call_id;
  std::string name;
  std::string arguments;
  std::string status;
};
struct output_raw_item {
  std::string type;
  std::string id;
  std::string status;
  json payload;
};

using output_item = std::variant<output_message_item, output_reasoning_item,
                                 output_function_call_item, output_raw_item>;

struct usage_info {
  std::int64_t input_tokens = 0;
  std::int64_t output_tokens = 0;
  std::int64_t total_tokens = 0;
  std::int64_t cached_tokens = 0;
  std::int64_t reasoning_tokens = 0;
  std::optional<double> cost;
};

struct response {
  std::string id;
  std::string model;
  std::string status;
  std::string incomplete_reason;
  std::string output_text;
  std::int64_t created_at = 0;
  std::optional<json> error_obj;
  std::vector<output_item> output;
  usage_info usage;
  std::string request_id;
  std::optional<json> raw;
};

namespace events {
struct response_created {
  std::string id;
  std::string model;
};
struct response_in_progress {
  std::string id;
  std::string model;
};
struct response_completed {
  response final;
};
struct response_incomplete {
  response final;
};
struct response_failed {
  error err;
};
struct output_item_added {
  std::size_t output_index = 0;
  output_item item;
};
struct output_item_done {
  std::size_t output_index = 0;
  output_item item;
};
struct content_part_added {
  std::size_t output_index = 0;
  std::size_t content_index = 0;
  input_content part;
};
struct content_part_done {
  std::size_t output_index = 0;
  std::size_t content_index = 0;
  input_content part;
};
struct output_text_delta {
  std::size_t output_index = 0;
  std::size_t content_index = 0;
  std::string delta;
};
struct output_text_done {
  std::size_t output_index = 0;
  std::size_t content_index = 0;
  std::string text;
};
struct refusal_delta {
  std::size_t output_index = 0;
  std::size_t content_index = 0;
  std::string delta;
};
struct reasoning_summary_text_delta {
  std::size_t output_index = 0;
  std::size_t summary_index = 0;
  std::string delta;
};
struct reasoning_text_delta {
  std::size_t output_index = 0;
  std::size_t content_index = 0;
  std::string delta;
};
struct function_call_arguments_delta {
  std::size_t output_index = 0;
  std::string item_id;
  std::string call_id;
  std::string name;
  std::string delta;
};
struct function_call_arguments_done {
  std::size_t output_index = 0;
  std::string item_id;
  std::string call_id;
  std::string name;
  std::string arguments;
};
struct raw_event {
  std::string type;
  json payload;
};
}  // namespace events

using event =
    std::variant<events::response_created, events::response_in_progress, events::response_completed,
                 events::response_incomplete, events::response_failed, events::output_item_added,
                 events::output_item_done, events::content_part_added, events::content_part_done,
                 events::output_text_delta, events::output_text_done, events::refusal_delta,
                 events::reasoning_summary_text_delta, events::reasoning_text_delta,
                 events::function_call_arguments_delta, events::function_call_arguments_done,
                 events::raw_event>;

using responses_stream = async_stream<event, response>;

class client_view {
 public:
  [[nodiscard]] task<result<response>> create(request req) const;
  [[nodiscard]] task<result<responses_stream>> create_stream(request req) const;

  template <stream_handler<event> F>
  [[nodiscard]] task<result<response>> create_stream(request req, F&& handler) const {
    auto stream_result = co_await create_stream(std::move(req));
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

}  // namespace llm::proto::openai_responses
