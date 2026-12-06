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

namespace llm::proto::anthropic {

struct cache_control {
  std::string type = "ephemeral";
  std::optional<std::string> ttl;
};

struct system_block {
  std::string text;
  std::optional<cache_control> cache;
};

struct base64_source {
  std::string media_type;
  std::string data;
};

struct url_source {
  std::string url;
};

struct plain_text_source {
  std::string media_type = "text/plain";
  std::string data;
};

struct file_id_source {
  std::string file_id;
};

struct text_block {
  std::string text;
  std::optional<cache_control> cache;
  std::optional<json> citations;
};

struct image_block {
  std::variant<base64_source, url_source, file_id_source> source;
  std::optional<cache_control> cache;
};

struct document_block {
  std::variant<base64_source, url_source, plain_text_source, file_id_source> source;
  std::string title;
  std::string context;
  std::optional<cache_control> cache;
};

struct thinking_block {
  std::string thinking;
  std::string signature;
};

struct redacted_thinking_block {
  std::string data;
};

struct tool_use_block {
  std::string id;
  std::string name;
  json input = json::object();
  std::optional<cache_control> cache;
};

struct tool_result_subblock {
  std::variant<text_block, image_block> content;
};

struct tool_result_block {
  std::string tool_use_id;
  std::variant<std::string, std::vector<tool_result_subblock>> content;
  bool is_error = false;
  std::optional<cache_control> cache;
};

struct raw_block {
  std::string type;
  json payload;
};

using content_block =
    std::variant<text_block, image_block, document_block, thinking_block, redacted_thinking_block,
                 tool_use_block, tool_result_block, raw_block>;

struct thinking_disabled {};
struct thinking_enabled {
  std::int32_t budget_tokens = 0;
};
struct thinking_adaptive {};

using thinking_config = std::variant<thinking_disabled, thinking_enabled, thinking_adaptive>;

struct tool_def {
  std::string name;
  std::string description;
  json input_schema = json{{"type", "object"}, {"properties", json::object()}};
  std::optional<cache_control> cache;
  std::optional<std::string> type;
};

struct auto_choice {
  bool disable_parallel = false;
};
struct any_choice {
  bool disable_parallel = false;
};
struct none_choice {};
struct tool_name_choice {
  std::string name;
  bool disable_parallel = false;
};

using tool_choice = std::variant<auto_choice, any_choice, none_choice, tool_name_choice>;

struct native_message {
  std::string role;
  std::vector<content_block> content;
};
using message = native_message;

struct request {
  param<std::string> model;
  param<std::int32_t> max_tokens;
  param<std::variant<std::string, std::vector<system_block>>> system;
  std::vector<native_message> messages;
  param<double> temperature;
  param<double> top_p;
  param<std::int32_t> top_k;
  param<std::vector<std::string>> stop_sequences;
  param<std::vector<tool_def>> tools;
  param<tool_choice> choice;
  param<thinking_config> thinking;
  param<std::string> metadata_user_id;
  param<std::vector<std::string>> beta_headers;
  param<json> extra_body;
  param<bool> capture_raw;
  std::vector<http_header> extra_headers;
  param<timeout_policy> timeout;
  param<retry_policy> retry;
  bool inherit_defaults = true;
};

struct usage_info {
  std::int64_t input_tokens = 0;
  std::int64_t output_tokens = 0;
  std::int64_t cache_creation_input_tokens = 0;
  std::int64_t cache_read_input_tokens = 0;
};

struct response {
  std::string id;
  std::string type;
  std::string role;
  std::string model;
  std::vector<content_block> content;
  stop_reason stop = stop_reason::none;
  std::string native_stop_reason;
  std::string stop_sequence;
  usage_info usage;
  std::string request_id;
  std::optional<json> raw;
};

namespace events {
struct message_start {
  response value;
};
struct content_block_start {
  std::size_t index = 0;
  content_block block;
};
struct text_delta {
  std::size_t index = 0;
  std::string text;
};
struct input_json_delta {
  std::size_t index = 0;
  std::string partial_json;
};
struct thinking_delta {
  std::size_t index = 0;
  std::string thinking;
};
struct signature_delta {
  std::size_t index = 0;
  std::string signature;
};
using block_delta = std::variant<text_delta, input_json_delta, thinking_delta, signature_delta>;
struct content_block_delta {
  std::size_t index = 0;
  block_delta delta;
};
struct content_block_stop {
  std::size_t index = 0;
};
struct message_delta {
  stop_reason stop = stop_reason::none;
  std::string native_stop_reason;
  std::string stop_sequence;
  usage_info use;
};
struct message_stop {};
struct ping {};
struct error_event {
  error err;
};
struct raw_event {
  std::string type;
  json payload;
};
}  // namespace events

using event =
    std::variant<events::message_start, events::content_block_start, events::content_block_delta,
                 events::content_block_stop, events::message_delta, events::message_stop,
                 events::ping, events::error_event, events::raw_event>;

using messages_stream = async_stream<event, response>;

class client_view {
 public:
  [[nodiscard]] task<result<response>> create(request req) const;
  [[nodiscard]] task<result<messages_stream>> create_stream(request req) const;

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

}  // namespace llm::proto::anthropic
