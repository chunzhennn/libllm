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

namespace llm::proto::openai_chat {

struct chat_message {
  using role_type = llm::role;
  role_type role = llm::role::user;
  std::variant<std::monostate, std::string, std::vector<content_part>> content;
  std::string name;
  std::vector<tool_call_part> tool_calls;
  std::string tool_call_id;
  std::string refusal;
  std::string reasoning;
};

struct usage_info {
  std::int64_t prompt_tokens = 0;
  std::int64_t completion_tokens = 0;
  std::int64_t total_tokens = 0;
  std::optional<json> prompt_tokens_details;
  std::optional<json> completion_tokens_details;
  std::optional<double> cost;
};

struct choice {
  std::int32_t index = 0;
  chat_message message;
  std::string finish_reason;
  stop_reason reason = stop_reason::none;
  std::string native_finish_reason;
  std::optional<json> logprobs;
};

struct response {
  std::string id;
  std::string object;
  std::string model;
  std::string system_fingerprint;
  std::string service_tier;
  std::int64_t created = 0;
  std::vector<choice> choices;
  usage_info usage;
  std::string request_id;
  std::optional<json> raw;
};

/// One entry of a chunk's `delta.tool_calls`: only the fields present on the wire are filled, and
/// `arguments_delta` is a fragment to append.
struct tool_call_delta {
  std::size_t index = 0;
  std::string id;
  std::string name;
  std::string arguments_delta;
};

struct choice_delta {
  std::int32_t index = 0;
  std::optional<std::string> role;
  std::optional<std::string> content;
  std::optional<std::string> reasoning;
  std::optional<std::string> refusal;
  std::vector<tool_call_delta> tool_calls;
  std::string finish_reason;
  stop_reason reason = stop_reason::none;
  std::string native_finish_reason;
};

struct chunk {
  std::string id;
  std::string model;
  std::string system_fingerprint;
  std::int64_t created = 0;
  std::vector<choice_delta> choices;
  std::optional<usage_info> usage;
  std::optional<json> raw;
};

struct request {
  param<std::string> model;
  std::vector<chat_message> messages;
  param<std::int32_t> max_tokens;
  param<std::int32_t> max_completion_tokens;
  param<double> temperature;
  param<double> top_p;
  param<double> frequency_penalty;
  param<double> presence_penalty;
  param<std::int32_t> n;
  param<std::int32_t> seed;
  param<std::int32_t> top_logprobs;
  param<bool> logprobs;
  param<bool> parallel_tool_calls;
  param<bool> store;
  param<std::vector<std::string>> stop;
  param<std::string> user;
  param<std::string> reasoning_effort;
  param<std::string> service_tier;
  param<std::vector<tool>> tools;
  param<tool_choice> choice;
  param<response_format> format;
  param<json> prediction;
  param<json> logit_bias;
  param<json> metadata;
  param<json> extra_body;
  param<bool> capture_raw;
  std::vector<http_header> extra_headers;
  param<timeout_policy> timeout;
  param<retry_policy> retry;
  bool inherit_defaults = true;
};

using chat_stream = async_stream<chunk, response>;

class client_view {
 public:
  [[nodiscard]] task<result<response>> create(request req) const;
  [[nodiscard]] task<result<chat_stream>> create_stream(request req) const;

  template <stream_handler<chunk> F>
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

}  // namespace llm::proto::openai_chat
