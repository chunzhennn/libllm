#pragma once
#include <functional>
#include <llm/async.hpp>
#include <llm/error.hpp>
#include <llm/transport.hpp>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>
namespace llm {
enum class protocol_kind { openai_chat, openai_responses, anthropic, gemini };

/// `protocol_kind` value for a user-defined protocol, to be registered with
/// `client::register_protocol()`. `id` must be below 0x100'0000; values `0x100` and above are
/// reserved for this purpose and never used by the built-in protocols.
[[nodiscard]] constexpr protocol_kind custom_protocol(unsigned id) noexcept {
  return static_cast<protocol_kind>(0x100U + (id & 0xFF'FF'FFU));
}
[[nodiscard]] std::string_view to_string(protocol_kind kind) noexcept;
namespace auth {
struct none {};
struct bearer {
  std::string token;
};
struct header {
  std::string name;
  std::string value;
};
struct query_param {
  std::string name;
  std::string value;
};
struct dynamic {
  std::shared_ptr<std::move_only_function<task<result<header>>()>> provider;
};
}  // namespace auth
using auth_scheme =
    std::variant<auth::none, auth::bearer, auth::header, auth::query_param, auth::dynamic>;
/// Behaviour differences between gateways and OpenAI-compatible backends.
struct protocol_dialect {
  bool responses_stateless_default = false;
  bool responses_accept_done_sentinel = true;
  bool chat_send_stream_include_usage = true;
  bool chat_prefer_max_completion_tokens = true;
  bool gemini_use_json_schema_field = true;
  bool openrouter_extensions = false;
  /// Chat Completions has no standard field for reasoning in assistant history. When true, the
  /// Unified layer sends a `reasoning_part` back as the `reasoning_content` extension used by
  /// DeepSeek, Qwen and similar APIs (`reasoning` behind OpenRouter). Native requests always send
  /// `chat_message::reasoning` when it is set.
  bool chat_replay_reasoning = false;
};
struct endpoint {
  std::string base_url;
  protocol_kind default_protocol = protocol_kind::openai_chat;
  auth_scheme auth = auth::none{};
  std::vector<http_header> default_headers;
  std::vector<http_query_param> default_query;
  protocol_dialect dialect;
  [[nodiscard]] static endpoint openrouter(std::string api_key);
  [[nodiscard]] static endpoint openai(std::string api_key);
  [[nodiscard]] static endpoint anthropic(std::string api_key, std::string version = "2023-06-01");
  [[nodiscard]] static endpoint gemini(std::string api_key);
  [[nodiscard]] static endpoint openai_compatible(std::string base_url, std::string api_key = {});
  template <class Self>
  auto&& with_protocol(this Self&& self, protocol_kind p) noexcept {
    self.default_protocol = p;
    return std::forward<Self>(self);
  }
  template <class Self>
  auto&& with_base_url(this Self&& self, std::string url) {
    self.base_url = std::move(url);
    return std::forward<Self>(self);
  }
  template <class Self>
  auto&& with_auth(this Self&& self, auth_scheme scheme) {
    self.auth = std::move(scheme);
    return std::forward<Self>(self);
  }
  template <class Self>
  auto&& with_header(this Self&& self, std::string name, std::string value) {
    self.default_headers.push_back({std::move(name), std::move(value)});
    return std::forward<Self>(self);
  }
  template <class Self>
  auto&& with_query(this Self&& self, std::string name, std::string value) {
    self.default_query.push_back({std::move(name), std::move(value)});
    return std::forward<Self>(self);
  }
  template <class Self>
  auto&& with_openrouter_app(this Self&& self, std::string referer, std::string title = {}) {
    if (!referer.empty())
      self.default_headers.push_back({"HTTP-Referer", std::move(referer)});
    if (!title.empty())
      self.default_headers.push_back({"X-OpenRouter-Title", std::move(title)});
    return std::forward<Self>(self);
  }
};
}  // namespace llm
