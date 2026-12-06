#pragma once

#include <llm/async.hpp>
#include <llm/endpoint.hpp>
#include <llm/error.hpp>
#include <llm/policy.hpp>
#include <llm/protocol/adapter.hpp>
#include <llm/protocol/anthropic.hpp>
#include <llm/protocol/gemini.hpp>
#include <llm/protocol/openai_chat.hpp>
#include <llm/protocol/openai_responses.hpp>
#include <llm/stream.hpp>
#include <llm/transport.hpp>
#include <llm/types.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace llm {

namespace detail {
struct client_core;
}

struct client_options {
  retry_policy retry;
  timeout_policy timeouts;
  pool_config pool;
  tls_config tls;
  proxy_config proxy;
  std::string user_agent = "libllm/0.2.0";
  std::size_t max_response_bytes = 64U * 1024U * 1024U;
  std::size_t stream_channel_capacity = 64;
  bool accept_gzip = true;

  /// Client-level persistent request defaults.
  request_defaults defaults;

  /// Optional dependency injection.
  std::shared_ptr<http_transport> transport;
  std::shared_ptr<observer> hooks;
};

class model_handle;

/// Thread-safe asynchronous LLM client supporting both Unified and Native protocol layers.
class client {
 public:
  explicit client(client_options opts = {});
  explicit client(endpoint default_ep, client_options opts = {});

  client(client&&) noexcept;
  client& operator=(client&&) noexcept;
  client(client const&) = delete;
  client& operator=(client const&) = delete;
  ~client();

  // --- Persistent defaults management (thread-safe Copy-On-Write snapshot) ---
  [[nodiscard]] std::shared_ptr<const request_defaults> defaults() const noexcept;
  void set_defaults(request_defaults next);
  void update_defaults(std::move_only_function<void(request_defaults&)> mutator);
  void clear_defaults();

  [[nodiscard]] endpoint const& target_endpoint() const noexcept;
  [[nodiscard]] endpoint const& default_endpoint() const noexcept;

  // --- Unified Layer (using default endpoint) ---
  [[nodiscard]] task<result<response>> generate(generate_request req) const;
  [[nodiscard]] task<result<response_stream>> stream(generate_request req) const;

  template <stream_handler F>
  [[nodiscard]] task<result<response>> stream(generate_request req, F&& on_event) const {
    auto stream_result = co_await stream(std::move(req));
    if (!stream_result) {
      co_return std::unexpected(stream_result.error());
    }
    co_return co_await stream_result->collect(std::forward<F>(on_event));
  }

  // --- Model Handle (value-semantic handle sharing pool & client defaults) ---
  [[nodiscard]] model_handle model(endpoint ep, protocol_kind proto, std::string model_id) const;
  [[nodiscard]] model_handle model(endpoint ep, std::string model_id) const;
  [[nodiscard]] model_handle model(std::string model_id) const;

  // --- Native Protocol Layer Views ---
  [[nodiscard]] proto::openai_chat::client_view openai_chat(endpoint ep) const;
  [[nodiscard]] proto::openai_responses::client_view openai_responses(endpoint ep) const;
  [[nodiscard]] proto::anthropic::client_view anthropic(endpoint ep) const;
  [[nodiscard]] proto::gemini::client_view gemini(endpoint ep) const;

  [[nodiscard]] proto::openai_chat::client_view openai_chat() const;
  [[nodiscard]] proto::openai_responses::client_view openai_responses() const;
  [[nodiscard]] proto::anthropic::client_view anthropic() const;
  [[nodiscard]] proto::gemini::client_view gemini() const;

  // --- Custom protocol registration ---
  void register_protocol(protocol_kind kind, std::shared_ptr<protocol_adapter> adapter);

 private:
  // Shared with every model_handle, client_view and in-flight request derived from this client,
  // so all of them stay valid after the client itself is moved or destroyed.
  std::shared_ptr<detail::client_core> core_;
};

/// Immutable value-semantic model handle with chainable persistent defaults.
///
/// Every `with_*` returns a new handle and leaves this one unchanged. `param` members such as
/// `persistent_defaults().options.max_tokens` are public, so a handle can also be configured by
/// assigning to them directly.
class model_handle {
 public:
  [[nodiscard]] task<result<response>> generate(generate_request req) const;
  [[nodiscard]] task<result<response_stream>> stream(generate_request req) const;

  template <stream_handler F>
  [[nodiscard]] task<result<response>> stream(generate_request req, F&& on_event) const {
    auto stream_result = co_await stream(std::move(req));
    if (!stream_result) {
      co_return std::unexpected(stream_result.error());
    }
    co_return co_await stream_result->collect(std::forward<F>(on_event));
  }

  /// Merges `d` into the handle's persistent defaults field by field, with the same rules as the
  /// client-level defaults. To start over instead, take a fresh handle from `client::model()`.
  [[nodiscard]] model_handle with_defaults(request_defaults d) const&;
  [[nodiscard]] model_handle with_defaults(request_defaults d) &&;

  template <class Self>
  auto with_system(this Self&& self, std::string sys) {
    model_handle copy = std::forward<Self>(self);
    copy.defaults_.system = std::move(sys);
    return copy;
  }

  template <class Self>
  auto with_max_tokens(this Self&& self, std::int32_t n) {
    model_handle copy = std::forward<Self>(self);
    copy.defaults_.options.max_tokens = n;
    return copy;
  }

  template <class Self>
  auto with_temperature(this Self&& self, double t) {
    model_handle copy = std::forward<Self>(self);
    copy.defaults_.options.temperature = t;
    return copy;
  }

  template <class Self>
  auto with_tools(this Self&& self, std::vector<tool> ts) {
    model_handle copy = std::forward<Self>(self);
    copy.defaults_.tools = std::move(ts);
    return copy;
  }

  template <class Self>
  auto with_reasoning(this Self&& self, reasoning_options r) {
    model_handle copy = std::forward<Self>(self);
    copy.defaults_.options.reasoning = std::move(r);
    return copy;
  }

  template <class Self>
  auto with_header(this Self&& self, std::string name, std::string value) {
    model_handle copy = std::forward<Self>(self);
    copy.defaults_.extra_headers.push_back({std::move(name), std::move(value)});
    return copy;
  }

  template <class Self>
  auto with_timeout(this Self&& self, timeout_policy t) {
    model_handle copy = std::forward<Self>(self);
    copy.defaults_.timeout = std::move(t);
    return copy;
  }

  template <class Self>
  auto with_retry(this Self&& self, retry_policy r) {
    model_handle copy = std::forward<Self>(self);
    copy.defaults_.retry = std::move(r);
    return copy;
  }

  [[nodiscard]] endpoint const& target_endpoint() const noexcept { return endpoint_; }
  [[nodiscard]] protocol_kind protocol() const noexcept { return protocol_; }
  [[nodiscard]] std::string const& model_id() const noexcept { return model_id_; }
  [[nodiscard]] request_defaults const& persistent_defaults() const noexcept { return defaults_; }

 private:
  friend class client;
  model_handle(std::shared_ptr<detail::client_core> core, endpoint ep, protocol_kind proto,
               std::string model_id)
      : core_(std::move(core)),
        endpoint_(std::move(ep)),
        protocol_(proto),
        model_id_(std::move(model_id)) {}

  std::shared_ptr<detail::client_core> core_;
  endpoint endpoint_;
  protocol_kind protocol_ = protocol_kind::openai_chat;
  std::string model_id_;
  request_defaults defaults_;
};

}  // namespace llm
