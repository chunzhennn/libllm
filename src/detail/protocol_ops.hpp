#pragma once

#include "detail/pipeline.hpp"
#include "detail/protocol_common.hpp"

#include <llm/protocol/adapter.hpp>
#include <llm/stream.hpp>

#include <atomic>
#include <memory>
#include <string_view>
#include <utility>

namespace llm::detail {

// Shared protocol_adapter implementation driven by per-protocol traits. Each protocol defines:
//   - static constexpr protocol_kind kind
//   - static constexpr bool supports_openrouter_empty_model
//   - using request_type, response_type, stream_event_type
//   - defaults_to_native(request_defaults const&, endpoint const&) -> request_type
//   - merge_native(request_type const&, request_type const&) -> request_type
//   - unified_to_native(generate_request const&, endpoint const&) -> result<request_type>
//   - encode_native(request_type const&, endpoint const&, bool stream, bool allow_or_empty_model)
//   - decode_native(std::string_view body, std::string_view request_id, bool capture_raw)
//   - native_to_unified(response_type const&) -> llm::response
//   - make_unified_decoder(endpoint const&, bool capture_raw) -> std::unique_ptr<stream_decoder>
//   - make_native_decoder(endpoint const&, bool capture_raw)
//         -> std::unique_ptr<typed_stream_decoder<stream_event_type, response_type>>
template <class Traits>
class basic_protocol_adapter final : public protocol_adapter {
 public:
  protocol_kind kind() const noexcept override { return Traits::kind; }

  result<encoded_wire_request> encode_request(generate_request const& req, endpoint const& ep,
                                              bool stream) const override {
    if (auto v = validate_req(req, ep); !v) {
      return std::unexpected(v.error());
    }
    bool allow_empty =
        Traits::supports_openrouter_empty_model && allow_openrouter_empty_model(req, ep);
    auto nat = Traits::unified_to_native(req, ep);
    if (!nat) {
      return std::unexpected(nat.error());
    }
    return Traits::encode_native(*nat, ep, stream, allow_empty);
  }

  result<llm::response> decode_response(std::string_view body, std::string_view request_id,
                                        bool capture_raw) const override {
    auto nat = Traits::decode_native(body, request_id, capture_raw);
    if (!nat) {
      return std::unexpected(nat.error());
    }
    return Traits::native_to_unified(*nat);
  }

  std::unique_ptr<stream_decoder> make_stream_decoder(endpoint const& ep,
                                                      bool capture_raw) const override {
    return Traits::make_unified_decoder(ep, capture_raw);
  }
};

template <class Traits>
typename Traits::request_type resolve_native_request(
    client_core const& core, endpoint const& ep, typename Traits::request_type const& view_defaults,
    typename Traits::request_type const& call) {
  if (!call.inherit_defaults) {
    return call;
  }
  auto client_defs = core.defaults.load(std::memory_order_acquire);
  auto base = Traits::defaults_to_native(*client_defs, ep);
  auto mid = Traits::merge_native(base, view_defaults);
  return Traits::merge_native(mid, call);
}

// Arguments are taken by value so the returned lazy coroutine owns everything it touches even if
// invoked on a temporary client_view.
template <class Traits>
task<result<typename Traits::response_type>> execute_native_unary(
    std::shared_ptr<client_core> core, endpoint ep, typename Traits::request_type view_defaults,
    typename Traits::request_type req) {
  auto effective = resolve_native_request<Traits>(*core, ep, view_defaults, req);
  auto wire = Traits::encode_native(effective, ep, false, false);
  if (!wire) {
    co_return std::unexpected(wire.error());
  }
  bool capture_raw = effective.capture_raw.resolve().value_or(true);
  execution_params params{
      .ep = std::move(ep),
      .proto = Traits::kind,
      .model = effective.model.resolve().value_or(""),
      .extra_headers = std::move(effective.extra_headers),
      .timeout = effective.timeout.resolve(),
      .retry = effective.retry.resolve(),
  };
  co_return co_await core->execute_unary_custom<typename Traits::response_type>(
      std::move(params), std::move(*wire),
      [capture_raw](std::string_view body, std::string_view rid) {
        return Traits::decode_native(body, rid, capture_raw);
      });
}

template <class Traits>
task<result<async_stream<typename Traits::stream_event_type, typename Traits::response_type>>>
execute_native_stream(std::shared_ptr<client_core> core, endpoint ep,
                      typename Traits::request_type view_defaults,
                      typename Traits::request_type req) {
  auto effective = resolve_native_request<Traits>(*core, ep, view_defaults, req);
  auto wire = Traits::encode_native(effective, ep, true, false);
  if (!wire) {
    co_return std::unexpected(wire.error());
  }
  bool capture_raw_stream = effective.capture_raw.resolve().value_or(false);
  bool capture_raw_fallback = effective.capture_raw.resolve().value_or(true);
  endpoint ep_for_decoder = ep;
  execution_params params{
      .ep = std::move(ep),
      .proto = Traits::kind,
      .model = effective.model.resolve().value_or(""),
      .extra_headers = std::move(effective.extra_headers),
      .timeout = effective.timeout.resolve(),
      .retry = effective.retry.resolve(),
  };
  co_return co_await core->execute_stream_custom<typename Traits::stream_event_type,
                                                 typename Traits::response_type>(
      std::move(params), std::move(*wire),
      [ep_for_decoder = std::move(ep_for_decoder), capture_raw_stream]() {
        return Traits::make_native_decoder(ep_for_decoder, capture_raw_stream);
      },
      [capture_raw_fallback](std::string_view body, std::string_view rid) {
        return Traits::decode_native(body, rid, capture_raw_fallback);
      });
}

}  // namespace llm::detail
