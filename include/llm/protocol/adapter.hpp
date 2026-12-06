#pragma once
#include <functional>
#include <llm/endpoint.hpp>
#include <llm/error.hpp>
#include <llm/stream.hpp>
#include <llm/transport.hpp>
#include <llm/types.hpp>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
namespace llm {
struct encoded_wire_request {
  std::string method = "POST";
  std::string path;
  std::vector<http_query_param> query;
  std::vector<http_header> headers;
  std::string body;
};
/// SSE state machine of one streaming attempt: turns SSE events into `Event`s and, once the stream
/// ends, aggregates them into a `FinalResponse`. A fresh instance is created for every attempt.
///
/// The Unified layer uses `stream_decoder`; the native protocol streams instantiate this template
/// with their own event and response types.
template <class Event, class FinalResponse>
class typed_stream_decoder {
 public:
  using event_emitter = std::move_only_function<task<bool>(Event)>;

  virtual ~typed_stream_decoder() = default;

  /// Handles one SSE event, emitting 0..N events through `emit`. `emit` returns false when the
  /// consumer went away; propagate that as `false`.
  [[nodiscard]] virtual task<result<bool>> on_sse_event(std::string_view event_name,
                                                        std::string_view data,
                                                        event_emitter& emit) = 0;

  /// Aggregates the complete response at the end of the stream, or reports why the stream is
  /// incomplete or invalid.
  [[nodiscard]] virtual result<FinalResponse> finish(std::string_view request_id) = 0;

  /// Aggregates whatever was received so far. Used when the consumer deliberately stops the stream
  /// early: the result is a well-formed response whose finish_reason is usually
  /// stop_reason::none. The default falls back to `finish`, so a decoder that cannot aggregate a
  /// partial stream simply reports an error and the caller sees a cancellation instead.
  [[nodiscard]] virtual result<FinalResponse> finish_partial(std::string_view request_id) {
    return finish(request_id);
  }
};

/// Decoder producing Unified Layer events; what `protocol_adapter` hands to the pipeline.
using stream_decoder = typed_stream_decoder<stream_event, response>;

class protocol_adapter {
 public:
  virtual ~protocol_adapter() = default;
  [[nodiscard]] virtual protocol_kind kind() const noexcept = 0;
  [[nodiscard]] virtual result<encoded_wire_request> encode_request(
      generate_request const& effective_req, endpoint const& ep, bool stream) const = 0;
  [[nodiscard]] virtual result<response> decode_response(std::string_view body,
                                                         std::string_view request_id,
                                                         bool capture_raw) const = 0;
  [[nodiscard]] virtual std::unique_ptr<stream_decoder> make_stream_decoder(
      endpoint const& ep, bool capture_raw) const = 0;
};
}  // namespace llm
