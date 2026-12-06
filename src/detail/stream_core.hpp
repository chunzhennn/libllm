#pragma once

#include <llm/protocol/adapter.hpp>

namespace llm::detail {

// A task that is already complete with `value`.
template <class T>
task<T> ready(T value) {
  co_return std::move(value);
}

// Native stream decoder built on a protocol "core". A core owns the parsing and aggregation of one
// streaming attempt and is shared with the Unified decoder of the same protocol, so that both see
// exactly the same state machine. It provides:
//
//   result<std::optional<Event>> on_event(std::string_view event_name, std::string_view data);
//   result<Response> finish(std::string_view request_id) const;
//   result<Response> finish_partial(std::string_view request_id) const;
//
// A missing optional is a terminal sentinel such as "[DONE]" that carries no event.
template <class Event, class Response, class Core>
class core_stream_decoder final : public typed_stream_decoder<Event, Response> {
 public:
  template <class... Args>
  explicit core_stream_decoder(Args&&... args) : core_(std::forward<Args>(args)...) {}

  task<result<bool>> on_sse_event(
      std::string_view event_name, std::string_view data,
      typename typed_stream_decoder<Event, Response>::event_emitter& emit) override {
    auto frame = core_.on_event(event_name, data);
    if (!frame) {
      co_return std::unexpected(frame.error());
    }
    if (!*frame) {
      co_return true;
    }
    co_return co_await emit(std::move(**frame));
  }

  result<Response> finish(std::string_view request_id) override { return core_.finish(request_id); }

  result<Response> finish_partial(std::string_view request_id) override {
    return core_.finish_partial(request_id);
  }

 private:
  Core core_;
};

}  // namespace llm::detail
