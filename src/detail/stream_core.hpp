#pragma once

#include "detail/yyjson_codec.hpp"

#include <llm/protocol/adapter.hpp>

#include <string>
#include <string_view>
#include <utility>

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

// CRTP base for Unified stream decoders backed by a protocol stream core. Derived classes only
// supply `project(Frame&&, [std::string_view data,] event_emitter&)` and optionally override
// `on_done(event_emitter&)`.
template <class Derived, class Core, auto ToUnified>
class unified_stream_decoder_base : public stream_decoder {
 public:
  template <class... Args>
  explicit unified_stream_decoder_base(Args&&... args) : core_(std::forward<Args>(args)...) {}

  task<result<bool>> on_sse_event(std::string_view event_name, std::string_view data,
                                  event_emitter& emit) override {
    auto frame = core_.on_event(event_name, data);
    if (!frame) {
      co_return std::unexpected(frame.error());
    }
    if (!*frame) {
      co_return co_await static_cast<Derived*>(this)->on_done(emit);
    }
    auto& self = *static_cast<Derived*>(this);
    if constexpr (requires { self.project(std::move(**frame), data, emit); }) {
      co_return co_await self.project(std::move(**frame), data, emit);
    } else {
      co_return co_await self.project(std::move(**frame), emit);
    }
  }

  result<llm::response> finish(std::string_view request_id) override {
    auto nat = core_.finish(request_id);
    if (!nat) {
      return std::unexpected(nat.error());
    }
    return ToUnified(*nat);
  }

  result<llm::response> finish_partial(std::string_view request_id) override {
    auto nat = core_.finish_partial(request_id);
    if (!nat) {
      return std::unexpected(nat.error());
    }
    return ToUnified(*nat);
  }

 protected:
  task<bool> on_done(event_emitter&) { co_return true; }

  static task<bool> emit_vendor_event(std::string_view event_type, std::string_view data,
                                      event_emitter& emit) {
    co_return co_await emit(stream_events::vendor_event{
        std::string{event_type}, parse_json_yy(data).value_or(json(nullptr))});
  }

  Core core_;
};

}  // namespace llm::detail
