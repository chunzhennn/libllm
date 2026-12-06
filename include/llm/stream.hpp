#pragma once

#include <llm/async.hpp>
#include <llm/error.hpp>
#include <llm/types.hpp>

#include <boost/asio/as_tuple.hpp>
#include <boost/asio/dispatch.hpp>
#include <boost/asio/experimental/concurrent_channel.hpp>
#include <boost/asio/use_awaitable.hpp>

#include <atomic>
#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <variant>

namespace llm {

namespace stream_events {
struct message_start {
  std::string response_id;
  std::string model;
};
struct text_delta {
  std::size_t choice_index = 0;
  std::size_t part_index = 0;
  std::string delta;
};
struct reasoning_delta {
  std::size_t choice_index = 0;
  std::size_t part_index = 0;
  std::string delta;
  std::string signature_delta;
};
struct tool_call_start {
  std::size_t choice_index = 0;
  std::size_t part_index = 0;
  std::string id;
  std::string name;
  std::string thought_signature;
};
struct tool_call_delta {
  std::size_t choice_index = 0;
  std::size_t part_index = 0;
  std::string id;
  std::string arguments_delta;
};
struct tool_call_done {
  std::size_t choice_index = 0;
  std::size_t part_index = 0;
  tool_call_part call;
};
struct refusal_delta {
  std::size_t choice_index = 0;
  std::size_t part_index = 0;
  std::string delta;
};
struct usage_update {
  token_usage usage;
};
struct message_finish {
  std::size_t choice_index = 0;
  stop_reason reason = stop_reason::none;
  std::string native_reason;
};
struct vendor_event {
  std::string type;
  json payload;
};
}  // namespace stream_events

using stream_event = std::variant<stream_events::message_start, stream_events::text_delta,
                                  stream_events::reasoning_delta, stream_events::tool_call_start,
                                  stream_events::tool_call_delta, stream_events::tool_call_done,
                                  stream_events::refusal_delta, stream_events::usage_update,
                                  stream_events::message_finish, stream_events::vendor_event>;

enum class stream_control { continue_stream, stop_stream };

template <class F, class Event = stream_event>
concept stream_handler = requires(F& f, Event const& ev) {
  { f(ev) } -> std::same_as<void>;
} || requires(F& f, Event const& ev) {
  { f(ev) } -> std::same_as<stream_control>;
} || requires(F& f, Event const& ev) {
  { f(ev) } -> std::same_as<task<void>>;
} || requires(F& f, Event const& ev) {
  { f(ev) } -> std::same_as<task<stream_control>>;
};

/// Pull-based bounded-channel async stream shared by Unified and Native protocol layers.
///
/// Instances are not copyable and must be used from one coroutine at a time, but that coroutine may
/// live on an io_context served by several threads; `cancel()` may be called from any thread.
template <class Event, class FinalResponse>
class async_stream {
 public:
  struct state : std::enable_shared_from_this<state> {
    // concurrent_channel is thread-safe: the producer coroutine and the consumer may be resumed on
    // different threads of a multi-threaded io_context (the plain experimental::channel is not).
    using channel_type = boost::asio::experimental::concurrent_channel<void(
        boost::system::error_code, std::unique_ptr<Event>)>;

    channel_type channel;
    boost::asio::cancellation_signal cancel_signal;
    std::atomic<bool> cancel_requested{false};
    std::atomic<bool> partial_requested{
        false};  // the consumer stopped early and wants a partial result
    std::mutex result_mutex;
    std::optional<result<FinalResponse>> final_result;

    explicit state(boost::asio::any_io_executor ex, std::size_t capacity)
        : channel(std::move(ex), capacity) {}

    [[nodiscard]] task<bool> send(Event event) {
      if (cancel_requested.load(std::memory_order_acquire)) {
        co_return false;
      }
      auto boxed = std::make_unique<Event>(std::move(event));
      auto [ec] = co_await channel.async_send(boost::system::error_code{}, std::move(boxed),
                                              boost::asio::as_tuple(boost::asio::use_awaitable));
      if (ec || cancel_requested.load(std::memory_order_acquire)) {
        co_return false;
      }
      co_return true;
    }

    void set_result_once(result<FinalResponse> value) {
      std::lock_guard lock(result_mutex);
      if (!final_result.has_value()) {
        final_result.emplace(std::move(value));
      }
    }

    [[nodiscard]] bool has_result() {
      std::lock_guard lock(result_mutex);
      return final_result.has_value();
    }

    [[nodiscard]] std::optional<result<FinalResponse>> take_result() {
      std::lock_guard lock(result_mutex);
      return std::move(final_result);
    }

    void complete(result<FinalResponse> value) {
      set_result_once(std::move(value));
      channel.close();
    }

    void request_cancel() noexcept {
      if (cancel_requested.exchange(true, std::memory_order_acq_rel)) {
        return;
      }
      // Pre-seed the result so finish() reports the cancellation even if the producer never runs
      // again. When the consumer asked for a partial response, the producer decides the outcome.
      if (!partial_requested.load(std::memory_order_acquire)) {
        set_result_once(std::unexpected(error{error_kind::cancelled, "stream cancelled"}));
      }
      auto self = this->shared_from_this();
      boost::asio::dispatch(channel.get_executor(), [self]() noexcept {
        self->cancel_signal.emit(boost::asio::cancellation_type::terminal);
        self->channel.close();
      });
    }
  };

  explicit async_stream(std::shared_ptr<state> st) noexcept : state_(std::move(st)) {}
  async_stream(async_stream&& other) noexcept : state_(std::move(other.state_)) {}
  async_stream& operator=(async_stream&& other) noexcept {
    if (this != &other) {
      release();
      state_ = std::move(other.state_);
    }
    return *this;
  }
  async_stream(async_stream const&) = delete;
  async_stream& operator=(async_stream const&) = delete;
  ~async_stream() { release(); }

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

  /// Pull the next event; returns std::nullopt when completed or errored.
  [[nodiscard]] task<std::optional<Event>> next() {
    if (!state_) {
      co_return std::nullopt;
    }
    auto recv_res =
        co_await state_->channel.async_receive(boost::asio::as_tuple(boost::asio::use_awaitable));
    if (std::get<0>(recv_res) || !std::get<1>(recv_res)) {
      co_return std::nullopt;
    }
    co_return std::optional<Event>{std::move(*std::get<1>(recv_res))};
  }

  /// Cancel the underlying HTTP stream (thread/coroutine safe and idempotent).
  void cancel() noexcept {
    if (!state_) {
      return;
    }
    state_->request_cancel();
  }

  /// Drain remaining events and return the aggregated final response (or error).
  [[nodiscard]] task<result<FinalResponse>> finish() {
    if (!state_) {
      co_return std::unexpected(error{error_kind::cancelled, "stream released"});
    }
    while (true) {
      auto recv_res =
          co_await state_->channel.async_receive(boost::asio::as_tuple(boost::asio::use_awaitable));
      if (std::get<0>(recv_res)) {
        break;
      }
    }
    if (auto out = state_->take_result()) {
      co_return std::move(*out);
    }
    if (state_->cancel_requested.load(std::memory_order_acquire)) {
      co_return std::unexpected(error{error_kind::cancelled, "stream cancelled"});
    }
    co_return std::unexpected(
        error{error_kind::protocol, "stream finished without final response"});
  }

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

  /// Consume all remaining events via handler and return the final aggregated response.
  ///
  /// When the handler returns `stream_control::stop_stream`, the stream is cancelled and what was
  /// received up to that point is aggregated instead: the result is a successful response whose
  /// finish_reason is `stop_reason::none` unless the provider had already reported one.
  template <stream_handler<Event> F>
  [[nodiscard]] task<result<FinalResponse>> collect(F&& handler) {
    if (!state_) {
      co_return std::unexpected(error{error_kind::cancelled, "stream released"});
    }
    while (true) {
      auto event = co_await next();
      if (!event) {
        break;
      }
      if constexpr (requires {
                      { handler(*event) } -> std::same_as<stream_control>;
                    }) {
        if (handler(*event) == stream_control::stop_stream) {
          stop_and_collect();
          break;
        }
      } else if constexpr (requires {
                             { handler(*event) } -> std::same_as<task<stream_control>>;
                           }) {
        if (co_await handler(*event) == stream_control::stop_stream) {
          stop_and_collect();
          break;
        }
      } else if constexpr (requires {
                             { handler(*event) } -> std::same_as<task<void>>;
                           }) {
        co_await handler(*event);
      } else {
        handler(*event);
      }
    }
    co_return co_await finish();
  }

 private:
  // Stop reading and ask the producer for the aggregated response so far (see collect()).
  void stop_and_collect() noexcept {
    if (!state_) {
      return;
    }
    state_->partial_requested.store(true);
    cancel();
  }

  void release() noexcept {
    if (!state_) {
      return;
    }
    if (!state_->has_result()) {
      state_->request_cancel();
    } else {
      auto st = state_;
      boost::asio::dispatch(st->channel.get_executor(), [st]() noexcept { st->channel.close(); });
    }
    state_.reset();
  }

  std::shared_ptr<state> state_;
};

using response_stream = async_stream<stream_event, response>;

}  // namespace llm
