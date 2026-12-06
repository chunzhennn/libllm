#pragma once
#include <boost/asio/awaitable.hpp>
#include <boost/asio/cancellation_signal.hpp>
#include <boost/asio/co_spawn.hpp>
#include <boost/asio/detached.hpp>
#include <boost/asio/io_context.hpp>
#include <exception>
#include <optional>
#include <utility>
namespace llm {
template <class T = void>
using task = boost::asio::awaitable<T>;
namespace detail {
template <class T>
struct sync_state {
  std::optional<T> value;
  std::exception_ptr exception;
};
template <class T>
task<void> sync_await(task<T> work, sync_state<T>& state) {
  try {
    state.value.emplace(co_await std::move(work));
  } catch (...) {
    state.exception = std::current_exception();
  }
}
inline task<void> sync_await_void(task<void> work, sync_state<int>& state) {
  try {
    co_await std::move(work);
  } catch (...) {
    state.exception = std::current_exception();
  }
}
}  // namespace detail
/// Runs `work` to completion on `ctx`, which must not be run from another thread at the same time.
///
/// Idle connections are pooled per io_context, so calling this repeatedly with the same `ctx`
/// lets the transport reuse its keep-alive connections. The one-argument `sync_wait` creates a
/// fresh io_context per call and therefore opens a new connection every time.
template <class T>
[[nodiscard]] T sync_wait(boost::asio::io_context& ctx, task<T> work) {
  detail::sync_state<T> state;
  boost::asio::co_spawn(ctx, detail::sync_await(std::move(work), state), boost::asio::detached);
  if (ctx.stopped()) {
    ctx.restart();
  }
  ctx.run();
  if (state.exception)
    std::rethrow_exception(state.exception);
  return std::move(*state.value);
}
inline void sync_wait(boost::asio::io_context& ctx, task<void> work) {
  detail::sync_state<int> state;
  boost::asio::co_spawn(ctx, detail::sync_await_void(std::move(work), state),
                        boost::asio::detached);
  if (ctx.stopped()) {
    ctx.restart();
  }
  ctx.run();
  if (state.exception)
    std::rethrow_exception(state.exception);
}
template <class T>
[[nodiscard]] T sync_wait(task<T> work) {
  boost::asio::io_context ctx;
  return sync_wait(ctx, std::move(work));
}
inline void sync_wait(task<void> work) {
  boost::asio::io_context ctx;
  sync_wait(ctx, std::move(work));
}
}  // namespace llm
