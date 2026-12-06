#include <llm/tools.hpp>

#include <boost/asio/as_tuple.hpp>
#include <boost/asio/co_spawn.hpp>
#include <boost/asio/detached.hpp>
#include <boost/asio/experimental/concurrent_channel.hpp>
#include <boost/asio/this_coro.hpp>
#include <boost/asio/use_awaitable.hpp>
#include <boost/system/system_error.hpp>

#include <atomic>
#include <cstddef>
#include <exception>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace llm {

void tool_registry::register_tool(tool schema, handler fn) {
  auto name = schema.name;
  tools_.insert_or_assign(std::move(name), entry{std::move(schema), std::move(fn)});
}

void tool_registry::register_sync(tool schema, sync_handler fn) {
  register_tool(std::move(schema), handler{std::move(fn)});
}

void tool_registry::register_async(tool schema, async_handler fn) {
  register_tool(std::move(schema), handler{std::move(fn)});
}

std::vector<tool> tool_registry::schemas() const {
  std::vector<tool> out;
  out.reserve(tools_.size());
  for (auto const& [_, e] : tools_) {
    out.push_back(e.schema);
  }
  return out;
}

task<message> tool_registry::dispatch(tool_call_part const& call) const {
  auto it = tools_.find(call.name);
  if (it == tools_.end()) {
    co_return msg::tool_result(call.id, call.name, json{{"error", "unknown tool: " + call.name}},
                               true);
  }
  auto args = call.parse_arguments();
  if (!args) {
    co_return msg::tool_result(call.id, call.name, json{{"error", args.error().message}}, true);
  }

  result<json> value = std::unexpected(error{error_kind::unknown, "empty handler"});
  auto const& fn = it->second.fn;
  if (auto const* sync_fn = std::get_if<sync_handler>(&fn)) {
    try {
      value = (*sync_fn)(*args);
    } catch (std::exception const& e) {
      value = std::unexpected(error{error_kind::unknown, e.what()});
    }
  } else if (auto const* async_fn = std::get_if<async_handler>(&fn)) {
    try {
      value = co_await (*async_fn)(*args);
    } catch (boost::system::system_error const& e) {
      // Cancellation of the calling coroutine is not a tool failure: let it propagate.
      if (e.code() == boost::asio::error::operation_aborted) {
        throw;
      }
      value = std::unexpected(error{error_kind::unknown, e.what()});
    } catch (std::exception const& e) {
      value = std::unexpected(error{error_kind::unknown, e.what()});
    }
  }

  if (!value) {
    co_return msg::tool_result(call.id, call.name, json{{"error", value.error().message}}, true);
  }
  co_return msg::tool_result(call.id, call.name, std::move(*value), false);
}

task<std::vector<message>> tool_registry::dispatch_all(
    std::span<tool_call_part const* const> calls) const {
  if (calls.empty()) {
    co_return std::vector<message>{};
  }
  if (calls.size() == 1U) {
    co_return std::vector<message>{co_await dispatch(*calls[0])};
  }

  auto ex = co_await boost::asio::this_coro::executor;
  // Shared by all tool coroutines, which may run concurrently on a multi-threaded io_context:
  // `remaining` is atomic, each child only touches its own slot, and the channel is the
  // thread-safe concurrent_channel.
  struct batch_state {
    std::vector<std::optional<message>> outputs;
    std::vector<std::exception_ptr> errors;
    std::atomic<std::size_t> remaining;
    boost::asio::experimental::concurrent_channel<void(boost::system::error_code)> done;

    batch_state(boost::asio::any_io_executor e, std::size_t n)
        : outputs(n), errors(n), remaining(n), done(std::move(e), 1U) {}
  };

  auto batch = std::make_shared<batch_state>(ex, calls.size());
  for (std::size_t i = 0; i < calls.size(); ++i) {
    tool_call_part call_copy = *calls[i];
    boost::asio::co_spawn(
        ex,
        [this, batch, i, call_copy = std::move(call_copy)]() -> task<void> {
          try {
            batch->outputs[i] = co_await dispatch(call_copy);
          } catch (...) {
            batch->errors[i] = std::current_exception();
          }
          // fetch_sub returns the previous value: exactly one child sees 1.
          if (batch->remaining.fetch_sub(1U) == 1U) {
            batch->done.close();
          }
        },
        boost::asio::detached);
  }

  // Wait until every tool coroutine has finished. If this coroutine is cancelled in the meantime
  // the receive is aborted, but the children still hold `this`: keep waiting until they have all
  // unwound, then report the cancellation instead of returning a partial result.
  // Every receive ends with an error: operation_aborted once the channel is closed, or
  // channel_cancelled when this coroutine's pending receive is cancelled. Only the counter tells
  // the two apart.
  bool interrupted = false;
  while (true) {
    co_await batch->done.async_receive(boost::asio::as_tuple(boost::asio::use_awaitable));
    if (batch->remaining.load() == 0U) {
      break;
    }
    interrupted = true;  // cancelled while children are still running: wait for them anyway
  }

  for (auto const& ep : batch->errors) {
    if (ep) {
      std::rethrow_exception(ep);
    }
  }
  if (interrupted) {
    throw boost::system::system_error{boost::asio::error::operation_aborted,
                                      "dispatch_all cancelled"};
  }

  std::vector<message> out;
  out.reserve(calls.size());
  for (auto& item : batch->outputs) {
    out.push_back(std::move(*item));
  }
  co_return out;
}

}  // namespace llm
