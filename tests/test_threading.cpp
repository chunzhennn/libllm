#include "local_server.hpp"
#include "test_framework.hpp"

#include <llm/llm.hpp>

#include <boost/asio/bind_cancellation_slot.hpp>
#include <boost/asio/co_spawn.hpp>
#include <boost/asio/detached.hpp>
#include <boost/asio/executor_work_guard.hpp>
#include <boost/asio/io_context.hpp>
#include <boost/asio/steady_timer.hpp>
#include <boost/asio/use_awaitable.hpp>
#include <boost/system/system_error.hpp>

#include <atomic>
#include <chrono>
#include <exception>
#include <memory>
#include <thread>
#include <vector>

namespace {

// Serves `ctx` on `threads` worker threads until `pred` holds, then stops it. A regression that
// leaves coroutines stuck forever shows up as a failed CHECK, not as a hanging test binary.
template <class Pred>
bool serve_until(boost::asio::io_context& ctx, int threads, Pred pred, std::chrono::seconds limit) {
  auto work = boost::asio::make_work_guard(ctx);
  std::vector<std::thread> pool;
  for (int i = 0; i < threads; ++i) {
    pool.emplace_back([&] { ctx.run(); });
  }
  auto deadline = std::chrono::steady_clock::now() + limit;
  while (!pred() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds{2});
  }
  bool ok = pred();
  ctx.stop();  // releases every run() call even if some coroutine never completes
  work.reset();
  for (auto& t : pool) {
    t.join();
  }
  return ok;
}

llm::task<llm::result<llm::json>> slow_add(llm::json const& args) {
  boost::asio::steady_timer timer(co_await boost::asio::this_coro::executor);
  timer.expires_after(std::chrono::milliseconds{2});
  co_await timer.async_wait(boost::asio::use_awaitable);
  co_return llm::json{{"sum", args.value("a", 0) + args.value("b", 0)}};
}

}  // namespace

TEST(threading_dispatch_all_on_multi_thread_io_context) {
  auto registry = std::make_shared<llm::tool_registry>();
  registry->register_async(llm::tool{.name = "slow_add"}, slow_add);
  std::vector<llm::tool_call_part> calls(24);
  for (auto& c : calls) {
    c = llm::tool_call_part{.id = "1", .name = "slow_add", .arguments_json = R"({"a":1,"b":2})"};
  }
  // An unknown tool finishes without ever suspending, so its coroutine may close the completion
  // channel while the caller is still entering async_receive().
  calls[3].name = "missing_tool";
  std::vector<llm::tool_call_part const*> ptrs;
  for (auto const& c : calls) {
    ptrs.push_back(&c);
  }

  constexpr int kRounds = 150;
  std::atomic<int> finished = 0;
  std::atomic<int> wrong_size = 0;
  boost::asio::io_context ctx;
  for (int round = 0; round < kRounds; ++round) {
    boost::asio::co_spawn(
        ctx,
        [&]() -> llm::task<void> {
          auto msgs = co_await registry->dispatch_all(ptrs);
          if (msgs.size() != calls.size()) {
            ++wrong_size;
          }
          ++finished;
        },
        boost::asio::detached);
  }
  CHECK(serve_until(ctx, 4, [&] { return finished.load() == kRounds; }, std::chrono::seconds{30}));
  CHECK_EQ(wrong_size.load(), 0);
}

TEST(threading_dispatch_all_propagates_cancellation) {
  auto registry = std::make_shared<llm::tool_registry>();
  registry->register_async(
      llm::tool{.name = "wait"}, [](llm::json const&) -> llm::task<llm::result<llm::json>> {
        boost::asio::steady_timer timer(co_await boost::asio::this_coro::executor);
        timer.expires_after(std::chrono::seconds{30});
        co_await timer.async_wait(boost::asio::use_awaitable);
        co_return llm::json{{"ok", true}};
      });
  std::vector<llm::tool_call_part> calls(3);
  for (auto& c : calls) {
    c = llm::tool_call_part{.id = "1", .name = "wait", .arguments_json = "{}"};
  }
  std::vector<llm::tool_call_part const*> ptrs;
  for (auto const& c : calls) {
    ptrs.push_back(&c);
  }

  boost::asio::io_context ctx;
  boost::asio::cancellation_signal cancel;
  bool returned_normally = false;
  bool cancelled = false;
  bool other_failure = false;
  boost::asio::co_spawn(
      ctx,
      [&]() -> llm::task<void> {
        try {
          auto msgs = co_await registry->dispatch_all(ptrs);
          (void)msgs;
          returned_normally = true;
        } catch (boost::system::system_error const& e) {
          cancelled = e.code() == boost::asio::error::operation_aborted;
        } catch (...) {
          other_failure = true;
        }
      },
      boost::asio::bind_cancellation_slot(cancel.slot(), [](std::exception_ptr) {}));
  boost::asio::co_spawn(
      ctx,
      [&]() -> llm::task<void> {
        boost::asio::steady_timer timer(co_await boost::asio::this_coro::executor);
        timer.expires_after(std::chrono::milliseconds{20});
        co_await timer.async_wait(boost::asio::use_awaitable);
        cancel.emit(boost::asio::cancellation_type::terminal);
      },
      boost::asio::detached);
  ctx.run();

  // Cancellation must reach the caller instead of turning into three "tool error" results.
  CHECK(!returned_normally);
  CHECK(cancelled);
  CHECK(!other_failure);
}

TEST(threading_streams_on_multi_thread_io_context) {
  test::local_server server(test::server_mode::sse_keep_alive);
  llm::client_options opts;
  opts.retry.max_retries = 0;
  llm::endpoint ep = llm::endpoint::openai_compatible(
      "http://127.0.0.1:" + std::to_string(server.port) + "/v1", "k");
  llm::client client(ep, opts);

  constexpr int kTasks = 64;
  std::atomic<int> finished = 0;
  std::atomic<int> bad = 0;
  boost::asio::io_context ctx;
  for (int i = 0; i < kTasks; ++i) {
    // No strand: producer and consumer coroutines of each stream may run on different threads.
    bool native = (i % 2) == 0;
    boost::asio::co_spawn(
        ctx,
        [&, native]() -> llm::task<void> {
          for (int k = 0; k < 4; ++k) {
            llm::generate_request req;
            req.model = "m";
            req.messages = {llm::msg::user("hi")};
            std::string text;
            if (native) {
              llm::proto::openai_chat::request nreq;
              nreq.model = "m";
              nreq.messages.push_back(llm::proto::openai_chat::chat_message{
                  .role = llm::role::user, .content = std::string{"hi"}});
              auto r = co_await client.openai_chat(ep).create_stream(
                  std::move(nreq), [&](llm::proto::openai_chat::chunk const& ck) {
                    for (auto const& ch : ck.choices) {
                      if (ch.content) {
                        text += *ch.content;
                      }
                    }
                  });
              if (!r || r->choices.empty() || text != "hello") {
                ++bad;
              }
            } else {
              auto r = co_await client.stream(std::move(req), [&](llm::stream_event const& ev) {
                if (auto const* t = std::get_if<llm::stream_events::text_delta>(&ev)) {
                  text += t->delta;
                }
              });
              if (!r || r->text() != "hello" || text != "hello") {
                ++bad;
              }
            }
          }
          ++finished;
        },
        boost::asio::detached);
  }
  CHECK(serve_until(ctx, 4, [&] { return finished.load() == kTasks; }, std::chrono::seconds{60}));
  CHECK_EQ(bad.load(), 0);
}
