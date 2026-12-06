#include "local_server.hpp"
#include "test_framework.hpp"

#include <llm/llm.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <boost/asio/co_spawn.hpp>
#include <boost/asio/detached.hpp>
#include <boost/asio/io_context.hpp>
#include <boost/asio/steady_timer.hpp>
#include <boost/asio/use_awaitable.hpp>

#include <atomic>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

llm::http_request make_req(int port, std::string method = "POST") {
  llm::http_request r;
  r.method = std::move(method);
  r.url = "http://127.0.0.1:" + std::to_string(port) + "/v1/test";
  if (r.method == "POST") {
    r.body = "{}";
  }
  r.max_response_bytes = 2U * 1024U * 1024U;
  return r;
}

using server_mode = test::server_mode;

}  // namespace

TEST(transport_keep_alive_and_large_body) {
  // 1) Keep-Alive reuse across 80 sequential POST + GET requests (> max_total_idle = 64!)
  test::local_server server(server_mode::keep_alive_ok);
  auto transport = llm::make_beast_transport();
  int answered = 0;
  llm::sync_wait([&]() -> llm::task<void> {
    for (int i = 0; i < 80; ++i) {
      auto r = co_await transport->execute(make_req(server.port, (i % 2 == 0) ? "POST" : "GET"));
      if (r && r->body == "ok") {
        ++answered;
      }
    }
  }());
  CHECK_EQ(answered, 80);              // every request was answered...
  CHECK_EQ(server.accepts.load(), 1);  // ...over one connection that stayed pooled throughout

  // 2) > 64 KiB buffer_body handling
  test::local_server big(server_mode::large_body);
  auto big_res = llm::sync_wait(transport->execute(make_req(big.port)));
  CHECK(big_res.has_value());
  if (big_res) {
    CHECK_EQ(big_res->body.size(), std::size_t{100000});
  }

#ifdef TEST_HAS_ZLIB
  // 3) Compressed response decompression
  test::local_server gz(server_mode::deflate_ok);
  auto gz_res = llm::sync_wait(transport->execute(make_req(gz.port)));
  CHECK(gz_res.has_value());
  if (gz_res) {
    CHECK_EQ(gz_res->body, "ok");
  }
#endif
}

TEST(transport_dirty_reconnect_cancel_zipbomb_proxy) {
  // 1) Dirty idle connection transparent reconnect
  test::local_server dirty_srv(server_mode::close_after_first);
  auto transport = llm::make_beast_transport();
  llm::sync_wait([&]() -> llm::task<void> {
    auto r1 = co_await transport->execute(make_req(dirty_srv.port));
    CHECK(r1.has_value());
    // Wait briefly so server's FIN arrives on the pooled idle socket
    boost::asio::steady_timer timer(co_await boost::asio::this_coro::executor);
    timer.expires_after(std::chrono::milliseconds{25});
    co_await timer.async_wait(boost::asio::use_awaitable);

    auto r2 = co_await transport->execute(make_req(dirty_srv.port));
    CHECK(r2.has_value());
    if (r2) {
      CHECK_EQ(r2->body, "ok");
    }
  }());
  CHECK_EQ(dirty_srv.accepts.load(), 2);

#ifdef TEST_HAS_ZLIB
  // 2) Zip Bomb exceeding max_response_bytes rejected with error_kind::protocol
  test::local_server bomb_srv(server_mode::zip_bomb);
  auto bomb_req = make_req(bomb_srv.port);
  bomb_req.max_response_bytes = 32U * 1024U;  // Compressed is < 1 KiB, decompressed is 256 KiB!
  auto bomb_res = llm::sync_wait(transport->execute(std::move(bomb_req)));
  CHECK(!bomb_res.has_value());
  CHECK(bomb_res.error().kind == llm::error_kind::protocol);
#endif

  // 2b) Uncompressed oversize body: the limit is hit while parsing Content-Length in the header.
  // That must still be reported as a non-retryable protocol error, not as a transport failure.
  test::local_server plain_srv(test::server_mode::oversized_plain);
  auto plain_tp = llm::make_beast_transport();
  auto plain_req = make_req(plain_srv.port);
  plain_req.max_response_bytes = 32U * 1024U;
  auto plain_res = llm::sync_wait(plain_tp->execute(std::move(plain_req)));
  CHECK(!plain_res.has_value());
  CHECK(plain_res.error().kind == llm::error_kind::protocol);

  // 3) stream.cancel() immediately interrupts blocked network read (< 500ms vs 120s idle timeout)
  test::local_server slow_srv(server_mode::slow_sse);
  llm::client_options opts;
  opts.retry.max_retries = 0;
  opts.timeouts.stream_idle = std::chrono::seconds{30};
  auto ep = llm::endpoint::openai_compatible(
      "http://127.0.0.1:" + std::to_string(slow_srv.port) + "/v1", "k");
  llm::client client(ep, opts);

  auto t0 = std::chrono::steady_clock::now();
  llm::sync_wait([&]() -> llm::task<void> {
    llm::generate_request req;
    req.model = "m";
    req.messages = {llm::msg::user("hi")};
    auto sr = co_await client.stream(std::move(req));
    CHECK(sr.has_value());
    if (sr) {
      auto ev1 = co_await sr->next();  // message_start
      CHECK(ev1.has_value());
      auto ev2 = co_await sr->next();  // text_delta "hi"
      CHECK(ev2.has_value());
      // Server now stalls indefinitely; cancel stream from another timer coroutine!
      boost::asio::steady_timer cancel_timer(co_await boost::asio::this_coro::executor);
      cancel_timer.expires_after(std::chrono::milliseconds{30});
      boost::asio::co_spawn(
          co_await boost::asio::this_coro::executor,
          [&sr, &cancel_timer]() -> llm::task<void> {
            co_await cancel_timer.async_wait(boost::asio::use_awaitable);
            sr->cancel();
          },
          boost::asio::detached);

      auto ev3 = co_await sr->next();
      CHECK(!ev3.has_value());
      auto fin = co_await sr->finish();
      CHECK(!fin.has_value());
      CHECK(fin.error().kind == llm::error_kind::cancelled);
    }
  }());
  auto cancel_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
  CHECK(cancel_ms.count() < 1500);

  // 4) HTTP proxy forwarding + Proxy-Authorization header
  test::local_server proxy_srv(server_mode::http_proxy);
  llm::proxy_config pcfg;
  pcfg.use_environment = false;
  pcfg.http_proxy = "http://user:pass@127.0.0.1:" + std::to_string(proxy_srv.port);
  auto proxied_tp = llm::make_beast_transport({}, {}, pcfg);
  llm::http_request preq;
  preq.method = "POST";
  preq.url = "http://example.internal:8080/v1/chat/completions";
  preq.body = "{}";
  auto pres = llm::sync_wait(proxied_tp->execute(std::move(preq)));
  CHECK(pres.has_value());
  CHECK_EQ(proxy_srv.request_line(),
           "POST http://example.internal:8080/v1/chat/completions HTTP/1.1");
  CHECK_EQ(proxy_srv.proxy_auth(), "Basic dXNlcjpwYXNz");

  // 5) Reusing one io_context across sync_wait calls keeps the pooled connection alive
  test::local_server pooled(server_mode::keep_alive_ok);
  auto pooled_tp = llm::make_beast_transport();
  boost::asio::io_context sync_ctx;
  int pooled_ok = 0;
  for (int i = 0; i < 5; ++i) {
    if (llm::sync_wait(sync_ctx, pooled_tp->execute(make_req(pooled.port)))) {
      ++pooled_ok;
    }
  }
  CHECK_EQ(pooled_ok, 5);
  CHECK_EQ(pooled.accepts.load(), 1);
}
