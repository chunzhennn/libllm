#include "fake_transport.hpp"

#include <boost/asio/as_tuple.hpp>
#include <boost/asio/steady_timer.hpp>
#include <boost/asio/this_coro.hpp>
#include <boost/asio/use_awaitable.hpp>

#include <utility>
namespace test {
void fake_transport::push_json(std::string body, int status) {
  llm::http_response_head head;
  head.status = status;
  head.reason = status == 200 ? "OK" : "Error";
  head.headers.push_back({"content-type", "application/json"});
  head.headers.push_back({"x-request-id", "fake-request"});
  responses.push_back({.head = std::move(head), .body = std::move(body)});
}
void fake_transport::push_stream(std::vector<std::string> chunks, int status, bool pace) {
  llm::http_response_head head;
  head.status = status;
  head.reason = status == 200 ? "OK" : "Error";
  head.headers.push_back({"content-type", "text/event-stream"});
  head.headers.push_back({"x-request-id", "fake-stream"});
  responses.push_back({.head = std::move(head), .chunks = std::move(chunks), .pace = pace});
}
void fake_transport::push_error(llm::error err, std::chrono::milliseconds delay) {
  responses.push_back({.transport_error = std::move(err), .delay = delay});
}
llm::task<llm::result<llm::http_response>> fake_transport::execute(llm::http_request request) {
  std::lock_guard lock(mutex_);
  requests.push_back(std::move(request));
  if (responses.empty())
    co_return std::unexpected(llm::error{llm::error_kind::transport, "no scripted response"});
  auto r = std::move(responses.front());
  responses.pop_front();
  if (r.delay.count() > 0) {
    boost::asio::steady_timer timer(co_await boost::asio::this_coro::executor);
    timer.expires_after(r.delay);
    co_await timer.async_wait(boost::asio::as_tuple(boost::asio::use_awaitable));
  }
  if (r.transport_error)
    co_return std::unexpected(std::move(*r.transport_error));
  llm::http_response out;
  out.head = std::move(r.head);
  out.body = std::move(r.body);
  co_return out;
}
llm::task<llm::result<llm::http_response>> fake_transport::execute_stream(
    llm::http_request request,
    std::move_only_function<void(llm::http_response_head const&)> on_head,
    llm::http_stream_sink on_chunk) {
  std::lock_guard lock(mutex_);
  requests.push_back(std::move(request));
  if (responses.empty())
    co_return std::unexpected(llm::error{llm::error_kind::transport, "no scripted response"});
  auto r = std::move(responses.front());
  responses.pop_front();
  if (r.transport_error)
    co_return std::unexpected(std::move(*r.transport_error));
  if (on_head)
    on_head(r.head);
  for (auto const& c : r.chunks) {
    if (r.pace) {
      co_await boost::asio::post(co_await boost::asio::this_coro::executor,
                                 boost::asio::as_tuple(boost::asio::use_awaitable));
    }
    if (on_chunk) {
      if (!co_await on_chunk(c))
        break;
    }
  }
  llm::http_response out;
  out.head = std::move(r.head);
  out.body = std::move(r.body);
  co_return out;
}
}  // namespace test
