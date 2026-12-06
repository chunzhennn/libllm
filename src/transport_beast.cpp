#include <llm/transport.hpp>

#include "detail/base64.hpp"
#include "detail/connection_pool.hpp"
#include "detail/url.hpp"
#include "detail/zlib_codec.hpp"

#include <openssl/ssl.h>
#include <sys/socket.h>
#include <boost/asio/as_tuple.hpp>
#include <boost/asio/connect.hpp>
#include <boost/asio/experimental/awaitable_operators.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/ssl.hpp>
#include <boost/asio/steady_timer.hpp>
#include <boost/asio/this_coro.hpp>
#include <boost/asio/use_awaitable.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/ssl.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llm {
namespace {

namespace asio = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;
namespace ssl = asio::ssl;
using tcp = asio::ip::tcp;

error map_ec(boost::system::error_code ec, asio::cancellation_state const& cs) {
  if (cs.cancelled() != asio::cancellation_type::none) {
    return error{error_kind::cancelled, "operation cancelled"};
  }
  if (ec == beast::error::timeout || ec == asio::error::timed_out) {
    return error{error_kind::timeout, ec.message()};
  }
  if (ec == asio::error::operation_aborted) {
    return error{error_kind::cancelled, "operation cancelled"};
  }
  if (ec == asio::error::host_not_found || ec == asio::error::host_not_found_try_again ||
      ec == asio::error::no_recovery || ec == asio::error::service_not_found) {
    return error{error_kind::dns, ec.message()};
  }
  if (ec == asio::error::connection_refused || ec == asio::error::connection_aborted ||
      ec == asio::error::network_unreachable || ec == asio::error::host_unreachable) {
    return error{error_kind::connect, ec.message()};
  }
  if (ec.category() == asio::error::get_ssl_category() ||
      ec.category() == ssl::error::get_stream_category()) {
    return error{error_kind::tls, ec.message()};
  }
  return error{error_kind::transport, ec.message()};
}

struct deadline_tracker {
  std::optional<std::chrono::steady_clock::time_point> hard_deadline;

  explicit deadline_tracker(timeout_policy const& tp) {
    if (tp.total.has_value()) {
      hard_deadline = std::chrono::steady_clock::now() + *tp.total;
    }
  }

  [[nodiscard]] result<std::chrono::milliseconds> remaining_for(
      std::chrono::milliseconds phase) const {
    if (!hard_deadline.has_value()) {
      return phase;
    }
    auto now = std::chrono::steady_clock::now();
    if (now >= *hard_deadline) {
      return std::unexpected(error{error_kind::timeout, "request total timeout exceeded"});
    }
    auto left = std::chrono::duration_cast<std::chrono::milliseconds>(*hard_deadline - now);
    return std::min(phase, std::max(std::chrono::milliseconds{1}, left));
  }
};

std::string get_env_str(char const* upper, char const* lower) {
  if (char const* v = std::getenv(upper); v != nullptr && *v != '\0') {
    return std::string{v};
  }
  if (char const* v = std::getenv(lower); v != nullptr && *v != '\0') {
    return std::string{v};
  }
  return {};
}

bool host_matches_no_proxy(std::string_view host, std::string_view no_proxy_list) {
  std::size_t pos = 0;
  while (pos <= no_proxy_list.size()) {
    auto comma = no_proxy_list.find(',', pos);
    auto token = no_proxy_list.substr(
        pos, comma == std::string_view::npos ? std::string_view::npos : comma - pos);
    while (!token.empty() && std::isspace(static_cast<unsigned char>(token.front()))) {
      token.remove_prefix(1U);
    }
    while (!token.empty() && std::isspace(static_cast<unsigned char>(token.back()))) {
      token.remove_suffix(1U);
    }
    if (auto colon = token.rfind(':');
        colon != std::string_view::npos && token.find(':') == colon) {
      token = token.substr(0U, colon);
    }
    if (!token.empty()) {
      if (token == "*") {
        return true;
      }
      if (detail::iequals_ascii(host, token)) {
        return true;
      }
      std::string_view suffix = token.starts_with('.') ? token.substr(1U) : token;
      if (host.size() > suffix.size() && host[host.size() - suffix.size() - 1U] == '.' &&
          detail::iequals_ascii(host.substr(host.size() - suffix.size()), suffix)) {
        return true;
      }
    }
    if (comma == std::string_view::npos) {
      break;
    }
    pos = comma + 1U;
  }
  return false;
}

std::optional<std::string> select_proxy_url(detail::parsed_url const& target,
                                            proxy_config const& cfg) {
  std::string no_proxy = cfg.no_proxy;
  if (no_proxy.empty() && cfg.use_environment) {
    no_proxy = get_env_str("NO_PROXY", "no_proxy");
  }
  if (!no_proxy.empty() && host_matches_no_proxy(target.host, no_proxy)) {
    return std::nullopt;
  }
  std::string chosen = target.tls ? cfg.https_proxy : cfg.http_proxy;
  if (chosen.empty() && cfg.use_environment) {
    chosen = target.tls ? get_env_str("HTTPS_PROXY", "https_proxy")
                        : get_env_str("HTTP_PROXY", "http_proxy");
  }
  if (chosen.empty()) {
    return std::nullopt;
  }
  return chosen;
}

result<http::request<http::string_body>> make_wire_request(detail::parsed_url const& url,
                                                           http_request const& req,
                                                           bool absolute_target_for_http_proxy,
                                                           std::string_view proxy_basic_auth) {
  http::request<http::string_body> out;
  out.method_string(req.method);
  out.target(absolute_target_for_http_proxy ? (url.origin() + url.target()) : url.target());
  out.version(11);
  out.set(http::field::host, url.host_header());
  out.set(http::field::user_agent, "libllm/0.2.0");
  out.set(http::field::accept, req.expect_stream ? "text/event-stream" : "application/json");
  // Only ask for compression when the response can be decoded again.
  bool gzip_supported = false;
#if LLM_HAS_ZLIB
  gzip_supported = true;
#endif
  if (gzip_supported && req.accept_gzip && !req.expect_stream) {
    out.set(http::field::accept_encoding, "gzip, deflate");
  } else {
    out.set(http::field::accept_encoding, "identity");
  }
  if (!req.body.empty()) {
    out.set(http::field::content_type, "application/json; charset=utf-8");
  }
  if (absolute_target_for_http_proxy && !proxy_basic_auth.empty()) {
    out.set(http::field::proxy_authorization, "Basic " + detail::base64_encode(proxy_basic_auth));
  }

  for (auto const& h : req.headers) {
    if (!detail::is_valid_header_name(h.name) || !detail::is_valid_header_value(h.value)) {
      return std::unexpected(error{error_kind::invalid_request, "invalid HTTP header"});
    }
    out.set(h.name, h.value);
  }
  out.body() = req.body;
  out.prepare_payload();
  return out;
}

bool tcp_socket_alive(tcp::socket const& sock) noexcept {
  if (!sock.is_open()) {
    return false;
  }
  int fd = const_cast<tcp::socket&>(sock).native_handle();
  char probe = 0;
  ssize_t n = ::recv(fd, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
  if (n == 0) {
    return false;  // Peer cleanly closed connection (FIN)
  }
  if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
    return false;
  }
  return true;
}

struct perform_outcome {
  result<http_response> response;
  bool header_received = false;
  bool keep_alive_ok = false;
};

class active_connection : public detail::pooled_connection {
 public:
  virtual task<perform_outcome> perform(
      detail::parsed_url const& url, http_request const& req, bool absolute_target_for_http_proxy,
      std::string_view proxy_basic_auth, deadline_tracker const& deadline,
      std::move_only_function<void(http_response_head const&)>& on_head,
      http_stream_sink& on_chunk) = 0;
};

template <class Stream>
class beast_connection final : public active_connection {
 public:
  explicit beast_connection(Stream stream) : stream_(std::move(stream)) {}

  [[nodiscard]] bool is_usable() const noexcept override {
    return usable_ && tcp_socket_alive(beast::get_lowest_layer(stream_).socket());
  }

  void close() noexcept override {
    usable_ = false;
    boost::system::error_code ec;
    auto& sock = beast::get_lowest_layer(stream_).socket();
    if (sock.is_open()) {
      sock.shutdown(tcp::socket::shutdown_both, ec);
      sock.close(ec);
    }
  }

  task<perform_outcome> perform(detail::parsed_url const& url, http_request const& req,
                                bool absolute_target_for_http_proxy,
                                std::string_view proxy_basic_auth, deadline_tracker const& deadline,
                                std::move_only_function<void(http_response_head const&)>& on_head,
                                http_stream_sink& on_chunk) override {
    auto cs = co_await asio::this_coro::cancellation_state;

    auto wire = make_wire_request(url, req, absolute_target_for_http_proxy, proxy_basic_auth);
    if (!wire) {
      usable_ = false;
      co_return perform_outcome{std::unexpected(wire.error()), false, false};
    }

    auto write_to = deadline.remaining_for(req.timeouts.first_byte);
    if (!write_to) {
      close();
      co_return perform_outcome{std::unexpected(write_to.error()), false, false};
    }
    arm(*write_to);
    auto [wec, wn] =
        co_await http::async_write(stream_, *wire, asio::as_tuple(asio::use_awaitable));
    (void)wn;
    if (wec) {
      close();
      co_return perform_outcome{std::unexpected(map_ec(wec, cs)), false, false};
    }

    beast::flat_buffer buffer;
    http::response_parser<http::buffer_body> parser;
    if (req.expect_stream) {
      parser.body_limit((std::numeric_limits<std::uint64_t>::max)());
    } else {
      parser.body_limit(static_cast<std::uint64_t>(req.max_response_bytes));
    }

    auto head_to = deadline.remaining_for(req.timeouts.first_byte);
    if (!head_to) {
      close();
      co_return perform_outcome{std::unexpected(head_to.error()), false, false};
    }
    arm(*head_to);
    auto [hec, hn] = co_await http::async_read_header(stream_, buffer, parser,
                                                      asio::as_tuple(asio::use_awaitable));
    (void)hn;
    if (hec == http::error::body_limit) {
      // Beast checks Content-Length against the body limit while parsing the header.
      close();
      co_return perform_outcome{
          std::unexpected(error{error_kind::protocol, "response body exceeds max_response_bytes"}),
          false, false};
    }
    if (hec) {
      close();
      co_return perform_outcome{std::unexpected(map_ec(hec, cs)), false, false};
    }

    http_response out;
    out.head.status = static_cast<int>(parser.get().result_int());
    out.head.reason = std::string{parser.get().reason()};
    for (auto const& f : parser.get().base()) {
      out.head.headers.push_back({std::string{f.name_string()}, std::string{f.value()}});
    }
    if (on_head) {
      on_head(out.head);
    }

    std::string encoding{out.head.header("content-encoding")};
    bool event_stream =
        out.head.header("content-type").find("text/event-stream") != std::string_view::npos;
    bool stream_now = req.expect_stream && out.head.status >= 200 && out.head.status < 300 &&
                      event_stream && static_cast<bool>(on_chunk);

    std::array<char, 16U * 1024U> chunk{};
    while (!parser.is_done()) {
      parser.get().body().data = chunk.data();
      parser.get().body().size = chunk.size();

      auto chunk_to = deadline.remaining_for(req.timeouts.stream_idle);
      if (!chunk_to) {
        close();
        co_return perform_outcome{std::unexpected(chunk_to.error()), true, false};
      }
      arm(*chunk_to);

      auto [ec, n] = co_await http::async_read_some(stream_, buffer, parser,
                                                    asio::as_tuple(asio::use_awaitable));
      (void)n;
      std::size_t used = chunk.size() - parser.get().body().size;
      if (used > 0U) {
        std::string_view bytes{chunk.data(), used};
        if (stream_now) {
          bool keep_going = co_await on_chunk(bytes);
          if (!keep_going) {
            close();
            co_return perform_outcome{
                std::unexpected(error{error_kind::cancelled, "stream stopped by consumer"}), true,
                false};
          }
        } else {
          if (out.body.size() + used > req.max_response_bytes) {
            close();
            co_return perform_outcome{
                std::unexpected(
                    error{error_kind::protocol, "response body exceeds max_response_bytes"}),
                true, false};
          }
          out.body.append(bytes);
        }
      }

      if (ec == http::error::need_buffer) {
        ec = {};
      }
      if (ec == http::error::body_limit) {
        close();
        co_return perform_outcome{
            std::unexpected(
                error{error_kind::protocol, "response body exceeds max_response_bytes"}),
            true, false};
      }
      if (ec) {
        close();
        co_return perform_outcome{std::unexpected(map_ec(ec, cs)), true, false};
      }
    }

    beast::get_lowest_layer(stream_).expires_never();

    if (!stream_now && !encoding.empty()) {
      auto decoded = detail::decompress(out.body, encoding, req.max_response_bytes);
      if (!decoded) {
        close();
        co_return perform_outcome{std::unexpected(decoded.error()), true, false};
      }
      out.body = std::move(*decoded);
    }

    bool can_keep_alive = parser.is_done() && parser.keep_alive() &&
                          !detail::iequals_ascii(out.head.header("connection"), "close") &&
                          buffer.size() == 0U &&
                          beast::get_lowest_layer(stream_).socket().is_open();
    usable_ = can_keep_alive;
    co_return perform_outcome{std::move(out), true, can_keep_alive};
  }

 private:
  void arm(std::chrono::milliseconds timeout) {
    beast::get_lowest_layer(stream_).expires_after(timeout);
  }

  Stream stream_;
  bool usable_ = true;
};

class beast_transport final : public http_transport {
 public:
  beast_transport(pool_config pool_cfg, tls_config tls_cfg, proxy_config proxy_cfg)
      : pool_(std::make_shared<detail::connection_pool>(pool_cfg)),
        tls_(std::move(tls_cfg)),
        proxy_(std::move(proxy_cfg)),
        ssl_ctx_(ssl::context::tls_client) {
    if (!tls_.ca_cert_file.empty()) {
      ssl_ctx_.load_verify_file(tls_.ca_cert_file);
    } else {
      ssl_ctx_.set_default_verify_paths();
    }
    if (!tls_.ca_cert_dir.empty()) {
      ssl_ctx_.add_verify_path(tls_.ca_cert_dir);
    }
    ssl_ctx_.set_verify_mode(tls_.verify_peer ? ssl::verify_peer : ssl::verify_none);
    SSL_CTX_set_min_proto_version(ssl_ctx_.native_handle(), TLS1_2_VERSION);
  }

  task<result<http_response>> execute(http_request request) override {
    std::move_only_function<void(http_response_head const&)> head;
    http_stream_sink sink;
    co_return co_await execute_impl(std::move(request), std::move(head), std::move(sink));
  }

  task<result<http_response>> execute_stream(
      http_request request, std::move_only_function<void(http_response_head const&)> on_head,
      http_stream_sink on_chunk) override {
    co_return co_await execute_impl(std::move(request), std::move(on_head), std::move(on_chunk));
  }

 private:
  task<result<tcp::resolver::results_type>> resolve_with_timeout(
      std::string const& host, std::string const& port, std::chrono::milliseconds timeout) {
    using namespace asio::experimental::awaitable_operators;
    auto ex = co_await asio::this_coro::executor;
    auto cs = co_await asio::this_coro::cancellation_state;

    tcp::resolver resolver(ex);
    asio::steady_timer timer(ex, timeout);

    auto raced =
        co_await (resolver.async_resolve(host, port, asio::as_tuple(asio::use_awaitable)) ||
                  timer.async_wait(asio::as_tuple(asio::use_awaitable)));
    if (raced.index() == 1U) {
      if (cs.cancelled() != asio::cancellation_type::none) {
        co_return std::unexpected(error{error_kind::cancelled, "DNS resolution cancelled"});
      }
      co_return std::unexpected(error{error_kind::timeout, "DNS resolution timed out"});
    }
    auto [ec, endpoints] = std::get<0>(std::move(raced));
    if (ec) {
      co_return std::unexpected(map_ec(ec, cs));
    }
    co_return endpoints;
  }

  task<result<void>> perform_proxy_connect(beast::tcp_stream& tcp_layer,
                                           detail::parsed_url const& target,
                                           detail::parsed_url const& proxy_url,
                                           deadline_tracker const& deadline,
                                           std::chrono::milliseconds connect_timeout) {
    auto cs = co_await asio::this_coro::cancellation_state;
    std::string authority = target.host.find(':') != std::string::npos
                                ? ("[" + target.host + "]:" + target.port)
                                : (target.host + ":" + target.port);

    http::request<http::empty_body> connect_req{http::verb::connect, authority, 11};
    connect_req.set(http::field::host, authority);
    connect_req.set(http::field::user_agent, "libllm/0.2.0");
    if (!proxy_url.userinfo.empty()) {
      connect_req.set(http::field::proxy_authorization,
                      "Basic " + detail::base64_encode(proxy_url.userinfo));
    }

    auto to = deadline.remaining_for(connect_timeout);
    if (!to) {
      co_return std::unexpected(to.error());
    }
    tcp_layer.expires_after(*to);
    auto [wec, wn] =
        co_await http::async_write(tcp_layer, connect_req, asio::as_tuple(asio::use_awaitable));
    (void)wn;
    if (wec) {
      co_return std::unexpected(map_ec(wec, cs));
    }

    beast::flat_buffer buf;
    http::response_parser<http::empty_body> parser;
    parser.skip(true);
    to = deadline.remaining_for(connect_timeout);
    if (!to) {
      co_return std::unexpected(to.error());
    }
    tcp_layer.expires_after(*to);
    auto [rec, rn] = co_await http::async_read_header(tcp_layer, buf, parser,
                                                      asio::as_tuple(asio::use_awaitable));
    (void)rn;
    if (rec) {
      co_return std::unexpected(map_ec(rec, cs));
    }
    if (parser.get().result_int() < 200 || parser.get().result_int() >= 300) {
      co_return std::unexpected(
          error{error_kind::connect,
                "proxy CONNECT failed with HTTP " + std::to_string(parser.get().result_int())});
    }
    co_return result<void>{};
  }

  task<result<std::shared_ptr<active_connection>>> make_connection(
      detail::parsed_url const& target, std::optional<detail::parsed_url> const& proxy_url,
      deadline_tracker const& deadline, std::chrono::milliseconds connect_timeout) {
    auto ex = co_await asio::this_coro::executor;
    auto cs = co_await asio::this_coro::cancellation_state;

    std::string const& dial_host = proxy_url ? proxy_url->host : target.host;
    std::string const& dial_port = proxy_url ? proxy_url->port : target.port;

    auto resolve_to = deadline.remaining_for(connect_timeout);
    if (!resolve_to) {
      co_return std::unexpected(resolve_to.error());
    }
    auto endpoints = co_await resolve_with_timeout(dial_host, dial_port, *resolve_to);
    if (!endpoints) {
      co_return std::unexpected(endpoints.error());
    }

    if (target.tls) {
      beast::ssl_stream<beast::tcp_stream> stream(ex, ssl_ctx_);
      auto conn_to = deadline.remaining_for(connect_timeout);
      if (!conn_to) {
        co_return std::unexpected(conn_to.error());
      }
      beast::get_lowest_layer(stream).expires_after(*conn_to);
      auto [cec, ep] = co_await beast::get_lowest_layer(stream).async_connect(
          *endpoints, asio::as_tuple(asio::use_awaitable));
      (void)ep;
      if (cec) {
        co_return std::unexpected(map_ec(cec, cs));
      }

      if (proxy_url) {
        auto tunneled = co_await perform_proxy_connect(beast::get_lowest_layer(stream), target,
                                                       *proxy_url, deadline, connect_timeout);
        if (!tunneled) {
          co_return std::unexpected(tunneled.error());
        }
      }

      if (tls_.verify_peer) {
        stream.set_verify_callback(ssl::host_name_verification(target.host));
      }
      if (SSL_set_tlsext_host_name(stream.native_handle(), target.host.c_str()) != 1) {
        co_return std::unexpected(error{error_kind::tls, "failed to set TLS SNI"});
      }

      auto hs_to = deadline.remaining_for(connect_timeout);
      if (!hs_to) {
        co_return std::unexpected(hs_to.error());
      }
      beast::get_lowest_layer(stream).expires_after(*hs_to);
      auto [hec] = co_await stream.async_handshake(ssl::stream_base::client,
                                                   asio::as_tuple(asio::use_awaitable));
      if (hec) {
        co_return std::unexpected(map_ec(hec, cs));
      }
      co_return std::shared_ptr<active_connection>(
          std::make_shared<beast_connection<beast::ssl_stream<beast::tcp_stream>>>(
              std::move(stream)));
    }

    beast::tcp_stream stream(ex);
    auto conn_to = deadline.remaining_for(connect_timeout);
    if (!conn_to) {
      co_return std::unexpected(conn_to.error());
    }
    stream.expires_after(*conn_to);
    auto [cec, ep] = co_await stream.async_connect(*endpoints, asio::as_tuple(asio::use_awaitable));
    (void)ep;
    if (cec) {
      co_return std::unexpected(map_ec(cec, cs));
    }
    co_return std::shared_ptr<active_connection>(
        std::make_shared<beast_connection<beast::tcp_stream>>(std::move(stream)));
  }

  task<result<http_response>> execute_impl(
      http_request request, std::move_only_function<void(http_response_head const&)> on_head,
      http_stream_sink on_chunk) {
    auto parsed = detail::parse_url(request.url);
    if (!parsed) {
      co_return std::unexpected(parsed.error());
    }

    std::optional<detail::parsed_url> proxy_url;
    if (auto proxy_str = select_proxy_url(*parsed, proxy_)) {
      auto p = detail::parse_url(*proxy_str);
      if (!p) {
        co_return std::unexpected(p.error());
      }
      if (p->tls) {
        co_return std::unexpected(error{error_kind::invalid_config,
                                        "HTTPS proxy scheme not supported; use http:// proxy"});
      }
      proxy_url = std::move(*p);
    }

    auto ex = co_await asio::this_coro::executor;
    bool http_proxy_direct = proxy_url.has_value() && !parsed->tls;
    detail::pool_key key{
        .context = &ex.context(),
        .tls = parsed->tls,
        .host = http_proxy_direct ? proxy_url->host : parsed->host,
        .port = http_proxy_direct ? proxy_url->port : parsed->port,
        .proxy_origin = proxy_url ? proxy_url->origin() : std::string{},
    };

    deadline_tracker deadline{request.timeouts};

    for (int attempt = 0; attempt < 2; ++attempt) {
      auto borrowed = pool_->borrow(key);
      bool reused = static_cast<bool>(borrowed);
      std::shared_ptr<active_connection> conn =
          std::static_pointer_cast<active_connection>(std::move(borrowed));

      if (!conn) {
        auto made =
            co_await make_connection(*parsed, proxy_url, deadline, request.timeouts.connect);
        if (!made) {
          co_return std::unexpected(made.error());
        }
        conn = std::move(*made);
      }

      std::string_view proxy_auth = (http_proxy_direct && proxy_url)
                                        ? std::string_view{proxy_url->userinfo}
                                        : std::string_view{};
      auto outcome = co_await conn->perform(*parsed, request, http_proxy_direct, proxy_auth,
                                            deadline, on_head, on_chunk);

      if (!outcome.response) {
        conn->close();
        // Transparently reconnect once if a pooled idle connection died before receiving headers.
        if (reused && !outcome.header_received && attempt == 0 &&
            outcome.response.error().kind == error_kind::transport) {
          continue;
        }
        co_return std::unexpected(outcome.response.error());
      }

      if (outcome.keep_alive_ok) {
        pool_->give_back(key, std::move(conn));
      } else {
        conn->close();
      }
      co_return std::move(outcome.response);
    }

    co_return std::unexpected(error{error_kind::transport, "connection retry exhausted"});
  }

  std::shared_ptr<detail::connection_pool> pool_;
  tls_config tls_;
  proxy_config proxy_;
  ssl::context ssl_ctx_;
};

}  // namespace

std::string_view http_response_head::header(std::string_view name) const noexcept {
  for (auto const& h : headers) {
    if (detail::iequals_ascii(h.name, name)) {
      return h.value;
    }
  }
  return {};
}

std::shared_ptr<http_transport> make_beast_transport(pool_config pool, tls_config tls,
                                                     proxy_config proxy) {
  return std::make_shared<beast_transport>(pool, std::move(tls), std::move(proxy));
}

}  // namespace llm
