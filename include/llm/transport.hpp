#pragma once
#include <chrono>
#include <cstddef>
#include <functional>
#include <llm/async.hpp>
#include <llm/error.hpp>
#include <llm/policy.hpp>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
namespace llm {
struct http_header {
  std::string name;
  std::string value;
};
struct http_query_param {
  std::string name;
  std::string value;
};
struct http_request {
  std::string method = "POST";
  std::string url;
  std::vector<http_header> headers;
  std::string body;
  timeout_policy timeouts;
  std::size_t max_response_bytes = 64U * 1024U * 1024U;
  bool expect_stream = false;
  bool accept_gzip = true;
};
struct http_response_head {
  int status = 0;
  std::string reason;
  std::vector<http_header> headers;
  [[nodiscard]] std::string_view header(std::string_view name) const noexcept;
};
struct http_response {
  http_response_head head;
  std::string body;
  [[nodiscard]] int status() const noexcept { return head.status; }
  [[nodiscard]] std::string_view header(std::string_view name) const noexcept {
    return head.header(name);
  }
};
using http_stream_sink = std::move_only_function<task<bool>(std::string_view chunk)>;
struct pool_config {
  bool keep_alive = true;
  std::size_t max_idle_per_host = 8;
  std::size_t max_total_idle = 64;
  std::chrono::seconds idle_ttl{60};
};
struct tls_config {
  bool verify_peer = true;
  std::string ca_cert_file;
  std::string ca_cert_dir;
};
struct proxy_config {
  bool use_environment = true;
  std::string https_proxy;
  std::string http_proxy;
  std::string no_proxy;
};
class http_transport {
 public:
  virtual ~http_transport() = default;
  [[nodiscard]] virtual task<result<http_response>> execute(http_request request) = 0;
  [[nodiscard]] virtual task<result<http_response>> execute_stream(
      http_request request, std::move_only_function<void(http_response_head const&)> on_head,
      http_stream_sink on_chunk) = 0;
};
[[nodiscard]] std::shared_ptr<http_transport> make_beast_transport(pool_config pool = {},
                                                                   tls_config tls = {},
                                                                   proxy_config proxy = {});
}  // namespace llm
