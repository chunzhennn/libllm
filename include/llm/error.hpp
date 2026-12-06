#pragma once
#include <chrono>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
namespace llm {
enum class error_kind {
  invalid_config,
  invalid_request,
  unsupported_feature,
  serialization,
  dns,
  connect,
  tls,
  timeout,
  cancelled,
  transport,
  authentication,
  permission,
  not_found,
  bad_request,
  quota_exceeded,
  rate_limited,
  server,
  overloaded,
  http_status,
  decode,
  protocol,
  content_filtered,
  unknown,
};
[[nodiscard]] std::string_view to_string(error_kind kind) noexcept;
struct error {
  error_kind kind = error_kind::unknown;
  std::string message;
  int http_status = 0;
  std::string vendor_code;
  std::string vendor_param;
  std::string request_id;
  std::string body_snippet;
  std::optional<std::chrono::milliseconds> retry_after;
  [[nodiscard]] bool retryable() const noexcept;
};
template <class T>
using result = std::expected<T, error>;
}  // namespace llm
