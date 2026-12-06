#include <llm/error.hpp>

namespace llm {

std::string_view to_string(error_kind kind) noexcept {
  switch (kind) {
    case error_kind::invalid_config:
      return "invalid_config";
    case error_kind::invalid_request:
      return "invalid_request";
    case error_kind::unsupported_feature:
      return "unsupported_feature";
    case error_kind::serialization:
      return "serialization";
    case error_kind::dns:
      return "dns";
    case error_kind::connect:
      return "connect";
    case error_kind::tls:
      return "tls";
    case error_kind::timeout:
      return "timeout";
    case error_kind::cancelled:
      return "cancelled";
    case error_kind::transport:
      return "transport";
    case error_kind::authentication:
      return "authentication";
    case error_kind::permission:
      return "permission";
    case error_kind::not_found:
      return "not_found";
    case error_kind::bad_request:
      return "bad_request";
    case error_kind::quota_exceeded:
      return "quota_exceeded";
    case error_kind::rate_limited:
      return "rate_limited";
    case error_kind::server:
      return "server";
    case error_kind::overloaded:
      return "overloaded";
    case error_kind::http_status:
      return "http_status";
    case error_kind::decode:
      return "decode";
    case error_kind::protocol:
      return "protocol";
    case error_kind::content_filtered:
      return "content_filtered";
    case error_kind::unknown:
      return "unknown";
  }
  return "unknown";
}

bool error::retryable() const noexcept {
  switch (kind) {
    case error_kind::dns:
    case error_kind::connect:
    case error_kind::timeout:
    case error_kind::transport:
    case error_kind::rate_limited:
    case error_kind::server:
    case error_kind::overloaded:
      return true;
    default:
      break;
  }
  return http_status == 408 || http_status == 409;
}

}  // namespace llm
