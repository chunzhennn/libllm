#pragma once
#include <chrono>
#include <cstdint>
#include <llm/error.hpp>
#include <optional>
#include <string>
namespace llm {
enum class protocol_kind;
/// All limits are per HTTP attempt, except `total`: when set it is the budget of the whole request,
/// so retries and their backoff draw from the same allowance.
struct timeout_policy {
  std::chrono::milliseconds connect{15'000};
  std::chrono::milliseconds first_byte{120'000};
  std::chrono::milliseconds stream_idle{120'000};
  std::optional<std::chrono::milliseconds> total;
};
struct retry_policy {
  int max_retries = 2;
  std::chrono::milliseconds initial_delay{250};
  std::chrono::milliseconds max_delay{8'000};
  std::chrono::milliseconds max_retry_after{60'000};
  double backoff_multiplier = 2.0;
  bool jitter = true;
};
struct observe_request_info {
  protocol_kind protocol;
  std::string model;
  std::string url_redacted;
  bool streaming = false;
  int attempt = 0;
};
struct observe_response_info {
  protocol_kind protocol;
  std::string model;
  int http_status = 0;
  std::string request_id;
  std::chrono::milliseconds elapsed{0};
  std::optional<std::chrono::milliseconds> ttft;
  std::optional<error> err;
};
class observer {
 public:
  virtual ~observer() = default;
  virtual void on_request_start(observe_request_info const&) {}
  virtual void on_attempt_start(observe_request_info const&) {}
  virtual void on_attempt_end(observe_response_info const&) {}
  virtual void on_request_end(observe_response_info const&) {}
};
}  // namespace llm
