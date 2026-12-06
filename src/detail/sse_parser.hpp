#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace llm::detail {

struct sse_event {
  std::string event;
  std::string data;
  std::string id;
  std::optional<std::chrono::milliseconds> retry;
};

class sse_parser {
 public:
  using callback = std::function<void(sse_event const&)>;

  explicit sse_parser(callback cb, std::size_t max_event_bytes = 16U * 1024U * 1024U);

  void feed(std::string_view bytes);
  void finish();

  [[nodiscard]] bool failed() const noexcept { return failed_; }
  [[nodiscard]] std::string const& error_message() const noexcept { return error_message_; }

 private:
  void process_line(std::string_view line);
  void dispatch();

  callback callback_;
  std::size_t max_event_bytes_;
  std::string buffer_;
  std::string event_;
  std::string data_;
  std::string last_event_id_;
  std::optional<std::chrono::milliseconds> retry_;
  std::uint8_t bom_matched_ = 0;
  bool bom_done_ = false;
  bool has_data_ = false;
  bool failed_ = false;
  bool last_was_cr_ = false;
  std::string error_message_;
};

}  // namespace llm::detail
