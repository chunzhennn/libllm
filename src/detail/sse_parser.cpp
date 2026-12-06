#include "detail/sse_parser.hpp"

#include <array>
#include <charconv>
#include <utility>

namespace llm::detail {

sse_parser::sse_parser(callback cb, std::size_t max_event_bytes)
    : callback_(std::move(cb)), max_event_bytes_(max_event_bytes) {}

void sse_parser::feed(std::string_view bytes) {
  if (failed_ || bytes.empty()) {
    return;
  }

  static constexpr std::array<unsigned char, 3> kBom = {0xEFU, 0xBBU, 0xBFU};
  while (!bom_done_ && !bytes.empty()) {
    if (static_cast<unsigned char>(bytes.front()) == kBom[bom_matched_]) {
      ++bom_matched_;
      bytes.remove_prefix(1U);
      if (bom_matched_ == 3U) {
        bom_done_ = true;
      }
    } else {
      for (std::uint8_t k = 0; k < bom_matched_; ++k) {
        buffer_.push_back(static_cast<char>(kBom[k]));
      }
      bom_matched_ = 0;
      bom_done_ = true;
    }
  }

  if (bytes.empty()) {
    return;
  }

  if (buffer_.size() + bytes.size() > max_event_bytes_ ||
      data_.size() + bytes.size() > max_event_bytes_) {
    failed_ = true;
    error_message_ = "SSE event buffer limit exceeded";
    return;
  }

  buffer_.append(bytes);
  std::size_t start = 0;
  for (std::size_t i = 0; i < buffer_.size(); ++i) {
    char ch = buffer_[i];
    if (ch == '\r') {
      last_was_cr_ = false;
      std::string_view line{buffer_.data() + start, i - start};
      process_line(line);
      if (failed_) {
        return;
      }
      start = i + 1U;
      if (start < buffer_.size() && buffer_[start] == '\n') {
        ++i;
        ++start;
      } else if (start == buffer_.size()) {
        last_was_cr_ = true;
      }
    } else if (ch == '\n') {
      if (last_was_cr_ && i == start) {
        last_was_cr_ = false;
        start = i + 1U;
        continue;
      }
      last_was_cr_ = false;
      std::string_view line{buffer_.data() + start, i - start};
      process_line(line);
      if (failed_) {
        return;
      }
      start = i + 1U;
    } else {
      last_was_cr_ = false;
    }
  }
  buffer_.erase(0U, start);
}

void sse_parser::finish() {
  if (failed_) {
    return;
  }
  if (!bom_done_ && bom_matched_ > 0U) {
    static constexpr std::array<unsigned char, 3> kBom = {0xEFU, 0xBBU, 0xBFU};
    for (std::uint8_t k = 0; k < bom_matched_; ++k) {
      buffer_.push_back(static_cast<char>(kBom[k]));
    }
    bom_matched_ = 0;
    bom_done_ = true;
  }
  if (!buffer_.empty()) {
    process_line(buffer_);
    buffer_.clear();
  }
  dispatch();
}

void sse_parser::process_line(std::string_view line) {
  if (line.empty()) {
    dispatch();
    return;
  }
  if (line.front() == ':') {
    return;
  }
  auto colon = line.find(':');
  auto field = line.substr(0U, colon);
  auto value = (colon == std::string_view::npos) ? std::string_view{} : line.substr(colon + 1U);
  if (!value.empty() && value.front() == ' ') {
    value.remove_prefix(1U);
  }

  if (field == "event") {
    event_.assign(value);
  } else if (field == "data") {
    std::size_t extra = value.size() + (has_data_ ? 1U : 0U);
    if (data_.size() + extra > max_event_bytes_) {
      failed_ = true;
      error_message_ = "SSE data payload exceeds limit";
      return;
    }
    if (has_data_) {
      data_.push_back('\n');
    }
    data_.append(value);
    has_data_ = true;
  } else if (field == "id") {
    if (value.find('\0') == std::string_view::npos) {
      last_event_id_.assign(value);
    }
  } else if (field == "retry") {
    if (!value.empty()) {
      std::int64_t ms = 0;
      auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), ms);
      if (ec == std::errc{} && ptr == value.data() + value.size() && ms >= 0) {
        retry_ = std::chrono::milliseconds{ms};
      }
    }
  }
}

void sse_parser::dispatch() {
  if (!has_data_) {
    event_.clear();
    return;
  }
  sse_event ev;
  ev.event = event_.empty() ? "message" : std::move(event_);
  ev.data = std::move(data_);
  ev.id = last_event_id_;
  ev.retry = retry_;
  data_.clear();
  event_.clear();
  retry_.reset();
  has_data_ = false;
  if (callback_) {
    callback_(ev);
  }
}

}  // namespace llm::detail
