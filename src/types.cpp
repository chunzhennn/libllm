#include <llm/types.hpp>

#include "detail/base64.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <utility>

namespace llm {

std::string_view to_string(role v) noexcept {
  switch (v) {
    case role::system:
      return "system";
    case role::developer:
      return "developer";
    case role::user:
      return "user";
    case role::assistant:
      return "assistant";
    case role::tool:
      return "tool";
  }
  return "user";
}

std::string_view to_string(image_detail v) noexcept {
  switch (v) {
    case image_detail::automatic:
      return "auto";
    case image_detail::low:
      return "low";
    case image_detail::high:
      return "high";
    case image_detail::original:
      return "original";
  }
  return "auto";
}

std::string_view to_string(stop_reason v) noexcept {
  switch (v) {
    case stop_reason::none:
      return "none";
    case stop_reason::stop:
      return "stop";
    case stop_reason::length:
      return "length";
    case stop_reason::tool_calls:
      return "tool_calls";
    case stop_reason::stop_sequence:
      return "stop_sequence";
    case stop_reason::content_filter:
      return "content_filter";
    case stop_reason::refusal:
      return "refusal";
    case stop_reason::pause_turn:
      return "pause_turn";
    case stop_reason::error:
      return "error";
    case stop_reason::other:
      return "other";
  }
  return "other";
}

std::string_view to_string(reasoning_effort v) noexcept {
  switch (v) {
    case reasoning_effort::none:
      return "none";
    case reasoning_effort::minimal:
      return "minimal";
    case reasoning_effort::low:
      return "low";
    case reasoning_effort::medium:
      return "medium";
    case reasoning_effort::high:
      return "high";
    case reasoning_effort::xhigh:
      return "xhigh";
  }
  return "medium";
}

result<json> tool_call_part::parse_arguments() const {
  if (arguments_json.empty()) {
    return json::object();
  }
  return parse_json(arguments_json);
}

namespace part {

content_part text(std::string value) {
  return text_part{std::move(value)};
}

content_part image_url(std::string url, image_detail d) {
  return image_part{image_part::url_source{std::move(url)}, d};
}

content_part image_base64(std::string media_type, std::string base64_data, image_detail d) {
  return image_part{image_part::base64_source{std::move(media_type), std::move(base64_data)}, d};
}

content_part image_bytes(std::string media_type, std::span<const std::byte> bytes, image_detail d) {
  return image_base64(std::move(media_type), detail::base64_encode(bytes), d);
}

result<content_part> image_file(std::filesystem::path const& path, std::string media_type) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return std::unexpected(
        error{error_kind::invalid_config, "cannot open image: " + path.string()});
  }
  std::string bytes{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
  if (bytes.empty()) {
    return std::unexpected(error{error_kind::invalid_config, "empty image file"});
  }
  if (media_type.empty()) {
    media_type = detail::mime_from_extension(path.extension().string());
  }
  return image_base64(std::move(media_type), detail::base64_encode(bytes));
}

content_part audio_base64(std::string format, std::string base64_data) {
  return audio_part{audio_part::base64_source{std::move(format), std::move(base64_data)}};
}

content_part document_base64(std::string media_type, std::string base64_data,
                             std::string filename) {
  return document_part{document_part::base64_source{std::move(media_type), std::move(base64_data)},
                       std::move(filename)};
}

result<content_part> document_file(std::filesystem::path const& path, std::string media_type) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return std::unexpected(
        error{error_kind::invalid_config, "cannot open document: " + path.string()});
  }
  std::string bytes{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
  if (media_type.empty()) {
    media_type = detail::mime_from_extension(path.extension().string());
  }
  return document_base64(std::move(media_type), detail::base64_encode(bytes),
                         path.filename().string());
}

content_part tool_call(std::string id, std::string name, json arguments) {
  return tool_call_part{
      .id = std::move(id),
      .name = std::move(name),
      .arguments_json = dump_json(arguments),
  };
}

content_part tool_result(std::string call_id, std::string tool_name, std::string value,
                         bool is_error) {
  return tool_result_part{
      .call_id = std::move(call_id),
      .tool_name = std::move(tool_name),
      .content = {text_part{std::move(value)}},
      .is_error = is_error,
  };
}

content_part tool_result(std::string call_id, std::string tool_name, json structured,
                         bool is_error) {
  return tool_result_part{
      .call_id = std::move(call_id),
      .tool_name = std::move(tool_name),
      .content = {std::move(structured)},
      .is_error = is_error,
  };
}

}  // namespace part

namespace msg {

// The factories fill a fully constructed message field by field. Returning an aggregate built
// from designated initialisers instead makes GCC 16 (at -O2 and above) emit a spurious
// -Wmaybe-uninitialized for the copy of the content parts.
message system(std::string t) {
  message out;
  out.role = role::system;
  out.parts = {part::text(std::move(t))};
  return out;
}

message developer(std::string t) {
  message out;
  out.role = role::developer;
  out.parts = {part::text(std::move(t))};
  return out;
}

message user(std::string t) {
  message out;
  out.role = role::user;
  out.parts = {part::text(std::move(t))};
  return out;
}

message user(std::initializer_list<content_part> ps) {
  message out;
  out.role = role::user;
  out.parts.assign(ps.begin(), ps.end());
  return out;
}

message user(std::vector<content_part> ps) {
  message out;
  out.role = role::user;
  out.parts = std::move(ps);
  return out;
}

message assistant(std::string t) {
  message out;
  out.role = role::assistant;
  out.parts = {part::text(std::move(t))};
  return out;
}

message assistant(std::vector<content_part> ps) {
  message out;
  out.role = role::assistant;
  out.parts = std::move(ps);
  return out;
}

message tool_result(std::string call_id, std::string tool_name, std::string output, bool is_error) {
  message out;
  out.role = role::tool;
  out.parts = {
      part::tool_result(std::move(call_id), std::move(tool_name), std::move(output), is_error)};
  return out;
}

message tool_result(std::string call_id, std::string tool_name, json output, bool is_error) {
  message out;
  out.role = role::tool;
  out.parts = {
      part::tool_result(std::move(call_id), std::move(tool_name), std::move(output), is_error)};
  return out;
}

}  // namespace msg

std::string response::text() const {
  std::string out;
  for (auto const& p : message.parts) {
    if (auto const* t = std::get_if<text_part>(&p)) {
      out += t->text;
    }
  }
  return out;
}

std::string response::reasoning_text() const {
  std::string out;
  for (auto const& p : message.parts) {
    if (auto const* r = std::get_if<reasoning_part>(&p)) {
      out += r->text;
    }
  }
  return out;
}

std::vector<tool_call_part const*> response::tool_calls() const {
  std::vector<tool_call_part const*> out;
  for (auto const& p : message.parts) {
    if (auto const* t = std::get_if<tool_call_part>(&p)) {
      out.push_back(t);
    }
  }
  return out;
}

bool response::has_tool_calls() const noexcept {
  return std::ranges::any_of(
      message.parts, [](auto const& p) { return std::holds_alternative<tool_call_part>(p); });
}

}  // namespace llm
