#pragma once
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <llm/endpoint.hpp>
#include <llm/error.hpp>
#include <llm/json.hpp>
#include <llm/policy.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>
namespace llm {
struct unset_t {
  explicit constexpr unset_t() = default;
};
inline constexpr unset_t unset{};
template <class T>
class param {
 public:
  enum class state : std::uint8_t { inherited, value, cleared };
  constexpr param() noexcept = default;
  constexpr param(std::nullopt_t) noexcept : state_(state::inherited) {}
  constexpr param(unset_t) noexcept : state_(state::cleared) {}
  template <class U = T>
    requires(!std::same_as<std::remove_cvref_t<U>, param> &&
             !std::same_as<std::remove_cvref_t<U>, unset_t> &&
             !std::same_as<std::remove_cvref_t<U>, std::nullopt_t> && std::constructible_from<T, U>)
  constexpr param(U&& v) : state_(state::value), value_(std::forward<U>(v)) {}
  [[nodiscard]] constexpr bool is_inherited() const noexcept { return state_ == state::inherited; }
  [[nodiscard]] constexpr bool is_cleared() const noexcept { return state_ == state::cleared; }
  [[nodiscard]] constexpr bool has_value() const noexcept { return state_ == state::value; }
  [[nodiscard]] constexpr T const& value() const& { return *value_; }
  [[nodiscard]] constexpr T& value() & { return *value_; }
  [[nodiscard]] constexpr T&& value() && { return std::move(*value_); }
  [[nodiscard]] constexpr std::optional<T> const& as_optional() const noexcept { return value_; }
  [[nodiscard]] static param merge(param const& base, param const& over) {
    if (over.is_inherited())
      return base;
    if (over.is_cleared())
      return param{unset};
    return over;
  }
  [[nodiscard]] std::optional<T> resolve() const { return has_value() ? value_ : std::nullopt; }

 private:
  state state_ = state::inherited;
  std::optional<T> value_;
};
enum class role { system, developer, user, assistant, tool };
[[nodiscard]] std::string_view to_string(role value) noexcept;
enum class image_detail { automatic, low, high, original };
[[nodiscard]] std::string_view to_string(image_detail value) noexcept;
enum class stop_reason {
  none,
  stop,
  length,
  tool_calls,
  stop_sequence,
  content_filter,
  refusal,
  pause_turn,
  error,
  other
};
[[nodiscard]] std::string_view to_string(stop_reason value) noexcept;
enum class reasoning_effort { none, minimal, low, medium, high, xhigh };
[[nodiscard]] std::string_view to_string(reasoning_effort value) noexcept;
struct text_part {
  std::string text;
};
struct image_part {
  struct url_source {
    std::string url;
  };
  struct base64_source {
    std::string media_type;
    std::string data;
  };
  struct file_id_source {
    std::string file_id;
  };
  std::variant<url_source, base64_source, file_id_source> source;
  image_detail detail = image_detail::automatic;
};
struct audio_part {
  struct base64_source {
    std::string format;
    std::string data;
  };
  struct file_id_source {
    std::string file_id;
  };
  std::variant<base64_source, file_id_source> source;
};
struct document_part {
  struct url_source {
    std::string url;
  };
  struct base64_source {
    std::string media_type;
    std::string data;
  };
  struct file_id_source {
    std::string file_id;
  };
  std::variant<url_source, base64_source, file_id_source> source;
  std::string filename;
};
struct reasoning_part {
  std::string text;
  std::string signature;
  std::string encrypted_content;
  std::string id;
  bool redacted = false;
};
struct tool_call_part {
  std::string id;
  std::string name;
  std::string arguments_json;
  std::string thought_signature;
  [[nodiscard]] result<json> parse_arguments() const;
};
using tool_result_item = std::variant<text_part, image_part, json>;
struct tool_result_part {
  std::string call_id;
  std::string tool_name;
  std::vector<tool_result_item> content;
  bool is_error = false;
};
struct refusal_part {
  std::string refusal;
};
struct raw_part {
  protocol_kind protocol = protocol_kind::openai_chat;
  std::string type;
  json payload;
};
using content_part = std::variant<text_part, image_part, audio_part, document_part, reasoning_part,
                                  tool_call_part, tool_result_part, refusal_part, raw_part>;
namespace part {
[[nodiscard]] content_part text(std::string value);
[[nodiscard]] content_part image_url(std::string url, image_detail d = image_detail::automatic);
[[nodiscard]] content_part image_base64(std::string media_type, std::string base64_data,
                                        image_detail d = image_detail::automatic);
[[nodiscard]] content_part image_bytes(std::string media_type, std::span<const std::byte> bytes,
                                       image_detail d = image_detail::automatic);
[[nodiscard]] result<content_part> image_file(std::filesystem::path const& path,
                                              std::string media_type = {});
[[nodiscard]] content_part audio_base64(std::string format, std::string base64_data);
[[nodiscard]] content_part document_base64(std::string media_type, std::string base64_data,
                                           std::string filename = {});
[[nodiscard]] result<content_part> document_file(std::filesystem::path const& path,
                                                 std::string media_type = {});
[[nodiscard]] content_part tool_call(std::string id, std::string name, json arguments);
[[nodiscard]] content_part tool_result(std::string call_id, std::string tool_name, std::string text,
                                       bool is_error = false);
[[nodiscard]] content_part tool_result(std::string call_id, std::string tool_name, json structured,
                                       bool is_error = false);
}  // namespace part
struct message {
  llm::role role = llm::role::user;
  std::vector<content_part> parts;
  std::string name;
};
namespace msg {
[[nodiscard]] message system(std::string text);
[[nodiscard]] message developer(std::string text);
[[nodiscard]] message user(std::string text);
[[nodiscard]] message user(std::initializer_list<content_part> parts);
[[nodiscard]] message user(std::vector<content_part> parts);
[[nodiscard]] message assistant(std::string text);
[[nodiscard]] message assistant(std::vector<content_part> parts);
[[nodiscard]] message tool_result(std::string call_id, std::string tool_name, std::string output,
                                  bool is_error = false);
[[nodiscard]] message tool_result(std::string call_id, std::string tool_name, json output,
                                  bool is_error = false);
}  // namespace msg
struct tool {
  std::string name;
  std::string description;
  json parameters = json{{"type", "object"}, {"properties", json::object()}};
  std::optional<bool> strict;
};
struct tool_choice {
  struct automatic {};
  struct none {};
  struct required {};
  struct named {
    std::string name;
  };
  std::variant<automatic, none, required, named> value = automatic{};
  [[nodiscard]] static tool_choice auto_mode() { return {automatic{}}; }
  [[nodiscard]] static tool_choice none_mode() { return {none{}}; }
  [[nodiscard]] static tool_choice required_mode() { return {required{}}; }
  [[nodiscard]] static tool_choice function(std::string name) { return {named{std::move(name)}}; }
};
struct response_format {
  struct plain_text {};
  struct json_object {};
  struct json_schema {
    std::string name;
    json schema;
    std::string description;
    bool strict = true;
  };
  std::variant<plain_text, json_object, json_schema> value = plain_text{};
  [[nodiscard]] static response_format text() { return {plain_text{}}; }
  [[nodiscard]] static response_format json_mode() { return {json_object{}}; }
  [[nodiscard]] static response_format schema(std::string name, json s, bool strict = true) {
    return {json_schema{std::move(name), std::move(s), {}, strict}};
  }
};
struct reasoning_options {
  param<reasoning_effort> effort;
  param<std::int32_t> budget_tokens;
  param<bool> include_thoughts;
};
struct openai_chat_options {
  param<std::int32_t> n;
  param<bool> logprobs;
  param<std::int32_t> top_logprobs;
  param<std::string> service_tier;
  param<bool> store;
  param<std::string> prediction_text;
};
struct openai_responses_options {
  param<std::string> previous_response_id;
  param<std::string> conversation_id;
  param<bool> store;
  param<std::string> truncation;
  param<std::vector<std::string>> include;
  param<bool> background;
};
struct anthropic_options {
  param<bool> cache_system;
  param<bool> cache_tools;
  param<std::vector<std::string>> beta_headers;
};
struct gemini_safety_setting {
  std::string category;
  std::string threshold;
};
struct gemini_options {
  param<std::string> cached_content;
  param<std::int32_t> candidate_count;
  param<std::vector<gemini_safety_setting>> safety_settings;
  param<std::vector<std::string>> response_modalities;
};
struct openrouter_options {
  param<std::vector<std::string>> fallback_models;
  param<json> provider_routing;
  param<std::vector<json>> plugins;
};
struct generate_options {
  param<std::int32_t> max_tokens;
  param<double> temperature;
  param<double> top_p;
  param<std::int32_t> top_k;
  param<double> frequency_penalty;
  param<double> presence_penalty;
  param<std::int32_t> seed;
  param<bool> parallel_tool_calls;
  param<std::vector<std::string>> stop;
  param<std::string> user;
  param<response_format> format;
  reasoning_options reasoning;
  openai_chat_options openai_chat;
  openai_responses_options openai_responses;
  anthropic_options anthropic;
  gemini_options gemini;
  openrouter_options openrouter;
  param<json> extra_body;
  param<bool> capture_raw_response;
};
struct request_defaults {
  param<std::string> model;
  param<std::string> system;
  param<std::vector<tool>> tools;
  param<tool_choice> choice;
  generate_options options;
  std::vector<http_header> extra_headers;
  param<timeout_policy> timeout;
  param<retry_policy> retry;
};
struct generate_request {
  param<std::string> model;
  param<std::string> system;
  std::vector<message> messages;
  param<std::vector<tool>> tools;
  param<tool_choice> choice;
  generate_options options;
  std::vector<http_header> extra_headers;
  param<timeout_policy> timeout;
  param<retry_policy> retry;
  bool inherit_defaults = true;
};
struct token_usage {
  std::int64_t input_tokens = 0;
  std::int64_t output_tokens = 0;
  std::int64_t total_tokens = 0;
  std::int64_t cache_read_tokens = 0;
  std::int64_t cache_write_tokens = 0;
  std::int64_t reasoning_tokens = 0;
  std::optional<double> cost_usd;
};
struct response {
  std::string id;
  std::string model;
  protocol_kind protocol = protocol_kind::openai_chat;
  llm::message message;
  std::vector<llm::message> alternatives;
  stop_reason finish_reason = stop_reason::none;
  std::string native_finish_reason;
  token_usage usage;
  std::string request_id;
  std::optional<json> raw_response;
  [[nodiscard]] std::string text() const;
  [[nodiscard]] std::string reasoning_text() const;
  [[nodiscard]] std::vector<tool_call_part const*> tool_calls() const;
  [[nodiscard]] bool has_tool_calls() const noexcept;
};
}  // namespace llm
