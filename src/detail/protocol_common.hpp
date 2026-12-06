#pragma once

#include <llm/json.hpp>
#include <llm/types.hpp>

#include <yyjson.h>

#include <string>
#include <string_view>
#include <vector>

namespace llm::detail {

[[nodiscard]] std::string content_text(std::vector<content_part> const& parts);
[[nodiscard]] std::string image_data_uri(image_part const& image);
[[nodiscard]] std::string make_data_uri(std::string_view media_type, std::string_view data);
[[nodiscard]] stop_reason parse_stop_reason(std::string_view value) noexcept;
/// Vendors report "a normal stop that happens to contain tool calls" differently: some say so
/// (Chat "tool_calls", Anthropic "tool_use"), some just say "stop". Normalise the latter, and keep
/// every other reason (length, content_filter, ...) untouched so a truncated tool call stays
/// recognisable.
[[nodiscard]] stop_reason with_tool_calls(stop_reason reason, bool has_tool_calls) noexcept;
[[nodiscard]] role parse_role(std::string_view value) noexcept;
[[nodiscard]] token_usage parse_usage_yy(yyjson_val* usage_obj) noexcept;
[[nodiscard]] result<void> validate_extra_body(param<json> const& extra_body);
/// Adds the OpenRouter routing extensions enabled by `ep.dialect` to `extra`, then deep-merges the
/// caller's `options.extra_body` on top. Shared by every protocol that can run behind OpenRouter.
void merge_gateway_extras(generate_options const& options, endpoint const& ep, json& extra);
[[nodiscard]] result<void> validate_req(generate_request const& req, endpoint const& ep);
[[nodiscard]] result<void> validate_endpoint_and_model(endpoint const& ep, std::string_view model,
                                                       bool allow_empty_model_for_openrouter,
                                                       param<json> const& extra_body);
[[nodiscard]] std::string trim_slash(std::string s);

}  // namespace llm::detail
