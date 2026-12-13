#pragma once

#include "detail/defaults_merge.hpp"
#include "detail/yyjson_codec.hpp"

#include <llm/json.hpp>
#include <llm/protocol/adapter.hpp>
#include <llm/types.hpp>

#include <string>
#include <string_view>
#include <utility>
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
[[nodiscard]] result<void> validate_extra_body(param<json> const& extra_body);
/// Adds the OpenRouter routing extensions enabled by `ep.dialect` to `extra`, then deep-merges the
/// caller's `options.extra_body` on top. Shared by every protocol that can run behind OpenRouter.
void merge_gateway_extras(generate_options const& options, endpoint const& ep, json& extra);
[[nodiscard]] bool allow_openrouter_empty_model(generate_request const& req,
                                                endpoint const& ep) noexcept;
[[nodiscard]] request_defaults to_request_defaults(generate_request const& req);
void append_system_text(std::string& dst, std::string_view part);
[[nodiscard]] result<void> validate_req(generate_request const& req, endpoint const& ep);
[[nodiscard]] result<void> validate_endpoint_and_model(endpoint const& ep, std::string_view model,
                                                       bool allow_empty_model_for_openrouter,
                                                       param<json> const& extra_body);

[[nodiscard]] result<yy_doc> parse_json_object(std::string_view body, std::string_view not_obj_msg);
[[nodiscard]] result<yy_doc> parse_json_object_or_vendor_error(std::string_view body,
                                                               std::string_view not_obj_msg,
                                                               std::string_view vendor_err_ctx,
                                                               std::string_view request_id = {},
                                                               bool check_type_error = false);
[[nodiscard]] std::string_view resolve_sse_event_type(std::string_view event_name,
                                                      yyjson_val* root) noexcept;
[[nodiscard]] result<encoded_wire_request> finalize_wire_request(
    yy_mut_doc& doc, yyjson_mut_val* root, param<json> const& extra_body, std::string path,
    std::vector<http_query_param> query = {}, std::vector<http_header> headers = {});

template <class Req>
void copy_common_defaults(request_defaults const& d, Req& out) {
  out.capture_raw = d.options.capture_raw_response;
  out.extra_headers = d.extra_headers;
  out.timeout = d.timeout;
  out.retry = d.retry;
}

template <class Req>
void copy_gateway_defaults(request_defaults const& d, endpoint const& ep, Req& out,
                           json extra = json::object()) {
  merge_gateway_extras(d.options, ep, extra);
  if (!extra.empty()) {
    out.extra_body = std::move(extra);
  }
  copy_common_defaults(d, out);
}

template <class Req>
void merge_common_request_fields(Req const& base, Req const& over, Req& out) {
  out.capture_raw = mp(base.capture_raw, over.capture_raw);
  if (base.extra_body.has_value() && over.extra_body.has_value()) {
    out.extra_body = deep_merge_json(base.extra_body.value(), over.extra_body.value());
  } else {
    out.extra_body = mp(base.extra_body, over.extra_body);
  }
  out.extra_headers = merge_headers(base.extra_headers, over.extra_headers);
  out.timeout = mp(base.timeout, over.timeout);
  out.retry = mp(base.retry, over.retry);
  out.inherit_defaults = true;
}

}  // namespace llm::detail
