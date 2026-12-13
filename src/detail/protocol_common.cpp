#include "detail/protocol_common.hpp"

#include "detail/http_error.hpp"
#include "detail/url.hpp"

#include <llm/visit.hpp>

namespace llm::detail {

std::string make_data_uri(std::string_view media_type, std::string_view data) {
  return "data:" + std::string{media_type} + ";base64," + std::string{data};
}

std::string image_data_uri(image_part const& image) {
  return match(
      image.source, [](image_part::url_source const& s) { return s.url; },
      [](image_part::base64_source const& s) { return make_data_uri(s.media_type, s.data); },
      [](image_part::file_id_source const&) { return std::string{}; });
}

std::string content_text(std::vector<content_part> const& parts) {
  std::string out;
  for (auto const& p : parts) {
    if (auto const* t = std::get_if<text_part>(&p)) {
      out += t->text;
    }
  }
  return out;
}

role parse_role(std::string_view value) noexcept {
  if (value == "system") {
    return role::system;
  }
  if (value == "developer") {
    return role::developer;
  }
  if (value == "user") {
    return role::user;
  }
  if (value == "tool") {
    return role::tool;
  }
  return role::assistant;
}

stop_reason parse_stop_reason(std::string_view value) noexcept {
  if (value.empty()) {
    return stop_reason::none;
  }
  if (value == "stop" || value == "end_turn" || value == "STOP" || value == "completed") {
    return stop_reason::stop;
  }
  if (value == "length" || value == "max_tokens" || value == "max_output_tokens" ||
      value == "MAX_TOKENS") {
    return stop_reason::length;
  }
  if (value == "tool_calls" || value == "tool_use" || value == "function_call" ||
      value == "functionCall") {
    return stop_reason::tool_calls;
  }
  if (value == "stop_sequence" || value == "STOP_SEQUENCE") {
    return stop_reason::stop_sequence;
  }
  if (value == "content_filter" || value == "SAFETY" || value == "PROHIBITED_CONTENT" ||
      value == "BLOCKLIST" || value == "RECITATION" || value == "SPII") {
    return stop_reason::content_filter;
  }
  if (value == "refusal") {
    return stop_reason::refusal;
  }
  if (value == "pause_turn") {
    return stop_reason::pause_turn;
  }
  if (value == "error" || value == "failed") {
    return stop_reason::error;
  }
  return stop_reason::other;
}

stop_reason with_tool_calls(stop_reason reason, bool has_tool_calls) noexcept {
  if (has_tool_calls && (reason == stop_reason::stop || reason == stop_reason::none)) {
    return stop_reason::tool_calls;
  }
  return reason;
}

void merge_gateway_extras(generate_options const& options, endpoint const& ep, json& extra) {
  if (ep.dialect.openrouter_extensions) {
    if (auto v = options.openrouter.fallback_models.resolve()) {
      extra["models"] = *v;
    }
    if (auto v = options.openrouter.provider_routing.resolve()) {
      extra["provider"] = *v;
    }
    if (auto v = options.openrouter.plugins.resolve()) {
      extra["plugins"] = *v;
    }
  }
  if (auto eb = options.extra_body.resolve(); eb && eb->is_object()) {
    extra = deep_merge_json(std::move(extra), *eb);
  }
}

bool allow_openrouter_empty_model(generate_request const& req, endpoint const& ep) noexcept {
  return ep.dialect.openrouter_extensions && req.options.openrouter.fallback_models.has_value() &&
         !req.options.openrouter.fallback_models.value().empty();
}

request_defaults to_request_defaults(generate_request const& req) {
  return request_defaults{
      .model = req.model,
      .system = req.system,
      .tools = req.tools,
      .choice = req.choice,
      .options = req.options,
      .extra_headers = req.extra_headers,
      .timeout = req.timeout,
      .retry = req.retry,
  };
}

void append_system_text(std::string& dst, std::string_view part) {
  if (part.empty()) {
    return;
  }
  if (!dst.empty()) {
    dst += "\n\n";
  }
  dst += part;
}

result<void> validate_extra_body(param<json> const& extra_body) {
  if (extra_body.has_value() && !extra_body.value().is_object()) {
    return std::unexpected(error{error_kind::invalid_request, "extra_body must be a JSON object"});
  }
  return {};
}

result<void> validate_endpoint_and_model(endpoint const& ep, std::string_view model,
                                         bool allow_empty_model_for_openrouter,
                                         param<json> const& extra_body) {
  if (ep.base_url.empty()) {
    return std::unexpected(error{error_kind::invalid_config, "endpoint.base_url is empty"});
  }
  if (auto u = parse_url(ep.base_url); !u) {
    return std::unexpected(u.error());
  }
  if (auto v = validate_extra_body(extra_body); !v) {
    return v;
  }
  if (model.empty() && !allow_empty_model_for_openrouter) {
    return std::unexpected(error{error_kind::invalid_request, "model must not be empty"});
  }
  return {};
}

result<void> validate_req(generate_request const& req, endpoint const& ep) {
  return validate_endpoint_and_model(ep, req.model.resolve().value_or(""),
                                     allow_openrouter_empty_model(req, ep), req.options.extra_body);
}

result<yy_doc> parse_json_object(std::string_view body, std::string_view not_obj_msg) {
  auto doc = read_yyjson(body);
  if (!doc) {
    return std::unexpected(doc.error());
  }
  if (!yyjson_is_obj(doc->root)) {
    return std::unexpected(error{error_kind::decode, std::string{not_obj_msg}});
  }
  return doc;
}

result<yy_doc> parse_json_object_or_vendor_error(std::string_view body,
                                                 std::string_view not_obj_msg,
                                                 std::string_view vendor_err_ctx,
                                                 std::string_view request_id,
                                                 bool check_type_error) {
  auto doc = parse_json_object(body, not_obj_msg);
  if (!doc) {
    return std::unexpected(doc.error());
  }
  yyjson_val* err_val = yyjson_obj_get(doc->root, "error");
  bool has_err_field = err_val != nullptr && !yyjson_is_null(err_val);
  if (has_err_field || (check_type_error && yy_str(doc->root, "type") == "error")) {
    return std::unexpected(vendor_error_from_yyjson(has_err_field ? err_val : doc->root,
                                                    vendor_err_ctx, 200, request_id));
  }
  return doc;
}

std::string_view resolve_sse_event_type(std::string_view event_name, yyjson_val* root) noexcept {
  if (event_name.empty() || event_name == "message") {
    return yy_str(root, "type", "message");
  }
  return event_name;
}

result<encoded_wire_request> finalize_wire_request(yy_mut_doc& doc, yyjson_mut_val* root,
                                                   param<json> const& extra_body, std::string path,
                                                   std::vector<http_query_param> query,
                                                   std::vector<http_header> headers) {
  if (auto eb = extra_body.resolve(); eb && eb->is_object()) {
    doc.merge_object(root, *eb);
  }
  auto body = doc.dump(root);
  if (!body) {
    return std::unexpected(error{error_kind::serialization, "failed to serialize request body"});
  }
  encoded_wire_request wire;
  wire.path = std::move(path);
  wire.query = std::move(query);
  wire.headers = std::move(headers);
  wire.body = std::move(*body);
  return wire;
}

}  // namespace llm::detail
