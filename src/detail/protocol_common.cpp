#include "detail/protocol_common.hpp"

#include "detail/defaults_merge.hpp"
#include "detail/url.hpp"
#include "detail/yyjson_codec.hpp"

#include <llm/visit.hpp>

namespace llm::detail {

std::string trim_slash(std::string s) {
  while (!s.empty() && s.back() == '/') {
    s.pop_back();
  }
  return s;
}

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

token_usage parse_usage_yy(yyjson_val* u) noexcept {
  token_usage out;
  if (u == nullptr || !yyjson_is_obj(u)) {
    return out;
  }
  out.input_tokens = yy_int(u, "prompt_tokens", yy_int(u, "input_tokens", 0));
  out.output_tokens = yy_int(u, "completion_tokens", yy_int(u, "output_tokens", 0));
  out.total_tokens = yy_int(u, "total_tokens", out.input_tokens + out.output_tokens);

  if (yyjson_val* id = yy_obj(u, "input_tokens_details")) {
    out.cache_read_tokens = yy_int(id, "cached_tokens", out.cache_read_tokens);
  }
  if (yyjson_val* pd = yy_obj(u, "prompt_tokens_details")) {
    out.cache_read_tokens = yy_int(pd, "cached_tokens", out.cache_read_tokens);
    out.cache_write_tokens = yy_int(pd, "cache_write_tokens", out.cache_write_tokens);
  }
  out.cache_read_tokens = yy_int(u, "cache_read_input_tokens", out.cache_read_tokens);
  out.cache_write_tokens = yy_int(u, "cache_creation_input_tokens", out.cache_write_tokens);

  if (yyjson_val* od = yy_obj(u, "output_tokens_details")) {
    out.reasoning_tokens = yy_int(od, "reasoning_tokens", out.reasoning_tokens);
  }
  if (yyjson_val* cd = yy_obj(u, "completion_tokens_details")) {
    out.reasoning_tokens = yy_int(cd, "reasoning_tokens", out.reasoning_tokens);
  }

  out.cost_usd = yy_opt_num(u, "cost");
  return out;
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
  bool has_or_fallbacks = ep.dialect.openrouter_extensions &&
                          req.options.openrouter.fallback_models.has_value() &&
                          !req.options.openrouter.fallback_models.value().empty();
  return validate_endpoint_and_model(ep, req.model.resolve().value_or(""), has_or_fallbacks,
                                     req.options.extra_body);
}

}  // namespace llm::detail
