#include "detail/http_error.hpp"

#include "detail/yyjson_codec.hpp"

#include <algorithm>
#include <charconv>
#include <string>

namespace llm::detail {
namespace {

error_kind classify_vendor_code(std::string_view code, int status) noexcept {
  if (status == 401 || code == "authentication_error" || code == "invalid_api_key" ||
      code == "UNAUTHENTICATED") {
    return error_kind::authentication;
  }
  if (status == 402 || code == "insufficient_quota" || code == "quota_exceeded") {
    return error_kind::quota_exceeded;
  }
  if (status == 403 || code == "permission_error" || code == "PERMISSION_DENIED") {
    return error_kind::permission;
  }
  if (status == 404 || code == "not_found_error" || code == "NOT_FOUND") {
    return error_kind::not_found;
  }
  if (status == 429 || code == "rate_limit_error" || code == "rate_limit_exceeded" ||
      code == "RESOURCE_EXHAUSTED") {
    return error_kind::rate_limited;
  }
  if (status == 529 || code == "overloaded_error" || code == "overloaded") {
    return error_kind::overloaded;
  }
  if (status == 400 || status == 422 || code == "invalid_request_error" ||
      code == "INVALID_ARGUMENT") {
    return error_kind::bad_request;
  }
  if (status == 408) {
    return error_kind::timeout;
  }
  if (status >= 500 || code == "server_error" || code == "api_error" || code == "internal_error" ||
      code == "INTERNAL" || code == "UNAVAILABLE") {
    return error_kind::server;
  }
  return status > 0 ? error_kind::http_status : error_kind::server;
}

std::string extract_code_string(yyjson_val* obj) {
  if (obj == nullptr || !yyjson_is_obj(obj)) {
    return {};
  }
  if (auto s = yy_opt_str(obj, "type")) {
    return *s;
  }
  yyjson_val* c = yyjson_obj_get(obj, "code");
  if (c != nullptr && !yyjson_is_null(c)) {
    if (yyjson_is_str(c)) {
      return std::string{yyjson_get_str(c), yyjson_get_len(c)};
    }
    if (yyjson_is_sint(c)) {
      return std::to_string(yyjson_get_sint(c));
    }
    if (yyjson_is_uint(c)) {
      return std::to_string(yyjson_get_uint(c));
    }
  }
  if (auto st = yy_opt_str(obj, "status")) {
    return *st;
  }
  return {};
}

}  // namespace

error vendor_error_from_yyjson(yyjson_val* err_val, std::string_view fallback_message,
                               int http_status, std::string_view request_id) {
  error err;
  err.http_status = http_status;
  err.request_id = std::string{request_id};
  err.message = std::string{fallback_message};

  if (err_val != nullptr && yyjson_is_obj(err_val)) {
    if (auto msg = yy_opt_str(err_val, "message"); msg && !msg->empty()) {
      err.message = std::move(*msg);
    }
    err.vendor_code = extract_code_string(err_val);
    if (auto param = yy_opt_str(err_val, "param")) {
      err.vendor_param = std::move(*param);
    }
    // An error delivered inside a 2xx body (gateway quirks, SSE frames) carries its real status in
    // "code"; classify by that instead of by the HTTP status of the enclosing response.
    if (http_status < 400) {
      auto embedded_code = static_cast<int>(yy_int(err_val, "code", 0));
      if (embedded_code >= 400 && embedded_code < 600) {
        err.http_status = embedded_code;
      }
    }
  } else if (err_val != nullptr && yyjson_is_str(err_val)) {
    err.message = std::string{yyjson_get_str(err_val), yyjson_get_len(err_val)};
  }

  err.kind = classify_vendor_code(err.vendor_code, err.http_status);
  return err;
}

error http_error_from_response(http_response_head const& head, std::string_view body) {
  std::string rid;
  for (auto const* name : {"x-request-id", "request-id", "cf-ray"}) {
    auto v = head.header(name);
    if (!v.empty()) {
      rid = std::string{v};
      break;
    }
  }

  std::string fallback = head.reason.empty() ? "HTTP request failed" : head.reason;
  error err;
  err.http_status = head.status;
  err.request_id = rid;
  err.message = fallback;

  if (auto doc = read_yyjson(body); doc && yyjson_is_obj(doc->root)) {
    yyjson_val* e = yyjson_obj_get(doc->root, "error");
    if (e != nullptr && !yyjson_is_null(e)) {
      err = vendor_error_from_yyjson(e, fallback, head.status, rid);
    } else {
      err = vendor_error_from_yyjson(doc->root, fallback, head.status, rid);
    }
  } else {
    err.kind = classify_vendor_code({}, head.status);
  }

  err.body_snippet = std::string{body.substr(0U, std::min<std::size_t>(body.size(), 8192U))};

  auto ra = head.header("retry-after");
  while (!ra.empty() && ra.front() == ' ') {
    ra.remove_prefix(1U);
  }
  while (!ra.empty() && ra.back() == ' ') {
    ra.remove_suffix(1U);
  }
  if (!ra.empty()) {
    std::int64_t secs = 0;
    auto [ptr, ec] = std::from_chars(ra.data(), ra.data() + ra.size(), secs);
    if (ec == std::errc{} && ptr == ra.data() + ra.size() && secs >= 0) {
      err.retry_after = std::chrono::milliseconds{secs * 1000LL};
    }
  }

  return err;
}

}  // namespace llm::detail
