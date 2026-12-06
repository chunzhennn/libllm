#pragma once

#include <llm/error.hpp>
#include <llm/transport.hpp>

#include <yyjson.h>

#include <string_view>

namespace llm::detail {

[[nodiscard]] error http_error_from_response(http_response_head const& head, std::string_view body);

[[nodiscard]] error vendor_error_from_yyjson(yyjson_val* err_val, std::string_view fallback_message,
                                             int http_status = 0, std::string_view request_id = {});

}  // namespace llm::detail
