#include <llm/json.hpp>

#include "detail/yyjson_codec.hpp"

namespace llm {

result<json> parse_json(std::string_view text) {
  return detail::parse_json_yy(text);
}

std::string dump_json(json const& value, bool pretty) {
  return detail::dump_json_yy(value, pretty);
}

}  // namespace llm
