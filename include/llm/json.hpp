#pragma once
#include <llm/error.hpp>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
namespace llm {
using json = nlohmann::json;
[[nodiscard]] result<json> parse_json(std::string_view text);
[[nodiscard]] std::string dump_json(json const& value, bool pretty = false);
}  // namespace llm
