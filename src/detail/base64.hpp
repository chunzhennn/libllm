#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace llm::detail {

[[nodiscard]] std::string base64_encode(std::span<const std::byte> input);
[[nodiscard]] std::string base64_encode(std::string_view input);
[[nodiscard]] std::string mime_from_extension(std::string_view extension);
[[nodiscard]] std::optional<std::pair<std::string, std::string>> parse_data_uri(
    std::string_view uri);

}  // namespace llm::detail
