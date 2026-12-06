#pragma once

#include <llm/error.hpp>

#include <cstddef>
#include <string>
#include <string_view>

namespace llm::detail {

[[nodiscard]] result<std::string> decompress(std::string_view input, std::string_view encoding,
                                             std::size_t max_output);

}  // namespace llm::detail
