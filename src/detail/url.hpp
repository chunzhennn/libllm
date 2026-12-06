#pragma once

#include <llm/error.hpp>
#include <llm/transport.hpp>

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llm::detail {

struct parsed_url {
  std::string scheme;
  std::string userinfo;
  std::string host;
  std::string port;
  std::string path;
  std::string query;
  bool tls = true;

  [[nodiscard]] std::string origin() const;
  [[nodiscard]] std::string host_header() const;
  [[nodiscard]] std::string target() const;
};

[[nodiscard]] bool iequals_ascii(std::string_view a, std::string_view b) noexcept;
[[nodiscard]] bool is_valid_header_name(std::string_view name) noexcept;
[[nodiscard]] bool is_valid_header_value(std::string_view value) noexcept;

[[nodiscard]] result<parsed_url> parse_url(std::string_view url);
[[nodiscard]] std::string url_encode(std::string_view input);
[[nodiscard]] std::string build_url(parsed_url const& base, std::string_view relative_path,
                                    std::vector<http_query_param> const& query);
[[nodiscard]] std::string redact_url(std::string_view url,
                                     std::span<const std::string> extra_secret_keys = {});

}  // namespace llm::detail
