#include "detail/url.hpp"

#include <algorithm>
#include <array>
#include <cctype>

namespace llm::detail {

bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
  return a.size() == b.size() && std::ranges::equal(a, b, [](char x, char y) {
           return std::tolower(static_cast<unsigned char>(x)) ==
                  std::tolower(static_cast<unsigned char>(y));
         });
}

bool is_valid_header_name(std::string_view name) noexcept {
  if (name.empty()) {
    return false;
  }
  return std::ranges::all_of(name, [](char c) {
    return std::isalnum(static_cast<unsigned char>(c)) ||
           std::string_view("!#$%&'*+-.^_`|~").find(c) != std::string_view::npos;
  });
}

bool is_valid_header_value(std::string_view value) noexcept {
  return value.find_first_of("\r\n\0") == std::string_view::npos;
}

std::string parsed_url::host_header() const {
  bool ipv6 = host.find(':') != std::string::npos;
  std::string h = ipv6 ? "[" + host + "]" : host;
  if (!((scheme == "https" && port == "443") || (scheme == "http" && port == "80"))) {
    h += ":" + port;
  }
  return h;
}

std::string parsed_url::origin() const {
  return scheme + "://" + host_header();
}

std::string parsed_url::target() const {
  std::string p = path.empty() ? "/" : path;
  if (!query.empty()) {
    p += "?";
    p += query;
  }
  return p;
}

result<parsed_url> parse_url(std::string_view url) {
  parsed_url out;
  auto scheme_end = url.find("://");
  if (scheme_end == std::string_view::npos) {
    return std::unexpected(error{error_kind::invalid_config, "URL missing scheme"});
  }
  out.scheme = std::string{url.substr(0U, scheme_end)};
  std::ranges::transform(out.scheme, out.scheme.begin(),
                         [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (out.scheme == "https") {
    out.tls = true;
    out.port = "443";
  } else if (out.scheme == "http") {
    out.tls = false;
    out.port = "80";
  } else {
    return std::unexpected(error{error_kind::invalid_config, "unsupported URL scheme"});
  }

  auto begin = scheme_end + 3U;
  auto end = url.find_first_of("/?#", begin);
  std::string_view authority =
      url.substr(begin, end == std::string_view::npos ? std::string_view::npos : end - begin);
  if (authority.empty()) {
    return std::unexpected(error{error_kind::invalid_config, "URL missing host"});
  }
  auto at = authority.rfind('@');
  if (at != std::string_view::npos) {
    out.userinfo = std::string{authority.substr(0U, at)};
    authority = authority.substr(at + 1U);
  }
  if (authority.starts_with('[')) {
    auto close = authority.find(']');
    if (close == std::string_view::npos) {
      return std::unexpected(error{error_kind::invalid_config, "invalid IPv6 host"});
    }
    out.host = std::string{authority.substr(1U, close - 1U)};
    if (close + 1U < authority.size()) {
      if (authority[close + 1U] != ':') {
        return std::unexpected(error{error_kind::invalid_config, "invalid authority"});
      }
      out.port = std::string{authority.substr(close + 2U)};
    }
  } else {
    auto colon = authority.rfind(':');
    if (colon != std::string_view::npos && authority.find(':') == colon) {
      out.host = std::string{authority.substr(0U, colon)};
      out.port = std::string{authority.substr(colon + 1U)};
    } else {
      out.host = std::string{authority};
    }
  }
  if (out.host.empty() || out.port.empty() ||
      !std::ranges::all_of(out.port, [](char c) { return c >= '0' && c <= '9'; })) {
    return std::unexpected(error{error_kind::invalid_config, "invalid host/port"});
  }

  if (end == std::string_view::npos) {
    out.path = "/";
    return out;
  }
  auto rest = url.substr(end);
  auto query_pos = rest.find('?');
  auto fragment_pos = rest.find('#');
  auto path_end = std::min(query_pos == std::string_view::npos ? rest.size() : query_pos,
                           fragment_pos == std::string_view::npos ? rest.size() : fragment_pos);
  out.path = std::string{rest.substr(0U, path_end)};
  if (out.path.empty()) {
    out.path = "/";
  }
  if (query_pos != std::string_view::npos &&
      (fragment_pos == std::string_view::npos || query_pos < fragment_pos)) {
    auto qend = fragment_pos == std::string_view::npos ? rest.size() : fragment_pos;
    out.query = std::string{rest.substr(query_pos + 1U, qend - query_pos - 1U)};
  }
  return out;
}

std::string url_encode(std::string_view input) {
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string out;
  out.reserve(input.size());
  for (unsigned char c : input) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
      out.push_back(static_cast<char>(c));
    } else {
      out.push_back('%');
      out.push_back(kHex[c >> 4U]);
      out.push_back(kHex[c & 0x0FU]);
    }
  }
  return out;
}

std::string build_url(parsed_url const& base, std::string_view relative_path,
                      std::vector<http_query_param> const& query) {
  parsed_url joined = base;
  while (joined.path.size() > 1U && joined.path.back() == '/') {
    joined.path.pop_back();
  }
  if (!relative_path.empty()) {
    if (joined.path == "/") {
      joined.path.clear();
    }
    if (relative_path.front() != '/') {
      joined.path.push_back('/');
    }
    joined.path.append(relative_path);
  }
  if (joined.path.empty()) {
    joined.path = "/";
  }
  for (auto const& p : query) {
    if (!joined.query.empty()) {
      joined.query.push_back('&');
    }
    joined.query += url_encode(p.name) + "=" + url_encode(p.value);
  }
  return joined.origin() + joined.target();
}

std::string redact_url(std::string_view url, std::span<const std::string> extra_secret_keys) {
  static constexpr std::array<std::string_view, 6> kDefaultSecrets = {
      "key", "api_key", "apikey", "token", "access_token", "secret"};

  std::string base{url};
  // Redact userinfo in authority if present (e.g. https://user:pass@host/...)
  if (auto scheme_pos = base.find("://"); scheme_pos != std::string::npos) {
    auto auth_start = scheme_pos + 3U;
    auto auth_end = base.find_first_of("/?#", auth_start);
    auto at_pos = base.rfind('@', auth_end == std::string::npos ? base.size() - 1U : auth_end);
    if (at_pos != std::string::npos && at_pos >= auth_start) {
      base.replace(auth_start, at_pos - auth_start, "***");
    }
  }

  auto qpos = base.find('?');
  if (qpos == std::string::npos) {
    return base;
  }
  auto fpos = base.find('#', qpos);
  std::string_view query_part = std::string_view{base}.substr(
      qpos + 1U, fpos == std::string::npos ? std::string_view::npos : fpos - qpos - 1U);

  auto is_secret_key = [&](std::string_view k) {
    for (auto builtin : kDefaultSecrets) {
      if (iequals_ascii(k, builtin)) {
        return true;
      }
    }
    for (auto const& extra : extra_secret_keys) {
      if (iequals_ascii(k, extra) || iequals_ascii(k, url_encode(extra))) {
        return true;
      }
    }
    return false;
  };

  std::string rebuilt_query;
  std::size_t pos = 0;
  while (pos <= query_part.size()) {
    auto amp = query_part.find('&', pos);
    auto seg =
        query_part.substr(pos, amp == std::string_view::npos ? std::string_view::npos : amp - pos);
    if (!rebuilt_query.empty()) {
      rebuilt_query.push_back('&');
    }
    auto eq = seg.find('=');
    if (eq != std::string_view::npos) {
      auto name = seg.substr(0U, eq);
      if (is_secret_key(name)) {
        rebuilt_query.append(name);
        rebuilt_query.append("=***");
      } else {
        rebuilt_query.append(seg);
      }
    } else {
      rebuilt_query.append(seg);
    }
    if (amp == std::string_view::npos) {
      break;
    }
    pos = amp + 1U;
  }

  std::string result_str = base.substr(0U, qpos + 1U) + rebuilt_query;
  if (fpos != std::string::npos) {
    result_str += base.substr(fpos);
  }
  return result_str;
}

}  // namespace llm::detail
