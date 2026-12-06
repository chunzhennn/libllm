#include "detail/base64.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>

namespace llm::detail {
namespace {
constexpr std::string_view kAlphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
}  // namespace

std::string base64_encode(std::span<const std::byte> input) {
  std::string out;
  out.reserve(((input.size() + 2U) / 3U) * 4U);
  std::size_t i = 0;
  while (i + 3U <= input.size()) {
    auto a = std::to_integer<std::uint32_t>(input[i]);
    auto b = std::to_integer<std::uint32_t>(input[i + 1U]);
    auto c = std::to_integer<std::uint32_t>(input[i + 2U]);
    auto v = (a << 16U) | (b << 8U) | c;
    out.push_back(kAlphabet[(v >> 18U) & 0x3FU]);
    out.push_back(kAlphabet[(v >> 12U) & 0x3FU]);
    out.push_back(kAlphabet[(v >> 6U) & 0x3FU]);
    out.push_back(kAlphabet[v & 0x3FU]);
    i += 3U;
  }
  if (i < input.size()) {
    auto a = std::to_integer<std::uint32_t>(input[i]);
    auto b = (i + 1U < input.size()) ? std::to_integer<std::uint32_t>(input[i + 1U]) : 0U;
    auto v = (a << 16U) | (b << 8U);
    out.push_back(kAlphabet[(v >> 18U) & 0x3FU]);
    out.push_back(kAlphabet[(v >> 12U) & 0x3FU]);
    out.push_back((i + 1U < input.size()) ? kAlphabet[(v >> 6U) & 0x3FU] : '=');
    out.push_back('=');
  }
  return out;
}

std::string base64_encode(std::string_view input) {
  return base64_encode(
      std::span<const std::byte>{reinterpret_cast<const std::byte*>(input.data()), input.size()});
}

std::string mime_from_extension(std::string_view ext) {
  std::string e{ext};
  std::ranges::transform(e, e.begin(),
                         [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (e == ".jpg" || e == ".jpeg") {
    return "image/jpeg";
  }
  if (e == ".png") {
    return "image/png";
  }
  if (e == ".gif") {
    return "image/gif";
  }
  if (e == ".webp") {
    return "image/webp";
  }
  if (e == ".pdf") {
    return "application/pdf";
  }
  if (e == ".wav") {
    return "audio/wav";
  }
  if (e == ".mp3") {
    return "audio/mpeg";
  }
  if (e == ".ogg") {
    return "audio/ogg";
  }
  return "application/octet-stream";
}

std::optional<std::pair<std::string, std::string>> parse_data_uri(std::string_view uri) {
  if (!uri.starts_with("data:")) {
    return std::nullopt;
  }
  auto rest = uri.substr(5U);
  auto comma = rest.find(',');
  if (comma == std::string_view::npos) {
    return std::nullopt;
  }
  auto meta = rest.substr(0U, comma);
  if (!meta.ends_with(";base64")) {
    return std::nullopt;
  }
  auto mime = meta.substr(0U, meta.size() - 7U);
  if (mime.empty()) {
    mime = "application/octet-stream";
  }
  return std::pair<std::string, std::string>{std::string{mime},
                                             std::string{rest.substr(comma + 1U)}};
}

}  // namespace llm::detail
