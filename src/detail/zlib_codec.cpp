#include "detail/zlib_codec.hpp"

#include "detail/url.hpp"

#if LLM_HAS_ZLIB
#include <zlib.h>
#endif

#include <algorithm>
#include <array>
#include <limits>

namespace llm::detail {

result<std::string> decompress(std::string_view input, std::string_view encoding,
                               std::size_t max_output) {
  while (!encoding.empty() && encoding.front() == ' ') {
    encoding.remove_prefix(1U);
  }
  while (!encoding.empty() && encoding.back() == ' ') {
    encoding.remove_suffix(1U);
  }
  if (encoding.empty() || iequals_ascii(encoding, "identity")) {
    if (input.size() > max_output) {
      return std::unexpected(
          error{error_kind::protocol, "response body exceeds max_response_bytes"});
    }
    return std::string{input};
  }

#if LLM_HAS_ZLIB
  bool is_gzip = iequals_ascii(encoding, "gzip") || iequals_ascii(encoding, "x-gzip");
  bool is_deflate = iequals_ascii(encoding, "deflate");
  if (!is_gzip && !is_deflate) {
    return std::unexpected(error{error_kind::decode, "unsupported content-encoding"});
  }

  z_stream stream{};
  int window_bits = is_gzip ? (16 + MAX_WBITS) : MAX_WBITS;
  if (inflateInit2(&stream, window_bits) != Z_OK) {
    return std::unexpected(error{error_kind::decode, "zlib initialization failed"});
  }
  struct z_guard {
    z_stream* s;
    ~z_guard() { inflateEnd(s); }
  } guard{&stream};

  std::string out;
  std::array<char, 16U * 1024U> buffer{};
  std::size_t offset = 0;
  int ret = Z_OK;

  while (ret != Z_STREAM_END) {
    if (stream.avail_in == 0 && offset < input.size()) {
      auto chunk = std::min<std::size_t>(
          input.size() - offset, static_cast<std::size_t>(std::numeric_limits<uInt>::max()));
      stream.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(input.data() + offset));
      stream.avail_in = static_cast<uInt>(chunk);
      offset += chunk;
    }
    stream.next_out = reinterpret_cast<Bytef*>(buffer.data());
    stream.avail_out = static_cast<uInt>(buffer.size());

    ret = inflate(&stream, Z_NO_FLUSH);
    if (ret != Z_OK && ret != Z_STREAM_END) {
      return std::unexpected(error{error_kind::decode, "zlib decompression failed"});
    }
    std::size_t produced = buffer.size() - static_cast<std::size_t>(stream.avail_out);
    if (out.size() + produced > max_output) {
      return std::unexpected(
          error{error_kind::protocol, "decompressed response exceeds max_response_bytes"});
    }
    out.append(buffer.data(), produced);
    if (stream.avail_in == 0 && offset >= input.size() && ret != Z_STREAM_END && produced == 0) {
      return std::unexpected(error{error_kind::decode, "truncated compressed response"});
    }
  }
  return out;
#else
  (void)input;
  (void)max_output;
  return std::unexpected(error{error_kind::unsupported_feature, "gzip support not built"});
#endif
}

}  // namespace llm::detail
