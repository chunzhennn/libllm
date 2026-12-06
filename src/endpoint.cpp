#include <llm/endpoint.hpp>

#include <utility>

namespace llm {

std::string_view to_string(protocol_kind kind) noexcept {
  switch (kind) {
    case protocol_kind::openai_chat:
      return "openai_chat";
    case protocol_kind::openai_responses:
      return "openai_responses";
    case protocol_kind::anthropic:
      return "anthropic";
    case protocol_kind::gemini:
      return "gemini";
  }
  return "unknown";
}

endpoint endpoint::openrouter(std::string api_key) {
  endpoint ep;
  ep.base_url = "https://openrouter.ai/api/v1";
  ep.auth = auth::bearer{std::move(api_key)};
  ep.dialect.openrouter_extensions = true;
  ep.dialect.responses_stateless_default = true;
  return ep;
}

endpoint endpoint::openai(std::string api_key) {
  endpoint ep;
  ep.base_url = "https://api.openai.com/v1";
  ep.default_protocol = protocol_kind::openai_responses;
  ep.auth = auth::bearer{std::move(api_key)};
  return ep;
}

endpoint endpoint::anthropic(std::string api_key, std::string version) {
  endpoint ep;
  ep.base_url = "https://api.anthropic.com/v1";
  ep.default_protocol = protocol_kind::anthropic;
  ep.auth = auth::header{"x-api-key", std::move(api_key)};
  ep.default_headers.push_back({"anthropic-version", std::move(version)});
  return ep;
}

endpoint endpoint::gemini(std::string api_key) {
  endpoint ep;
  ep.base_url = "https://generativelanguage.googleapis.com/v1beta";
  ep.default_protocol = protocol_kind::gemini;
  ep.auth = auth::header{"x-goog-api-key", std::move(api_key)};
  return ep;
}

endpoint endpoint::openai_compatible(std::string base_url, std::string api_key) {
  endpoint ep;
  ep.base_url = std::move(base_url);
  if (!api_key.empty()) {
    ep.auth = auth::bearer{std::move(api_key)};
  }
  return ep;
}

}  // namespace llm
