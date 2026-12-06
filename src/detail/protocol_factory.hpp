#pragma once
#include <llm/protocol/adapter.hpp>
#include <memory>
namespace llm::detail {
[[nodiscard]] std::shared_ptr<protocol_adapter> make_openai_chat_adapter();
[[nodiscard]] std::shared_ptr<protocol_adapter> make_openai_responses_adapter();
[[nodiscard]] std::shared_ptr<protocol_adapter> make_anthropic_adapter();
[[nodiscard]] std::shared_ptr<protocol_adapter> make_gemini_adapter();
}  // namespace llm::detail
