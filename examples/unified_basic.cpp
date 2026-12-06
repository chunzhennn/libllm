#include <cstdlib>
#include <iostream>
#include <llm/llm.hpp>
int main() {
  auto const* key = std::getenv("OPENROUTER_API_KEY");
  if (key == nullptr || *key == '\0') {
    std::cerr << "set OPENROUTER_API_KEY\n";
    return 2;
  }
  llm::endpoint ep = llm::endpoint::openrouter(key);
  llm::client_options opts;
  opts.retry.max_retries = 2;
  llm::client client(ep, opts);
  auto handle = client.model(ep, llm::protocol_kind::openai_chat, "google/gemma-3-12b-it");
  llm::generate_request request;
  request.messages = {llm::msg::system("Be concise."),
                      llm::msg::user("Explain C++ coroutines in one sentence.")};
  request.options.max_tokens = 128;
  request.options.temperature = 0.2;
  auto result =
      llm::sync_wait(handle.stream(std::move(request), [](llm::stream_event const& event) {
        if (auto const* delta = std::get_if<llm::stream_events::text_delta>(&event))
          std::cout << delta->delta << std::flush;
      }));
  if (!result) {
    std::cerr << "\nerror: " << result.error().message << '\n';
    return 1;
  }
  std::cout << '\n';
}
