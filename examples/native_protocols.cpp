#include <cstdlib>
#include <iostream>
#include <llm/llm.hpp>
int main() {
  auto const* key = std::getenv("OPENROUTER_API_KEY");
  if (key == nullptr || *key == '\0') {
    std::cerr << "set OPENROUTER_API_KEY\n";
    return 2;
  }
  auto ep = llm::endpoint::openrouter(key);
  llm::client client(ep);
  const std::string model = "google/gemma-3-12b-it";

  llm::proto::openai_chat::request chat;
  chat.model = model;
  llm::proto::openai_chat::chat_message msg;
  msg.role = llm::role::user;
  msg.content = std::string{"Say pong"};
  chat.messages.push_back(std::move(msg));
  chat.max_completion_tokens = 32;
  auto r1 = llm::sync_wait(client.openai_chat(ep).create(std::move(chat)));
  if (r1)
    std::cout << "native chat: " << r1->choices.at(0).message.content.index() << '\n';

  llm::proto::openai_responses::request resp;
  resp.model = model;
  resp.input = std::string{"Say pong"};
  resp.max_output_tokens = 32;
  auto r2 = llm::sync_wait(client.openai_responses(ep).create(std::move(resp)));
  if (r2)
    std::cout << "native responses: " << r2->output_text << '\n';

  llm::proto::anthropic::request anth;
  anth.model = model;
  anth.max_tokens = 32;
  llm::proto::anthropic::native_message am;
  am.role = "user";
  am.content = {llm::proto::anthropic::text_block{"Say pong"}};
  anth.messages.push_back(std::move(am));
  auto r3 = llm::sync_wait(client.anthropic(ep).create(std::move(anth)));
  if (r3)
    std::cout << "native anthropic blocks: " << r3->content.size() << '\n';
}
