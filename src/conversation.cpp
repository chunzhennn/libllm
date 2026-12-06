#include <llm/conversation.hpp>

#include <utility>

namespace llm {

void conversation::add_user(std::string text) {
  messages_.push_back(msg::user(std::move(text)));
}

void conversation::add_user(std::vector<content_part> parts) {
  messages_.push_back(msg::user(std::move(parts)));
}

void conversation::add_assistant(response const& resp) {
  messages_.push_back(resp.message);
}

void conversation::add_tool_result(std::string call_id, std::string tool_name, std::string output,
                                   bool is_error) {
  messages_.push_back(
      msg::tool_result(std::move(call_id), std::move(tool_name), std::move(output), is_error));
}

void conversation::add_tool_result(std::string call_id, std::string tool_name, json output,
                                   bool is_error) {
  messages_.push_back(
      msg::tool_result(std::move(call_id), std::move(tool_name), std::move(output), is_error));
}

generate_request conversation::to_request(generate_options options) const {
  generate_request req;
  if (system_) {
    req.system = *system_;
  }
  req.messages = messages_;
  req.options = std::move(options);
  return req;
}

}  // namespace llm
