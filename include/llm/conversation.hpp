#pragma once
#include <llm/types.hpp>
#include <optional>
#include <string>
#include <vector>
namespace llm {
class conversation {
 public:
  void set_system(std::string system) { system_ = std::move(system); }
  void add_user(std::string text);
  void add_user(std::vector<content_part> parts);
  void add_assistant(response const& resp);
  void add_tool_result(std::string call_id, std::string tool_name, std::string output,
                       bool is_error = false);
  void add_tool_result(std::string call_id, std::string tool_name, json output,
                       bool is_error = false);
  [[nodiscard]] generate_request to_request(generate_options options = {}) const;
  [[nodiscard]] std::vector<message> const& messages() const noexcept { return messages_; }
  void clear() { messages_.clear(); }

 private:
  std::optional<std::string> system_;
  std::vector<message> messages_;
};
}  // namespace llm
