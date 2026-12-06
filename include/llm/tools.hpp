#pragma once

#include <llm/async.hpp>
#include <llm/error.hpp>
#include <llm/types.hpp>

#include <functional>
#include <map>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace llm {

/// Lightweight tool schema registry and concurrent dispatcher.
class tool_registry {
 public:
  using sync_handler = std::move_only_function<result<json>(json const&) const>;
  using async_handler = std::move_only_function<task<result<json>>(json const&) const>;
  using handler = std::variant<sync_handler, async_handler>;

  void register_tool(tool schema, handler fn);
  void register_sync(tool schema, sync_handler fn);
  void register_async(tool schema, async_handler fn);

  [[nodiscard]] std::vector<tool> schemas() const;
  [[nodiscard]] task<message> dispatch(tool_call_part const& call) const;
  [[nodiscard]] task<std::vector<message>> dispatch_all(
      std::span<tool_call_part const* const> calls) const;

 private:
  struct entry {
    tool schema;
    handler fn;
  };
  std::map<std::string, entry> tools_;
};

}  // namespace llm
