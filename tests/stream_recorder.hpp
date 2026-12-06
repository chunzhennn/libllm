#pragma once
#include "test_framework.hpp"

#include <llm/llm.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace test {

// Turns every unified stream event into one readable line, so a whole event sequence can be
// compared at once.
struct recorder {
  std::vector<std::string> log;

  static std::string pos(std::size_t choice, std::size_t part) {
    return std::to_string(choice) + ":" + std::to_string(part);
  }

  // Handler to pass to client::stream(req, handler).
  [[nodiscard]] auto ref() {
    return [this](llm::stream_event const& ev) { return (*this)(ev); };
  }

  llm::stream_control operator()(llm::stream_event const& ev) {
    using namespace llm::stream_events;
    std::string line;
    llm::match(
        ev, [&](message_start const& v) { line = "message_start:" + v.model; },
        [&](text_delta const& v) {
          line = "text_delta:" + pos(v.choice_index, v.part_index) + ":" + v.delta;
        },
        [&](reasoning_delta const& v) {
          line = "reasoning_delta:" + pos(v.choice_index, v.part_index) + ":" + v.delta;
          if (!v.signature_delta.empty()) {
            line += "+sig";
          }
        },
        [&](tool_call_start const& v) {
          line = "tool_call_start:" + pos(v.choice_index, v.part_index) + ":" + v.name + ":" + v.id;
        },
        [&](tool_call_delta const& v) {
          line = "tool_call_delta:" + pos(v.choice_index, v.part_index) + ":" + v.arguments_delta;
        },
        [&](tool_call_done const& v) {
          line =
              "tool_call_done:" + pos(v.choice_index, v.part_index) + ":" + v.call.arguments_json;
        },
        [&](refusal_delta const& v) {
          line = "refusal_delta:" + pos(v.choice_index, v.part_index) + ":" + v.delta;
        },
        [&](usage_update const&) { line = "usage_update"; },
        [&](message_finish const& v) {
          line = "message_finish:" + std::to_string(v.choice_index) + ":" +
                 std::string{llm::to_string(v.reason)};
        },
        [&](vendor_event const& v) { line = "vendor_event:" + v.type; });
    if (!line.empty()) {
      log.push_back(std::move(line));
    }
    return llm::stream_control::continue_stream;
  }
};

inline void expect_log(std::vector<std::string> const& got, std::vector<std::string> const& want) {
  CHECK_EQ(got.size(), want.size());
  for (std::size_t i = 0; i < got.size() && i < want.size(); ++i) {
    if (got[i] != want[i]) {
      std::cerr << "  event " << i << ": got \"" << got[i] << "\" want \"" << want[i] << "\"\n";
      CHECK(false);
    }
  }
}

}  // namespace test
