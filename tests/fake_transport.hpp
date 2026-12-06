#pragma once
#include <chrono>
#include <deque>
#include <llm/transport.hpp>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
namespace test {
struct scripted_response {
  llm::http_response_head head;
  std::string body;
  std::vector<std::string> chunks;
  std::optional<llm::error> transport_error;
  std::chrono::milliseconds delay{};  // stall before answering, to drive timeout logic
  bool pace = false;  // yield to the event loop between stream chunks, like real network reads do
};
class fake_transport final : public llm::http_transport {
 public:
  std::vector<llm::http_request> requests;
  std::deque<scripted_response> responses;
  void push_json(std::string body, int status = 200);
  void push_stream(std::vector<std::string> chunks, int status = 200, bool pace = false);
  void push_error(llm::error err, std::chrono::milliseconds delay = {});
  llm::task<llm::result<llm::http_response>> execute(llm::http_request request) override;
  llm::task<llm::result<llm::http_response>> execute_stream(
      llm::http_request request,
      std::move_only_function<void(llm::http_response_head const&)> on_head,
      llm::http_stream_sink on_chunk) override;

 private:
  std::mutex mutex_;
};
}  // namespace test
