#include "fake_transport.hpp"
#include "stream_recorder.hpp"
#include "test_framework.hpp"

#include <llm/llm.hpp>

#include <memory>
#include <string>
#include <vector>

namespace {

llm::client make_client(std::shared_ptr<test::fake_transport>& tp, llm::endpoint ep) {
  tp = std::make_shared<test::fake_transport>();
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  return llm::client(std::move(ep), opts);
}

llm::generate_request basic(std::string model = "m") {
  llm::generate_request req;
  req.model = std::move(model);
  req.messages = {llm::msg::user("hi")};
  req.options.max_tokens = 16;  // Anthropic requires it
  return req;
}

}  // namespace

TEST(stream_anthropic_unified_matches_native) {
  std::string sse =
      "event: message_start\ndata: "
      "{\"type\":\"message_start\",\"message\":{\"id\":\"a1\",\"type\":\"message\",\"role\":"
      "\"assistant\",\"model\":\"m\",\"content\":[],\"usage\":{\"input_tokens\":10,\"output_"
      "tokens\":"
      "1,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":0}}}\n\n"
      "event: content_block_start\ndata: "
      "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\","
      "\"thinking\":\"\"}}\n\n"
      "event: content_block_delta\ndata: "
      "{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\","
      "\"thinking\":\"hmm\"}}\n\n"
      "event: content_block_delta\ndata: "
      "{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\","
      "\"signature\":\"sig\"}}\n\n"
      "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
      "event: content_block_start\ndata: "
      "{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\","
      "\"text\":\"\"}}\n\n"
      "event: content_block_delta\ndata: "
      "{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\","
      "\"text\":\"ok\"}}\n\n"
      "event: ping\ndata: {\"type\":\"ping\"}\n\n"
      "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n"
      "event: content_block_start\ndata: "
      "{\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\","
      "\"id\":\"toolu_1\",\"name\":\"lookup\",\"input\":{}}}\n\n"
      "event: content_block_delta\ndata: "
      "{\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\","
      "\"partial_json\":\"{\\\"x\\\":\"}}\n\n"
      "event: content_block_delta\ndata: "
      "{\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\","
      "\"partial_json\":\"1}\"}}\n\n"
      "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":2}\n\n"
      "event: message_delta\ndata: "
      "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":"
      "null},\"usage\":{\"output_tokens\":9,\"cache_creation_input_tokens\":7,"
      "\"cache_read_input_tokens\":3}}\n\n"
      "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

  auto ep = llm::endpoint::anthropic("k");
  ep.base_url = "http://localhost/v1";
  std::shared_ptr<test::fake_transport> tp;
  llm::client c = make_client(tp, ep);

  test::recorder rec;
  tp->push_stream({sse.substr(0, 300), sse.substr(300)});
  auto unified = llm::sync_wait(c.stream(basic(), rec.ref()));
  CHECK(unified.has_value());
  if (unified) {
    test::expect_log(
        rec.log,
        {"message_start:m", "vendor_event:content_block_start", "reasoning_delta:0:0:hmm",
         "reasoning_delta:0:0:+sig", "vendor_event:content_block_stop",
         "vendor_event:content_block_start", "text_delta:0:1:ok", "vendor_event:content_block_stop",
         "tool_call_start:0:2:lookup:toolu_1",
         "tool_call_delta:0:2:{\"x\":", "tool_call_delta:0:2:1}", "tool_call_done:0:2:{\"x\":1}",
         "usage_update", "message_finish:0:tool_calls", "vendor_event:message_stop"});
    // Cache tokens that Anthropic reports in message_delta.usage must survive the unified stream.
    CHECK_EQ(unified->usage.cache_read_tokens, std::int64_t{3});
    CHECK_EQ(unified->usage.cache_write_tokens, std::int64_t{7});
    CHECK_EQ(unified->usage.output_tokens, std::int64_t{9});
    CHECK_EQ(unified->finish_reason, llm::stop_reason::tool_calls);
    CHECK_EQ(unified->tool_calls().size(), std::size_t{1});
  }

  // The native stream over the same bytes reports the same numbers.
  tp->push_stream({sse});
  llm::proto::anthropic::request nreq;
  nreq.model = "m";
  nreq.max_tokens = 16;
  nreq.messages.push_back(llm::proto::anthropic::message{
      .role = "user", .content = {llm::proto::anthropic::text_block{"hi"}}});
  int native_events = 0;
  auto native = llm::sync_wait(c.anthropic(ep).create_stream(
      std::move(nreq), [&](llm::proto::anthropic::event const&) { ++native_events; }));
  CHECK(native.has_value());
  if (native) {
    CHECK_EQ(native_events, 15);
    CHECK_EQ(native->usage.cache_read_input_tokens, std::int64_t{3});
    CHECK_EQ(native->usage.cache_creation_input_tokens, std::int64_t{7});
    CHECK_EQ(native->stop, llm::stop_reason::tool_calls);
    CHECK_EQ(native->content.size(), std::size_t{3});
  }
}

TEST(stream_responses_indexes_vendor_events_and_tool_done_fallback) {
  std::string sse =
      "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"m\"}}\n\n"
      "data: "
      "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":"
      "\"reasoning\","
      "\"id\":\"rs_1\"}}\n\n"
      "data: "
      "{\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":0,\"summary_index\":0,"
      "\"delta\":\"think\"}\n\n"
      "data: "
      "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"reasoning\","
      "\"id\":\"rs_1\",\"summary\":[]}}\n\n"
      "data: "
      "{\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"type\":\"message\","
      "\"id\":\"msg_1\",\"role\":\"assistant\",\"content\":[]}}\n\n"
      "data: "
      "{\"type\":\"response.content_part.added\",\"output_index\":1,\"content_index\":0,"
      "\"part\":{\"type\":\"output_text\",\"text\":\"\"}}\n\n"
      "data: "
      "{\"type\":\"response.output_text.delta\",\"output_index\":1,\"content_index\":0,"
      "\"delta\":\"hi\"}\n\n"
      "data: "
      "{\"type\":\"response.output_item.added\",\"output_index\":2,\"item\":{\"type\":"
      "\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"f\"}}\n\n"
      "data: "
      "{\"type\":\"response.function_call_arguments.delta\",\"output_index\":2,\"item_id\":"
      "\"fc_1\",\"delta\":\"{\\\"a\\\":\"}\n\n"
      "data: "
      "{\"type\":\"response.function_call_arguments.delta\",\"output_index\":2,\"item_id\":"
      "\"fc_1\",\"delta\":\"1}\"}\n\n"
      "data: "
      "{\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"m\",\"status\":"
      "\"completed\",\"output\":[{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_"
      "1\","
      "\"name\":\"f\",\"arguments\":\"{\\\"a\\\":1}\"}],\"usage\":{\"input_tokens\":3,"
      "\"output_tokens\":4,\"total_tokens\":7}}}\n\n";

  auto ep = llm::endpoint::openai_compatible("http://localhost/v1", "k");
  ep.default_protocol = llm::protocol_kind::openai_responses;
  std::shared_ptr<test::fake_transport> tp;
  llm::client c = make_client(tp, ep);

  test::recorder rec;
  tp->push_stream({sse});
  // No ".done" events and no "[DONE]": the tool call announced in this stream must still be
  // completed, and choice_index must stay 0 while part_index is the output_index.
  auto unified = llm::sync_wait(c.stream(basic(), rec.ref()));
  CHECK(unified.has_value());
  if (unified) {
    test::expect_log(
        rec.log,
        {"message_start:m", "reasoning_delta:0:0:think", "vendor_event:response.output_item.added",
         "vendor_event:response.content_part.added", "text_delta:0:1:hi",
         "tool_call_start:0:2:f:call_1", "tool_call_delta:0:2:{\"a\":", "tool_call_delta:0:2:1}",
         "tool_call_done:0:2:{\"a\":1}", "usage_update", "message_finish:0:tool_calls"});
    CHECK(unified->has_tool_calls());
    CHECK_EQ(unified->usage.total_tokens, std::int64_t{7});
  }
}

TEST(stream_gemini_parts_vendor_events_and_usage) {
  std::string sse =
      "data: "
      "{\"responseId\":\"g1\",\"modelVersion\":\"gemini-3\",\"candidates\":[{\"index\":0,"
      "\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"hmm\",\"thought\":true,"
      "\"thoughtSignature\":\"ts\"}]}}]}\n\n"
      "data: "
      "{\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":"
      "{\"name\":\"lookup\",\"args\":{\"x\":1}}},{\"inlineData\":{\"mimeType\":\"image/png\","
      "\"data\":\"AAA\"}},{\"text\":\"ok\"}]}}]}\n\n"
      "data: "
      "{\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"!\","
      "\"thoughtSignature\":\"sig\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{"
      "\"promptTokenCount\":1,\"candidatesTokenCount\":2,\"totalTokenCount\":3}}\n\n";

  auto ep = llm::endpoint::gemini("k");
  ep.base_url = "http://localhost/v1beta";
  std::shared_ptr<test::fake_transport> tp;
  llm::client c = make_client(tp, ep);

  test::recorder rec;
  tp->push_stream({sse.substr(0, 200), sse.substr(200)});
  auto unified = llm::sync_wait(c.stream(basic("g"), rec.ref()));
  CHECK(unified.has_value());
  if (unified) {
    test::expect_log(rec.log,
                     {"message_start:gemini-3", "reasoning_delta:0:0:hmm+sig",
                      "tool_call_start:0:0:lookup:gemini_call_0", "tool_call_done:0:0:{\"x\":1}",
                      "vendor_event:inlineData", "text_delta:0:0:ok", "usage_update",
                      "text_delta:0:0:!", "message_finish:0:tool_calls"});
    CHECK_EQ(unified->usage.total_tokens, std::int64_t{3});
    CHECK_EQ(unified->text(), std::string{"ok!"});
    CHECK_EQ(unified->tool_calls().size(), std::size_t{1});
  }
}

TEST(unified_finish_reason_of_truncated_tool_calls) {
  struct Case {
    const char* name;
    llm::protocol_kind proto;
    const char* body;
    llm::stop_reason want;
  };
  // A tool call that hit the token limit keeps its native reason on every protocol.
  Case cases[] = {
      {"chat", llm::protocol_kind::openai_chat,
       R"({"choices":[{"index":0,"finish_reason":"length","message":{"content":null,"tool_calls":[{"id":"c1","function":{"name":"f","arguments":"{"}}]}}]})",
       llm::stop_reason::length},
      {"responses", llm::protocol_kind::openai_responses,
       R"({"id":"r","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"function_call","call_id":"c1","name":"f","arguments":"{"}]})",
       llm::stop_reason::length},
      {"anthropic", llm::protocol_kind::anthropic,
       R"({"id":"m","type":"message","content":[{"type":"tool_use","id":"c1","name":"f","input":{}}],"stop_reason":"max_tokens"})",
       llm::stop_reason::length},
      {"gemini", llm::protocol_kind::gemini,
       R"({"candidates":[{"index":0,"content":{"parts":[{"functionCall":{"name":"f","args":{}}}]},"finishReason":"MAX_TOKENS"}]})",
       llm::stop_reason::length},
      // ... while a normal stop that happens to contain a tool call is reported as tool_calls.
      {"chat-stop", llm::protocol_kind::openai_chat,
       R"({"choices":[{"index":0,"finish_reason":"stop","message":{"content":null,"tool_calls":[{"id":"c1","function":{"name":"f","arguments":"{}"}}]}}]})",
       llm::stop_reason::tool_calls},
      {"anthropic-end_turn", llm::protocol_kind::anthropic,
       R"({"id":"m","type":"message","content":[{"type":"tool_use","id":"c1","name":"f","input":{}}],"stop_reason":"end_turn"})",
       llm::stop_reason::tool_calls},
  };
  for (auto const& k : cases) {
    auto ep = llm::endpoint::openai_compatible("http://localhost/v1", "k");
    ep.default_protocol = k.proto;
    std::shared_ptr<test::fake_transport> tp;
    llm::client c = make_client(tp, ep);
    tp->push_json(k.body);
    auto r = llm::sync_wait(c.generate(basic()));
    CHECK(r.has_value());
    if (r) {
      CHECK_EQ(r->finish_reason, k.want);
      CHECK(r->has_tool_calls());
    } else {
      std::cerr << "  case " << k.name << ": " << r.error().message << '\n';
    }
  }
}

TEST(stream_collect_stop_returns_partial_response) {
  std::vector<std::string> chunks = {
      "data: {\"id\":\"s1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":"
      "\"a\"},\"finish_reason\":null}]}\n\n",
      "data: {\"id\":\"s1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":"
      "\"b\"},\"finish_reason\":null}]}\n\n",
      "data: {\"id\":\"s1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":"
      "\"c\"},\"finish_reason\":\"stop\"}]}\n\n",
      "data: [DONE]\n\n",
  };
  auto ep = llm::endpoint::openai_compatible("http://localhost/v1", "k");
  std::shared_ptr<test::fake_transport> tp;
  llm::client c = make_client(tp, ep);

  // Stopping early is a decision by the consumer, not an error: collect() returns what it got.
  // (The stream is paced like a real one; frames that arrive before the stop is noticed are
  // included in the aggregate, so an unpaced fake stream would simply deliver everything.)
  tp->push_stream(chunks, 200, /*pace=*/true);
  int seen = 0;
  auto unified = llm::sync_wait(c.stream(basic(), [&](llm::stream_event const& ev) {
    if (std::holds_alternative<llm::stream_events::text_delta>(ev) && ++seen == 2) {
      return llm::stream_control::stop_stream;
    }
    return llm::stream_control::continue_stream;
  }));
  CHECK(unified.has_value());
  if (unified) {
    CHECK_EQ(unified->text(), std::string{"ab"});
    CHECK_EQ(unified->finish_reason, llm::stop_reason::none);
  }

  tp->push_stream(chunks, 200, /*pace=*/true);
  seen = 0;
  llm::proto::openai_chat::request nreq;
  nreq.model = "m";
  nreq.messages.push_back(
      llm::proto::openai_chat::chat_message{.role = llm::role::user, .content = std::string{"hi"}});
  auto native = llm::sync_wait(c.openai_chat(ep).create_stream(
      std::move(nreq), [&](llm::proto::openai_chat::chunk const& ck) {
        for (auto const& ch : ck.choices) {
          if (ch.content && ++seen == 2) {
            return llm::stream_control::stop_stream;
          }
        }
        return llm::stream_control::continue_stream;
      }));
  CHECK(native.has_value());
  if (native) {
    CHECK_EQ(native->choices.size(), std::size_t{1});
    if (!native->choices.empty()) {
      auto const* text = std::get_if<std::string>(&native->choices[0].message.content);
      CHECK(text != nullptr);
      if (text) {
        CHECK_EQ(*text, std::string{"ab"});
      }
      CHECK(native->choices[0].finish_reason.empty());
    }
  }

  // An explicit cancel() still surfaces as an error.
  tp->push_stream(chunks, 200, /*pace=*/true);
  auto cancelled = llm::sync_wait([&]() -> llm::task<llm::result<llm::response>> {
    auto stream_result = co_await c.stream(basic());
    if (!stream_result) {
      co_return std::unexpected(stream_result.error());
    }
    co_await stream_result->next();  // message_start
    stream_result->cancel();
    co_return co_await stream_result->finish();
  }());
  CHECK(!cancelled.has_value());
  CHECK(cancelled.error().kind == llm::error_kind::cancelled);
}
