#include "test_framework.hpp"

#include "fake_transport.hpp"

#include <llm/llm.hpp>
#include <nlohmann/json.hpp>

TEST(openai_responses_unified) {
  auto tp = std::make_shared<test::fake_transport>();
  tp->push_json(
      R"({"id":"r1","model":"m","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}})");
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  llm::client c(llm::endpoint::openai_compatible("http://localhost/v1", "k")
                    .with_protocol(llm::protocol_kind::openai_responses),
                opts);
  llm::generate_request req;
  req.model = "m";
  req.messages = {llm::msg::user("hello")};
  auto r = llm::sync_wait(c.generate(std::move(req)));
  CHECK(r.has_value());
  if (r) {
    CHECK_EQ(r->text(), "ok");
  }
  CHECK_EQ(tp->requests[0].url, "http://localhost/v1/responses");
}

TEST(openai_responses_data_only_stream) {
  auto tp = std::make_shared<test::fake_transport>();
  // Test BOTH completed-event stream AND [DONE]-only fallback stream (verifies no duplicate text!)
  std::string sse1 =
      "data: "
      "{\"type\":\"response.created\",\"response\":{\"id\":\"rs\",\"model\":\"m\",\"status\":\"in_"
      "progress\",\"output\":[]}}\n\n"
      "data: "
      "{\"type\":\"response.output_text.delta\",\"delta\":\"ok\",\"output_index\":0,\"content_"
      "index\":0}\n\n"
      "data: "
      "{\"type\":\"response.completed\",\"response\":{\"id\":\"rs\",\"model\":\"m\",\"status\":"
      "\"completed\",\"output_text\":\"ok\",\"output\":[{\"type\":\"message\",\"role\":"
      "\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"ok\"}]}],\"usage\":{\"input_"
      "tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n"
      "data: [DONE]\n\n";
  tp->push_stream({sse1});
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  llm::client c(llm::endpoint::openai_compatible("http://localhost/v1", "k")
                    .with_protocol(llm::protocol_kind::openai_responses),
                opts);

  llm::generate_request req;
  req.model = "m";
  req.messages = {llm::msg::user("hi")};
  std::string delta;
  auto r = llm::sync_wait(c.stream(req, [&](llm::stream_event const& e) {
    if (auto const* t = std::get_if<llm::stream_events::text_delta>(&e)) {
      delta += t->delta;
    }
  }));
  CHECK(r.has_value());
  if (r) {
    CHECK_EQ(r->text(), "ok");
  }
  CHECK_EQ(delta, "ok");

  // Fallback without response.completed (only [DONE] sentinel) must NOT duplicate text
  std::string sse2 =
      "data: {\"type\":\"response.created\",\"response\":{\"id\":\"rs2\",\"model\":\"m\"}}\n\n"
      "data: "
      "{\"type\":\"response.output_text.delta\",\"delta\":\"once\",\"output_index\":0,\"content_"
      "index\":0}\n\n"
      "data: [DONE]\n\n";
  tp->push_stream({sse2});
  auto r2 = llm::sync_wait(c.stream(req, [](llm::stream_event const&) {}));
  CHECK(r2.has_value());
  if (r2) {
    CHECK_EQ(r2->text(), "once");
  }
}

TEST(openai_responses_native_and_ordering) {
  auto tp = std::make_shared<test::fake_transport>();
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  auto ep = llm::endpoint::openrouter("k").with_base_url("http://localhost/v1");
  llm::client c(ep, opts);

  // 1) Multi-turn encrypted reasoning + function_call ordering (reasoning MUST precede
  // function_call)
  tp->push_json(
      R"({"id":"r2","model":"m","status":"completed","output":[{"type":"reasoning","id":"rs_1","encrypted_content":"ENC","summary":[{"type":"summary_text","text":"thought"}]},{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{\"q\":1}"}]})");
  auto model = c.model(ep, llm::protocol_kind::openai_responses, "m");
  llm::generate_request turn1;
  turn1.system = "sys";
  turn1.options.reasoning.effort = llm::reasoning_effort::medium;
  turn1.options.reasoning.include_thoughts = true;
  turn1.messages = {llm::msg::user("go")};
  auto first = llm::sync_wait(model.generate(turn1));
  CHECK(first.has_value());
  if (first) {
    CHECK_EQ(first->message.parts.size(), std::size_t{2});
    CHECK(std::holds_alternative<llm::reasoning_part>(first->message.parts[0]));
    CHECK(std::holds_alternative<llm::tool_call_part>(first->message.parts[1]));
  }

  tp->push_json(
      R"({"id":"r3","model":"m","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"half"}]}]})");
  llm::generate_request turn2;
  turn2.messages = {
      llm::msg::user("go"),
      first->message,
      llm::msg::tool_result("call_1", "lookup", std::string{"42"}),
  };
  auto second = llm::sync_wait(model.generate(turn2));
  CHECK(second.has_value());
  if (second) {
    CHECK(second->finish_reason == llm::stop_reason::length);
  }
  auto b2 = nlohmann::json::parse(tp->requests.back().body);
  CHECK_EQ(b2["store"], false);
  CHECK_EQ(b2["input"][1]["type"], "reasoning");
  CHECK_EQ(b2["input"][1]["encrypted_content"], "ENC");
  CHECK_EQ(b2["input"][2]["type"], "function_call");
  CHECK_EQ(b2["input"][3]["type"], "function_call_output");

  // 2) Native client_view with web_search_tool and typed stream events
  tp->push_stream({
      "event: response.created\ndata: {\"response\":{\"id\":\"rn1\",\"model\":\"m\"}}\n\n"
      "event: response.output_text.delta\ndata: "
      "{\"output_index\":0,\"content_index\":0,\"delta\":\"web\"}\n\n"
      "event: response.completed\ndata: "
      "{\"response\":{\"id\":\"rn1\",\"model\":\"m\",\"status\":\"completed\",\"output\":[{"
      "\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":"
      "\"web\"}]}]}}\n\n",
  });
  llm::proto::openai_responses::request nreq;
  nreq.model = "m";
  nreq.input = std::string{"search"};
  nreq.tools = std::vector<llm::proto::openai_responses::tool_def>{
      llm::proto::openai_responses::web_search_tool{.search_context_size = "medium"},
  };
  bool saw_created = false;
  bool saw_completed = false;
  auto nr = llm::sync_wait(c.openai_responses(ep).create_stream(
      std::move(nreq), [&](llm::proto::openai_responses::event const& ev) {
        if (std::holds_alternative<llm::proto::openai_responses::events::response_created>(ev)) {
          saw_created = true;
        }
        if (std::holds_alternative<llm::proto::openai_responses::events::response_completed>(ev)) {
          saw_completed = true;
        }
      }));
  CHECK(nr.has_value());
  CHECK(saw_created);
  CHECK(saw_completed);
  auto nb = nlohmann::json::parse(tp->requests.back().body);
  CHECK_EQ(nb["tools"][0]["type"], "web_search_preview");
}
