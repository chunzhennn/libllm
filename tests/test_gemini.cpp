#include "test_framework.hpp"

#include "fake_transport.hpp"

#include <llm/llm.hpp>
#include <nlohmann/json.hpp>

TEST(gemini_validation_and_path) {
  auto tp = std::make_shared<test::fake_transport>();
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  auto ep = llm::endpoint::gemini("secret");
  ep.base_url = "http://localhost/v1beta";
  llm::client c(ep, opts);

  llm::generate_request req;
  req.model = "gemini-test";
  req.messages = {llm::msg::tool_result(std::string{"c1"}, std::string{}, std::string{"x"})};
  auto bad = llm::sync_wait(c.generate(req));
  CHECK(!bad.has_value());
  CHECK(bad.error().kind == llm::error_kind::invalid_request);
  CHECK(tp->requests.empty());

  // Illegal model path characters rejected locally
  req.model = "bad?model#x";
  req.messages = {llm::msg::user("hi")};
  auto bad_model = llm::sync_wait(c.generate(req));
  CHECK(!bad_model.has_value());
  CHECK(bad_model.error().kind == llm::error_kind::invalid_request);

  tp->push_json(
      R"({"responseId":"g1","modelVersion":"gemini-test","candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2}})");
  req.model = "gemini-test";
  auto r = llm::sync_wait(c.generate(std::move(req)));
  CHECK(r.has_value());
  CHECK_EQ(tp->requests[0].url, "http://localhost/v1beta/models/gemini-test:generateContent");
}

TEST(gemini_sse_function_and_usage) {
  auto tp = std::make_shared<test::fake_transport>();
  auto ep = llm::endpoint::gemini("secret");
  ep.base_url = "http://localhost/v1beta";
  std::string sse =
      "data: "
      "{\"responseId\":\"g1\",\"modelVersion\":\"gemini-2.5\",\"candidates\":[{\"index\":0,"
      "\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"hmm\",\"thought\":true,"
      "\"thoughtSignature\":\"tsig1\"}]},\"finishReason\":null}],\"usageMetadata\":{"
      "\"promptTokenCount\":1,\"candidatesTokenCount\":1,\"totalTokenCount\":2}}\n\n"
      "data: "
      "{\"responseId\":\"g1\",\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\","
      "\"parts\":[{\"text\":\"ok\"},{\"functionCall\":{\"name\":\"lookup\",\"args\":{\"x\":1}},"
      "\"thoughtSignature\":\"sig\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{"
      "\"promptTokenCount\":1,\"candidatesTokenCount\":2,\"totalTokenCount\":3}}\n\n";
  tp->push_stream({sse.substr(0, 45), sse.substr(45)});
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  llm::client c(ep, opts);

  llm::generate_request req;
  req.model = "g";
  req.messages = {llm::msg::user("hi")};
  bool saw_start = false;
  auto r = llm::sync_wait(c.stream(std::move(req), [&](llm::stream_event const& ev) {
    if (std::holds_alternative<llm::stream_events::message_start>(ev)) {
      saw_start = true;
    }
  }));
  CHECK(r.has_value());
  CHECK(saw_start);
  if (r) {
    CHECK_EQ(r->text(), "ok");
    CHECK_EQ(r->reasoning_text(), "hmm");
    CHECK(r->has_tool_calls());
    CHECK_EQ(r->usage.total_tokens, 3);
    auto const* rp = std::get_if<llm::reasoning_part>(&r->message.parts[0]);
    CHECK(rp != nullptr && rp->signature == "tsig1");
    auto calls = r->tool_calls();
    if (!calls.empty()) {
      CHECK_EQ(calls[0]->id, "gemini_call_0");
      CHECK_EQ(calls[0]->thought_signature, "sig");
    }
  }
}

TEST(gemini_wire_tool_result_and_auth) {
  auto tp = std::make_shared<test::fake_transport>();
  tp->push_json(
      R"({"responseId":"g2","candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2}})");
  auto ep = llm::endpoint::gemini("secret");
  ep.base_url = "http://localhost/v1beta";
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  llm::client c(ep, opts);

  llm::generate_request req;
  req.model = "models/g";
  req.messages = {llm::msg::tool_result("c1", "lookup", llm::json{{"value", 3}})};
  auto r = llm::sync_wait(c.generate(req));
  CHECK(r.has_value());
  CHECK_EQ(tp->requests[0].url, "http://localhost/v1beta/models/g:generateContent");
  bool key = false;
  for (auto const& h : tp->requests[0].headers) {
    if (h.name == "x-goog-api-key" && h.value == "secret") {
      key = true;
    }
  }
  CHECK(key);
  auto b = nlohmann::json::parse(tp->requests[0].body);
  CHECK_EQ(b["contents"][0]["parts"][0]["functionResponse"]["name"], "lookup");
  CHECK_EQ(b["contents"][0]["parts"][0]["functionResponse"]["response"]["value"], 3);
}

TEST(gemini_native_and_filter) {
  auto tp = std::make_shared<test::fake_transport>();
  auto ep = llm::endpoint::gemini("secret");
  ep.base_url = "http://localhost/v1beta";
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  llm::client c(ep, opts);

  // 1) Unary promptFeedback.blockReason with empty candidates -> error_kind::content_filtered
  tp->push_json(R"({"promptFeedback":{"blockReason":"SAFETY"}})");
  llm::generate_request blocked_req;
  blocked_req.model = "g";
  blocked_req.messages = {llm::msg::user("bad")};
  auto blocked = llm::sync_wait(c.generate(blocked_req));
  CHECK(!blocked.has_value());
  CHECK(blocked.error().kind == llm::error_kind::content_filtered);

  // 2) Native client_view preserves BOTH response_mime_type AND response_json_schema +
  // google_search_tool
  tp->push_json(
      R"({"responseId":"g3","candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"{\"a\":1}"}]},"finishReason":"STOP"}]})");
  llm::proto::gemini::request nreq;
  nreq.model = "gemini-2.5-flash";
  nreq.contents.push_back(llm::proto::gemini::content{
      .role = "user", .parts = {llm::proto::gemini::text_part{.text = "json"}}});
  nreq.generation.response_mime_type = std::string{"application/json"};
  nreq.generation.response_json_schema = llm::json{{"type", "object"}};
  nreq.tools = std::vector<llm::proto::gemini::tool_def>{llm::proto::gemini::google_search_tool{}};
  nreq.safety_settings =
      std::vector<llm::gemini_safety_setting>{{"HARM_CATEGORY_HARASSMENT", "BLOCK_ONLY_HIGH"}};

  auto nr = llm::sync_wait(c.gemini(ep).generate_content(std::move(nreq)));
  CHECK(nr.has_value());
  auto nb = nlohmann::json::parse(tp->requests.back().body);
  CHECK_EQ(nb["generationConfig"]["responseMimeType"], "application/json");
  CHECK_EQ(nb["generationConfig"]["responseJsonSchema"]["type"], "object");
  CHECK(nb["tools"][0].contains("googleSearch"));
  CHECK_EQ(nb["safetySettings"][0]["category"], "HARM_CATEGORY_HARASSMENT");
}
