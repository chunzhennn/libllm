#include "test_framework.hpp"

#include "fake_transport.hpp"

#include <llm/llm.hpp>
#include <nlohmann/json.hpp>

TEST(anthropic_validation_and_auth) {
  auto tp = std::make_shared<test::fake_transport>();
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  auto ep = llm::endpoint::anthropic("secret");
  ep.base_url = "http://localhost/v1";
  llm::client c(ep, opts);

  llm::generate_request req;
  req.model = "m";
  req.messages = {llm::msg::user("hi")};
  auto missing = llm::sync_wait(c.generate(req));
  CHECK(!missing.has_value());
  CHECK(missing.error().kind == llm::error_kind::invalid_request);
  CHECK(tp->requests.empty());

  // stop_sequence: null must not throw!
  tp->push_json(
      R"({"id":"m1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":1}})");
  req.options.max_tokens = 10;
  auto r = llm::sync_wait(c.generate(std::move(req)));
  CHECK(r.has_value());
  bool api_key = false;
  bool version = false;
  for (auto const& h : tp->requests[0].headers) {
    if (h.name == "x-api-key" && h.value == "secret") {
      api_key = true;
    }
    if (h.name == "anthropic-version") {
      version = true;
    }
  }
  CHECK(api_key);
  CHECK(version);
}

TEST(anthropic_signature_stream) {
  auto tp = std::make_shared<test::fake_transport>();
  auto ep = llm::endpoint::anthropic("secret");
  ep.base_url = "http://localhost/v1";
  std::string sse =
      "event: message_start\ndata: "
      "{\"message\":{\"id\":\"a1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"m\","
      "\"content\":[],\"usage\":{\"input_tokens\":2,\"output_tokens\":0}}}\n\n"
      "event: content_block_start\ndata: "
      "{\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n"
      "event: content_block_delta\ndata: "
      "{\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"think\"}}\n\n"
      "event: content_block_delta\ndata: "
      "{\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"sig\"}}\n\n"
      "event: content_block_stop\ndata: {\"index\":0}\n\n"
      "event: content_block_start\ndata: "
      "{\"index\":1,\"content_block\":{\"type\":\"redacted_thinking\",\"data\":\"enc_blob\"}}\n\n"
      "event: content_block_stop\ndata: {\"index\":1}\n\n"
      "event: content_block_start\ndata: "
      "{\"index\":2,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"
      "event: ping\ndata: {\"type\":\"ping\"}\n\n"
      "event: content_block_delta\ndata: "
      "{\"index\":2,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n"
      "event: message_delta\ndata: "
      "{\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_"
      "tokens\":2}}\n\n"
      "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
  tp->push_stream({sse.substr(0, 40), sse.substr(40)});
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  llm::client c(ep, opts);

  llm::generate_request req;
  req.model = "m";
  req.messages = {llm::msg::user("hi")};
  req.options.max_tokens = 10;
  auto r = llm::sync_wait(c.stream(std::move(req), [](llm::stream_event const&) {}));
  CHECK(r.has_value());
  if (r) {
    CHECK_EQ(r->text(), "ok");
    CHECK_EQ(r->message.parts.size(), std::size_t{3});
    auto const* rp = std::get_if<llm::reasoning_part>(&r->message.parts[0]);
    auto const* redacted = std::get_if<llm::reasoning_part>(&r->message.parts[1]);
    CHECK(rp != nullptr);
    CHECK(redacted != nullptr);
    if (rp) {
      CHECK_EQ(rp->text, "think");
      CHECK_EQ(rp->signature, "sig");
    }
    if (redacted) {
      CHECK(redacted->redacted);
      CHECK_EQ(redacted->signature, "enc_blob");
    }
  }
}

TEST(anthropic_wire_image_tool_and_cache) {
  auto tp = std::make_shared<test::fake_transport>();
  tp->push_json(
      R"({"id":"m2","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}})");
  auto ep = llm::endpoint::anthropic("k");
  ep.base_url = "http://localhost/v1";
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  llm::client c(ep, opts);

  llm::generate_request req;
  req.model = "m";
  req.system = "sys";
  req.options.max_tokens = 32;
  req.options.anthropic.cache_system = true;
  req.messages = {
      llm::msg::user({llm::part::text("look"), llm::part::image_base64("image/png", "aGVsbG8=")})};
  std::vector<llm::tool> tools{
      llm::tool{.name = "lookup", .description = "d", .parameters = llm::json{{"type", "object"}}}};
  req.tools = std::move(tools);
  req.options.anthropic.cache_tools = true;
  auto r = llm::sync_wait(c.generate(req));
  CHECK(r.has_value());
  auto b = nlohmann::json::parse(tp->requests[0].body);
  CHECK(b["system"].is_array());
  CHECK_EQ(b["system"][0]["cache_control"]["type"], "ephemeral");
  CHECK_EQ(b["messages"][0]["content"][1]["type"], "image");
  CHECK_EQ(b["messages"][0]["content"][1]["source"]["type"], "base64");
  CHECK_EQ(b["tools"][0]["input_schema"]["type"], "object");
  CHECK_EQ(b["tools"][0]["cache_control"]["type"], "ephemeral");
}

TEST(anthropic_native_and_alternation) {
  auto tp = std::make_shared<test::fake_transport>();
  auto ep = llm::endpoint::anthropic("k");
  ep.base_url = "http://localhost/v1";
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  llm::client c(ep, opts);

  // 1) Adjacent tool_result + user messages must merge into a single "user" message
  tp->push_json(
      R"({"id":"m3","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"done"}],"stop_reason":"end_turn"})");
  llm::generate_request req;
  req.model = "m";
  req.options.max_tokens = 32;
  req.messages = {
      llm::msg::user("q"),
      llm::msg::assistant({llm::part::tool_call("t1", "f", llm::json{{"a", 1}})}),
      llm::msg::tool_result("t1", "f", std::string{"r1"}),
      llm::msg::tool_result("t2", "f", std::string{"r2"}, true),
      llm::msg::user("follow-up"),
  };
  auto r = llm::sync_wait(c.generate(req));
  CHECK(r.has_value());
  auto b = nlohmann::json::parse(tp->requests.back().body);
  CHECK_EQ(b["messages"].size(), std::size_t{3});
  CHECK_EQ(b["messages"][2]["role"], "user");
  CHECK_EQ(b["messages"][2]["content"].size(), std::size_t{3});

  // 2) Invalid JSON in tool_call_part.arguments_json must return serialization error
  llm::generate_request bad_tc;
  bad_tc.model = "m";
  bad_tc.options.max_tokens = 32;
  bad_tc.messages = {
      llm::msg::assistant({llm::tool_call_part{.id = "1", .name = "f", .arguments_json = "{bad"}})};
  auto bad_res = llm::sync_wait(c.generate(bad_tc));
  CHECK(!bad_res.has_value());
  CHECK(bad_res.error().kind == llm::error_kind::serialization);

  // 3) Native client_view stream emits genuine message_start and message_stop, beta header sent
  tp->push_stream({
      "event: message_start\ndata: "
      "{\"message\":{\"id\":\"na1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"m\","
      "\"content\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n"
      "event: content_block_start\ndata: "
      "{\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"
      "event: content_block_delta\ndata: "
      "{\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n"
      "event: message_delta\ndata: "
      "{\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n"
      "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
  });
  llm::proto::anthropic::request nreq;
  nreq.model = "m";
  nreq.max_tokens = 64;
  nreq.beta_headers = std::vector<std::string>{"token-efficient-tools-2025-02-19"};
  nreq.messages.push_back(llm::proto::anthropic::message{
      .role = "user",
      .content = {llm::proto::anthropic::text_block{
          .text = "cached", .cache = llm::proto::anthropic::cache_control{}}},
  });
  bool saw_start = false;
  bool saw_stop = false;
  auto nr = llm::sync_wait(
      c.anthropic(ep).create_stream(std::move(nreq), [&](llm::proto::anthropic::event const& ev) {
        if (std::holds_alternative<llm::proto::anthropic::events::message_start>(ev)) {
          saw_start = true;
        }
        if (std::holds_alternative<llm::proto::anthropic::events::message_stop>(ev)) {
          saw_stop = true;
        }
      }));
  CHECK(nr.has_value());
  CHECK(saw_start);
  CHECK(saw_stop);
  bool saw_beta = false;
  for (auto const& h : tp->requests.back().headers) {
    if (h.name == "anthropic-beta") {
      saw_beta = true;
    }
  }
  CHECK(saw_beta);
}
