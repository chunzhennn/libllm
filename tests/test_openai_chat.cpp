#include "test_framework.hpp"

#include "fake_transport.hpp"
#include "stream_recorder.hpp"

#include <llm/llm.hpp>
#include <nlohmann/json.hpp>

namespace {

llm::generate_request chat_req() {
  llm::generate_request req;
  req.model = "m";
  req.messages = {llm::msg::user("hi")};
  return req;
}

}  // namespace

TEST(openai_chat_unified) {
  auto tp = std::make_shared<test::fake_transport>();
  tp->push_json(
      R"({"id":"c1","model":"m","system_fingerprint":null,"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"hi"}}],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3,"cost":0.001}})");
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  llm::client c(llm::endpoint::openai_compatible("http://localhost/v1", "k"), opts);

  llm::generate_request req;
  req.model = "m";
  req.messages = {llm::msg::user("hello")};
  req.options.max_tokens = 10;
  auto r = llm::sync_wait(c.generate(std::move(req)));
  CHECK(r.has_value());
  if (r) {
    CHECK_EQ(r->text(), "hi");
    CHECK(r->usage.cost_usd.has_value());
  }
  CHECK_EQ(tp->requests.size(), std::size_t{1});
  CHECK_EQ(tp->requests[0].url, "http://localhost/v1/chat/completions");
  auto b = nlohmann::json::parse(tp->requests[0].body);
  CHECK_EQ(b["max_completion_tokens"], 10);
}

TEST(openai_chat_sse_multicandidate_tool) {
  auto tp = std::make_shared<test::fake_transport>();
  std::string sse =
      "data: "
      "{\"id\":\"s1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\","
      "\"content\":\"a\"},\"finish_reason\":null},{\"index\":1,\"delta\":{\"content\":\"b\"},"
      "\"finish_reason\":null}]}\n\n"
      "data: "
      "{\"id\":\"s1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{"
      "\"index\":0,\"id\":\"call1\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"x\\\":"
      "\"}}]},\"finish_reason\":null}]}\n\n"
      "data: "
      "{\"id\":\"s1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{"
      "\"index\":0,\"function\":{\"arguments\":\"1}\"}}]},\"finish_reason\":\"tool_calls\"},{"
      "\"index\":1,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
      "data: "
      "{\"id\":\"s1\",\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_"
      "tokens\":2,\"total_tokens\":4}}\n\n"
      "data: [DONE]\n\n";
  tp->push_stream({sse.substr(0, 50), sse.substr(50)});
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  llm::client c(llm::endpoint::openai_compatible("http://localhost/v1", "k"), opts);

  // The two candidates stay separate, and each tool call is announced, fed and completed exactly
  // once although both finish_reason and [DONE] could flush it.
  test::recorder rec;
  auto r = llm::sync_wait(c.stream(chat_req(), rec.ref()));
  CHECK(r.has_value());
  if (r) {
    test::expect_log(rec.log, {"message_start:m", "text_delta:0:0:a", "text_delta:1:0:b",
                               "tool_call_start:0:0:lookup:call1",
                               "tool_call_delta:0:0:{\"x\":", "tool_call_delta:0:0:1}",
                               "tool_call_done:0:0:{\"x\":1}", "message_finish:0:tool_calls",
                               "message_finish:1:stop", "usage_update"});
    CHECK_EQ(r->text(), "a");
    CHECK_EQ(r->alternatives.size(), std::size_t{1});
    CHECK_EQ(r->usage.total_tokens, 4);
    CHECK_EQ(r->tool_calls().size(), std::size_t{1});
  }
}

TEST(openai_chat_stream_truncated_tool_call) {
  // A tool call cut off by the token limit is a truncation, not a tool call to execute: the
  // finish event and the aggregated response both keep the native "length".
  auto tp = std::make_shared<test::fake_transport>();
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  llm::client c(llm::endpoint::openai_compatible("http://localhost/v1", "k"), opts);
  tp->push_stream({
      "data: {\"id\":\"s2\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{"
      "\"index\":0,\"id\":\"call2\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"x\\\":\"}}]},"
      "\"finish_reason\":null}]}\n\n",
      "data: {\"id\":\"s2\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},"
      "\"finish_reason\":\"length\"}]}\n\n",
      "data: [DONE]\n\n",
  });
  std::string finish_reason;
  auto r = llm::sync_wait(c.stream(chat_req(), [&](llm::stream_event const& ev) {
    if (auto const* f = std::get_if<llm::stream_events::message_finish>(&ev)) {
      finish_reason = std::string{llm::to_string(f->reason)};
    }
  }));
  CHECK(r.has_value());
  if (r) {
    CHECK_EQ(finish_reason, std::string{"length"});
    CHECK_EQ(r->finish_reason, llm::stop_reason::length);
    CHECK_EQ(r->native_finish_reason, std::string{"length"});
  }
}

TEST(openai_chat_native_and_edge_cases) {
  auto tp = std::make_shared<test::fake_transport>();
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  auto ep = llm::endpoint::openai_compatible("http://localhost/v1", "k");
  llm::client c(ep, opts);

  // 1) Assistant tool-call-only message MUST serialize content as null, and document_part
  // includes file_data
  tp->push_json(
      R"({"id":"c2","model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"done"}}]})");
  llm::generate_request multi;
  multi.model = "m";
  multi.messages = {
      llm::msg::user({llm::part::text("read pdf"),
                      llm::part::document_base64("application/pdf", "UERG", "doc.pdf"),
                      llm::part::audio_base64("wav", "V0FW")}),
      llm::msg::assistant({llm::part::tool_call("call_1", "lookup", llm::json{{"q", "x"}})}),
      llm::msg::tool_result("call_1", "lookup", std::string{"found"}),
  };
  auto mr = llm::sync_wait(c.generate(std::move(multi)));
  CHECK(mr.has_value());
  auto body = nlohmann::json::parse(tp->requests.back().body);
  CHECK_EQ(body["messages"][0]["content"][1]["file"]["filename"], "doc.pdf");
  CHECK_EQ(body["messages"][0]["content"][1]["file"]["file_data"],
           "data:application/pdf;base64,UERG");
  CHECK_EQ(body["messages"][0]["content"][2]["input_audio"]["format"], "wav");
  CHECK(body["messages"][1]["content"].is_null());
  CHECK_EQ(body["messages"][1]["tool_calls"][0]["id"], "call_1");

  // 2) Unsupported image file_id rejected locally
  llm::generate_request bad_img;
  bad_img.model = "m";
  llm::image_part fid_img;
  fid_img.source = llm::image_part::file_id_source{"file-123"};
  bad_img.messages = {llm::msg::user({fid_img})};
  auto bad_res = llm::sync_wait(c.generate(std::move(bad_img)));
  CHECK(!bad_res.has_value());
  CHECK(bad_res.error().kind == llm::error_kind::unsupported_feature);

  // 3) Native client_view preserves logit_bias, metadata, prediction, explicit max_tokens, and
  // unset
  c.set_defaults(llm::request_defaults{
      .options = {.reasoning = {.effort = llm::reasoning_effort::high}},
  });
  tp->push_stream({
      "data: "
      "{\"id\":\"nc1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}"
      ","
      "\"finish_reason\":\"stop\"}]}\n\n",
      "data: [DONE]\n\n",
  });
  auto view = c.openai_chat(ep).with_defaults(llm::proto::openai_chat::request{.max_tokens = 77});
  llm::proto::openai_chat::request nreq;
  nreq.model = "m";
  nreq.reasoning_effort = llm::unset;
  nreq.logit_bias = llm::json{{"123", -100}};
  nreq.metadata = llm::json{{"env", "test"}};
  llm::proto::openai_chat::chat_message nm;
  nm.role = llm::role::user;
  nm.content = std::string{"ping"};
  nreq.messages.push_back(std::move(nm));

  bool saw_finish_chunk = false;
  auto nr = llm::sync_wait(
      view.create_stream(std::move(nreq), [&](llm::proto::openai_chat::chunk const& ck) {
        for (auto const& ch : ck.choices) {
          if (ch.finish_reason == "stop") {
            saw_finish_chunk = true;
          }
        }
      }));
  CHECK(nr.has_value());
  CHECK(saw_finish_chunk);
  auto nbody = nlohmann::json::parse(tp->requests.back().body);
  CHECK_EQ(nbody["max_tokens"], 77);
  CHECK(!nbody.contains("max_completion_tokens"));
  CHECK(!nbody.contains("reasoning_effort"));
  CHECK_EQ(nbody["logit_bias"]["123"], -100);
  CHECK_EQ(nbody["metadata"]["env"], "test");
}

TEST(openai_chat_reasoning_history_and_handle_defaults) {
  auto tp = std::make_shared<test::fake_transport>();
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  auto ep = llm::endpoint::openai_compatible("http://localhost/v1", "k");
  llm::client c(ep, opts);
  auto ok_body =
      R"({"id":"c3","model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}]})";

  llm::generate_request req;
  req.model = "m";
  req.messages = {
      llm::msg::user("hi"),
      llm::msg::assistant({llm::reasoning_part{.text = "think"}, llm::part::text("hello")}),
      llm::msg::user("go")};

  // Chat Completions has no standard field for reasoning in history: dropped unless opted in.
  tp->push_json(ok_body);
  CHECK(llm::sync_wait(c.generate(req)).has_value());
  auto plain = nlohmann::json::parse(tp->requests.back().body);
  CHECK_EQ(plain["messages"][1]["content"], "hello");
  CHECK(!plain["messages"][1].contains("reasoning_content"));

  ep.dialect.chat_replay_reasoning = true;
  llm::client replaying(ep, opts);
  tp->push_json(ok_body);
  CHECK(llm::sync_wait(replaying.generate(req)).has_value());
  auto replayed = nlohmann::json::parse(tp->requests.back().body);
  CHECK_EQ(replayed["messages"][1]["reasoning_content"], "think");

  // Native requests send chat_message::reasoning whenever it is set.
  llm::proto::openai_chat::request nreq;
  nreq.model = "m";
  nreq.messages.push_back(llm::proto::openai_chat::chat_message{
      .role = llm::role::assistant, .content = std::string{"hello"}, .reasoning = "think"});
  tp->push_json(ok_body);
  CHECK(llm::sync_wait(c.openai_chat(ep).create(std::move(nreq))).has_value());
  auto native = nlohmann::json::parse(tp->requests.back().body);
  CHECK_EQ(native["messages"][0]["reasoning_content"], "think");
  tp->responses.clear();

  // model_handle::with_defaults merges like client_view::with_defaults does.
  auto handle = c.model(ep, "m").with_temperature(0.1).with_max_tokens(99);
  auto merged = handle.with_defaults(llm::request_defaults{.system = "sys"});
  CHECK_EQ(handle.persistent_defaults().system.resolve().value_or(""), std::string{});  // untouched
  CHECK_EQ(merged.persistent_defaults().system.resolve().value_or(""), std::string{"sys"});
  CHECK(merged.persistent_defaults().options.temperature.has_value());
  CHECK(merged.persistent_defaults().options.max_tokens.has_value());
}
