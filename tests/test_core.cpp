#include "test_framework.hpp"

#include "detail/defaults_merge.hpp"
#include "detail/sse_parser.hpp"
#include "detail/url.hpp"
#include "fake_transport.hpp"

#include <llm/llm.hpp>
#include <nlohmann/json.hpp>

#include <boost/asio/steady_timer.hpp>
#include <boost/asio/this_coro.hpp>
#include <boost/asio/use_awaitable.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

TEST(core_json_schema_url_sse) {
  // yyjson <-> nlohmann round-trip (large ints, uint64, unicode, error diagnostics)
  llm::json orig = {
      {"i64_min", std::numeric_limits<std::int64_t>::min()},
      {"u64_max", std::numeric_limits<std::uint64_t>::max()},
      {"pi", 3.141592653589793},
      {"utf8", "你好🚀"},
      {"nested", {{"arr", {true, nullptr, "x"}}}},
  };
  auto dumped = llm::dump_json(orig);
  auto parsed = llm::parse_json(dumped);
  CHECK(parsed.has_value());
  if (parsed) {
    CHECK_EQ((*parsed)["i64_min"].get<std::int64_t>(), std::numeric_limits<std::int64_t>::min());
    CHECK_EQ((*parsed)["u64_max"].get<std::uint64_t>(), std::numeric_limits<std::uint64_t>::max());
    CHECK_EQ((*parsed)["utf8"].get<std::string>(), "你好🚀");
    CHECK_EQ((*parsed)["nested"]["arr"][2], "x");
  }

  auto bad_json = llm::parse_json("{broken");
  CHECK(!bad_json.has_value());
  CHECK(bad_json.error().kind == llm::error_kind::decode);
  CHECK(bad_json.error().message.find("byte") != std::string::npos);

  // Schema builder
  auto s =
      llm::schema::builder::object()
          .description("Search params")
          .prop("query", llm::schema::builder::string())
          .prop("mode", llm::schema::builder::string().enum_values({"fast", "deep"}), false)
          .prop(
              "tags",
              llm::schema::builder::array(llm::schema::builder::string()).min_items(1).max_items(5))
          .additional_properties(false)
          .build();
  CHECK_EQ(s["type"], "object");
  CHECK_EQ(s["additionalProperties"], false);
  CHECK_EQ(s["required"].size(), std::size_t{2});
  CHECK_EQ(s["properties"]["mode"]["enum"][1], "deep");

  // URL parsing, base query preservation, and accurate redaction
  auto u = llm::detail::parse_url("https://[::1]:8443/v1?api-version=2025-01#frag");
  CHECK(u.has_value());
  if (u) {
    CHECK_EQ(u->host, "::1");
    CHECK_EQ(u->port, "8443");
    CHECK_EQ(u->query, "api-version=2025-01");
    auto joined = llm::detail::build_url(*u, "/chat/completions", {{"alt", "sse"}});
    CHECK_EQ(joined, "https://[::1]:8443/v1/chat/completions?api-version=2025-01&alt=sse");
  }
  CHECK_EQ(llm::detail::redact_url("https://u:p@x.io/v1?monkey=1&key=secret&x=2"),
           "https://***@x.io/v1?monkey=1&key=***&x=2");

  // SSE byte-by-byte BOM, split CRLF, standalone CR, comments, id persistence, retry, overflow
  std::vector<llm::detail::sse_event> evs;
  llm::detail::sse_parser p([&](auto const& e) { evs.push_back(e); });
  std::string stream_bytes =
      "\xEF\xBB\xBF: openrouter comment\r\n"
      "id: evt-1\r"
      "retry: 1500\n"
      "event: custom\r\n"
      "data: line1\r\n"
      "data: line2\r\n"
      "\r\n"
      "data: second\r\r";
  for (char ch : stream_bytes) {
    p.feed(std::string_view{&ch, 1U});
  }
  p.finish();
  CHECK(!p.failed());
  CHECK_EQ(evs.size(), std::size_t{2});
  if (evs.size() == 2U) {
    CHECK_EQ(evs[0].event, "custom");
    CHECK_EQ(evs[0].data, "line1\nline2");
    CHECK_EQ(evs[0].id, "evt-1");
    CHECK(evs[0].retry.has_value() && evs[0].retry->count() == 1500);
    CHECK_EQ(evs[1].event, "message");
    CHECK_EQ(evs[1].data, "second");
    CHECK_EQ(evs[1].id, "evt-1");
  }

  llm::detail::sse_parser tiny([](auto const&) {}, 16U);
  tiny.feed("data: 0123456789ABCDEF0123456789\n\n");
  CHECK(tiny.failed());
}

TEST(core_defaults_merge_unset_and_threads) {
  llm::request_defaults base;
  base.model = "base-model";
  base.options.max_tokens = 100;
  base.options.temperature = 0.7;
  base.options.reasoning.effort = llm::reasoning_effort::medium;
  base.options.openrouter.provider_routing = llm::json{{"order", {"Anthropic"}}};
  base.options.extra_body = llm::json{{"nested", {{"a", 1}, {"b", 2}}}};
  base.extra_headers = {{"X-Custom", "v1"}};

  llm::request_defaults model;
  model.options.max_tokens = 200;
  model.options.openai_chat.store = true;
  model.options.openrouter.plugins = std::vector<llm::json>{llm::json{{"id", "web"}}};
  model.options.extra_body = llm::json{{"nested", {{"b", 20}, {"c", 30}}}};
  model.extra_headers = {{"x-custom", "v2"}};

  llm::generate_request call;
  call.options.temperature = llm::unset;
  call.options.max_tokens = 50;

  auto e = llm::detail::merge_request(base, model, call);
  CHECK_EQ(e.model.resolve().value_or(""), "base-model");
  CHECK_EQ(e.options.max_tokens.resolve().value_or(0), 50);
  CHECK(!e.options.temperature.resolve().has_value());
  CHECK_EQ(e.options.reasoning.effort.resolve().value_or(llm::reasoning_effort::low),
           llm::reasoning_effort::medium);
  CHECK_EQ(e.options.openai_chat.store.resolve().value_or(false), true);
  CHECK(e.options.openrouter.provider_routing.has_value());
  CHECK(e.options.openrouter.plugins.has_value());
  CHECK_EQ(e.options.extra_body.value()["nested"]["a"], 1);
  CHECK_EQ(e.options.extra_body.value()["nested"]["b"], 20);
  CHECK_EQ(e.options.extra_body.value()["nested"]["c"], 30);
  CHECK_EQ(e.extra_headers.size(), std::size_t{1});
  CHECK_EQ(e.extra_headers[0].value, "v2");

  call.inherit_defaults = false;
  auto no_inherit = llm::detail::merge_request(base, model, call);
  CHECK(!no_inherit.model.resolve().has_value());
  CHECK(!no_inherit.options.reasoning.effort.resolve().has_value());

  // Concurrent update_defaults: eight writers must not lose an update while they also take
  // snapshots. The 400 snapshot reads are validated by one assertion after the threads are joined.
  llm::client client(llm::endpoint::openai_compatible("http://localhost/v1", "k"));
  client.set_defaults(llm::request_defaults{.options = {.max_tokens = 0}});
  std::atomic<int> bad_snapshots = 0;
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&client, &bad_snapshots]() {
      for (int i = 0; i < 50; ++i) {
        client.update_defaults([](llm::request_defaults& d) {
          d.options.max_tokens = d.options.max_tokens.resolve().value_or(0) + 1;
        });
        // A snapshot taken mid-update is either empty or a complete value seen so far.
        auto snap = client.defaults();
        auto value = snap ? snap->options.max_tokens.resolve().value_or(-1) : -1;
        if (value < 0 || value > 400) {
          ++bad_snapshots;
        }
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  CHECK_EQ(bad_snapshots.load(), 0);
  CHECK_EQ(client.defaults()->options.max_tokens.resolve().value_or(0), 400);
}

namespace {
struct recording_observer final : llm::observer {
  std::mutex mu;
  int req_starts = 0;
  int req_ends = 0;
  int attempt_starts = 0;
  int attempt_ends = 0;
  std::string last_url;
  bool saw_ttft = false;

  void on_request_start(llm::observe_request_info const& info) override {
    std::lock_guard lock(mu);
    ++req_starts;
    last_url = info.url_redacted;
  }
  void on_attempt_start(llm::observe_request_info const& info) override {
    std::lock_guard lock(mu);
    ++attempt_starts;
    last_url = info.url_redacted;
  }
  void on_attempt_end(llm::observe_response_info const& info) override {
    std::lock_guard lock(mu);
    ++attempt_ends;
    if (info.ttft.has_value()) {
      saw_ttft = true;
    }
  }
  void on_request_end(llm::observe_response_info const&) override {
    std::lock_guard lock(mu);
    ++req_ends;
  }
};
}  // namespace

TEST(core_retry_observer_and_tools) {
  auto tp = std::make_shared<test::fake_transport>();
  auto obs = std::make_shared<recording_observer>();

  // 1) 429 with Retry-After: 0 -> retried and succeeds; query key redacted in observer
  llm::http_response_head rate_head;
  rate_head.status = 429;
  rate_head.reason = "Too Many Requests";
  rate_head.headers = {{"retry-after", "0"}, {"content-type", "application/json"}};
  tp->responses.push_back(
      {.head = rate_head,
       .body = R"({"error":{"message":"slow down","type":"rate_limit_error"}})"});
  tp->push_json(
      R"({"id":"c1","model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}]})");

  llm::client_options opts;
  opts.transport = tp;
  opts.hooks = obs;
  opts.retry.max_retries = 2;
  opts.retry.initial_delay = std::chrono::milliseconds{1};
  opts.retry.jitter = false;

  auto ep = llm::endpoint::openai_compatible("http://localhost/v1")
                .with_auth(llm::auth::query_param{"custom_secret", "TOP_SECRET_VALUE"});
  llm::client c(ep, opts);

  llm::generate_request req;
  req.model = "m";
  req.messages = {llm::msg::user("hi")};
  auto res = llm::sync_wait(c.generate(req));
  CHECK(res.has_value());
  CHECK_EQ(tp->requests.size(), std::size_t{2});
  CHECK_EQ(obs->req_starts, 1);
  CHECK_EQ(obs->attempt_starts, 2);
  CHECK_EQ(obs->attempt_ends, 2);
  CHECK_EQ(obs->req_ends, 1);
  CHECK(obs->saw_ttft);
  CHECK(obs->last_url.find("TOP_SECRET_VALUE") == std::string::npos);
  CHECK(obs->last_url.find("custom_secret=***") != std::string::npos);

  // 2) 401 authentication error must NOT retry
  tp->requests.clear();
  tp->push_json(R"({"error":{"message":"bad key","type":"authentication_error"}})", 401);
  auto auth_res = llm::sync_wait(c.generate(req));
  CHECK(!auth_res.has_value());
  CHECK(auth_res.error().kind == llm::error_kind::authentication);
  CHECK_EQ(tp->requests.size(), std::size_t{1});

  // 3) Stream retry: retries BEFORE first event, NEVER retries AFTER first event is delivered
  tp->requests.clear();
  tp->push_error(llm::error{llm::error_kind::transport, "reset before stream"});
  tp->push_stream({
      "data: "
      "{\"id\":\"s1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},"
      "\"finish_reason\":\"stop\"}]}\n\n",
      "data: [DONE]\n\n",
  });
  auto s_ok = llm::sync_wait(c.stream(req, [](llm::stream_event const&) {}));
  CHECK(s_ok.has_value());
  CHECK_EQ(tp->requests.size(), std::size_t{2});

  // Now fail mid-stream AFTER delivering 1 event (truncated stream without finish_reason/[DONE])
  tp->requests.clear();
  tp->push_stream({
      "data: "
      "{\"id\":\"s2\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"}"
      "}]}\n\n",
      "data: {\"error\":{\"message\":\"overloaded midstream\",\"type\":\"overloaded_error\"}}\n\n",
  });
  tp->push_stream({"data: [DONE]\n\n"});  // Should NOT be consumed by a retry!
  int seen_deltas = 0;
  auto s_fail = llm::sync_wait(c.stream(req, [&](llm::stream_event const& ev) {
    if (std::holds_alternative<llm::stream_events::text_delta>(ev)) {
      ++seen_deltas;
    }
  }));
  CHECK(!s_fail.has_value());
  CHECK(s_fail.error().kind == llm::error_kind::overloaded);
  CHECK_EQ(seen_deltas, 1);
  CHECK_EQ(tp->requests.size(), std::size_t{1});
  tp->responses.clear();

  // 4) tool_registry concurrent dispatch_all + conversation helper
  llm::tool_registry reg;
  reg.register_async(llm::tool{.name = "slow_add"},
                     [](llm::json const& args) -> llm::task<llm::result<llm::json>> {
                       boost::asio::steady_timer timer(co_await boost::asio::this_coro::executor);
                       timer.expires_after(std::chrono::milliseconds{40});
                       co_await timer.async_wait(boost::asio::use_awaitable);
                       co_return llm::json{{"sum", args.value("a", 0) + args.value("b", 0)}};
                     });
  llm::tool_call_part c1{.id = "1", .name = "slow_add", .arguments_json = R"({"a":1,"b":2})"};
  llm::tool_call_part c2{.id = "2", .name = "slow_add", .arguments_json = R"({"a":3,"b":4})"};
  llm::tool_call_part c3{.id = "3", .name = "slow_add", .arguments_json = R"({"a":5,"b":6})"};
  std::vector<llm::tool_call_part const*> ptrs = {&c1, &c2, &c3};

  auto t0 = std::chrono::steady_clock::now();
  auto tool_msgs = llm::sync_wait(reg.dispatch_all(ptrs));
  auto dt =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
  CHECK_EQ(tool_msgs.size(), std::size_t{3});
  // 3 * 40ms sequentially would be >= 120ms; concurrent on same io_context takes ~40-85ms
  CHECK(dt.count() < 110);
}

TEST(core_total_timeout_and_embedded_status) {
  llm::generate_request req;
  req.model = "m";
  req.messages = {llm::msg::user("hi")};
  auto ok_body =
      R"({"id":"c1","choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}]})";

  // 1) An error inside a 200 body with a numeric code: classified by that code, retried when
  // retryable, not retried otherwise.
  {
    auto tp = std::make_shared<test::fake_transport>();
    llm::client_options opts;
    opts.transport = tp;
    opts.retry.max_retries = 2;
    opts.retry.initial_delay = std::chrono::milliseconds{1};
    opts.retry.jitter = false;
    llm::client c(llm::endpoint::openai_compatible("http://localhost/v1", "k"), opts);
    tp->push_json(R"({"error":{"message":"slow down","code":429}})", 200);
    tp->push_json(ok_body);
    auto res = llm::sync_wait(c.generate(req));
    CHECK(res.has_value());
    CHECK_EQ(tp->requests.size(), std::size_t{2});
    tp->push_json(R"({"error":{"message":"bad key","code":401}})", 200);
    auto auth = llm::sync_wait(c.generate(req));
    CHECK(!auth.has_value());
    CHECK(auth.error().kind == llm::error_kind::authentication);
    CHECK_EQ(tp->requests.size(), std::size_t{3});
  }

  // 2) timeout_policy::total is the budget of the whole request: a retry only gets what is left.
  {
    auto tp = std::make_shared<test::fake_transport>();
    llm::client_options opts;
    opts.transport = tp;
    opts.retry.max_retries = 3;
    opts.retry.initial_delay = std::chrono::milliseconds{100};
    opts.retry.backoff_multiplier = 1.0;
    opts.retry.jitter = false;
    opts.timeouts.total = std::chrono::milliseconds{1000};
    llm::client c(llm::endpoint::openai_compatible("http://localhost/v1", "k"), opts);
    tp->push_error(llm::error{llm::error_kind::timeout, "stalled"}, std::chrono::milliseconds{150});
    tp->push_json(ok_body);
    auto res = llm::sync_wait(c.generate(req));
    CHECK(res.has_value());
    CHECK_EQ(tp->requests.size(), std::size_t{2});
    if (tp->requests.size() == 2U) {
      auto second = tp->requests[1].timeouts.total;
      CHECK(second.has_value());
      CHECK(*second <= std::chrono::milliseconds{850});
      CHECK(*second >= std::chrono::milliseconds{500});
    }
  }

  // 3) A budget that cannot cover the backoff ends the request instead of waiting for nothing.
  {
    auto tp = std::make_shared<test::fake_transport>();
    llm::client_options opts;
    opts.transport = tp;
    opts.retry.max_retries = 3;
    opts.retry.initial_delay = std::chrono::milliseconds{100};
    opts.retry.jitter = false;
    opts.timeouts.total = std::chrono::milliseconds{200};
    llm::client c(llm::endpoint::openai_compatible("http://localhost/v1", "k"), opts);
    tp->push_error(llm::error{llm::error_kind::timeout, "stalled"}, std::chrono::milliseconds{150});
    tp->push_json(ok_body);
    auto expired = llm::sync_wait(c.generate(req));
    CHECK(!expired.has_value());
    CHECK(expired.error().kind == llm::error_kind::timeout);
    CHECK_EQ(tp->requests.size(), std::size_t{1});
  }
}

TEST(core_client_defaults_reach_the_wire_identically_on_both_layers) {
  // Client-level defaults are shared by the Unified layer and the native client_views: both must
  // map them to the same request.
  auto tp = std::make_shared<test::fake_transport>();
  llm::client_options opts;
  opts.transport = tp;
  opts.retry.max_retries = 0;
  auto ok_body =
      R"({"id":"c1","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}]})";
  auto last_body = [&]() { return nlohmann::json::parse(tp->requests.back().body); };

  {
    auto ep = llm::endpoint::openrouter("k");
    ep.base_url = "http://localhost/v1";
    llm::client c(ep, opts);
    c.set_defaults(llm::request_defaults{
        .model = "m",
        .options = {.top_k = 5,
                    .reasoning = {.budget_tokens = 1024},
                    .openrouter = {.fallback_models = std::vector<std::string>{"b"}}}});
    tp->push_json(ok_body);
    llm::generate_request req;
    req.messages = {llm::msg::user("hi")};
    CHECK(llm::sync_wait(c.generate(req)).has_value());
    auto unified = last_body();
    tp->push_json(ok_body);
    llm::proto::openai_chat::request nreq;
    nreq.messages.push_back(llm::proto::openai_chat::chat_message{.role = llm::role::user,
                                                                  .content = std::string{"hi"}});
    CHECK(llm::sync_wait(c.openai_chat(ep).create(std::move(nreq))).has_value());
    auto native = last_body();
    CHECK_EQ(unified["top_k"], 5);
    CHECK_EQ(unified["models"], nlohmann::json({"b"}));
    CHECK_EQ(unified["reasoning"]["max_tokens"], 1024);
    CHECK(unified["messages"] == native["messages"]);
    CHECK_EQ(native["top_k"], unified["top_k"]);
    CHECK_EQ(native["models"], unified["models"]);
    CHECK(native["reasoning"] == unified["reasoning"]);
  }
  {
    auto ep = llm::endpoint::anthropic("k");
    ep.base_url = "http://localhost/v1";
    llm::client c(ep, opts);
    c.set_defaults(llm::request_defaults{
        .model = "m",
        .options = {.max_tokens = 16, .reasoning = {.effort = llm::reasoning_effort::none}}});
    tp->push_json(
        R"({"id":"m1","type":"message","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"})");
    llm::generate_request req;
    req.messages = {llm::msg::user("hi")};
    CHECK(llm::sync_wait(c.generate(req)).has_value());
    auto unified = last_body();
    tp->push_json(
        R"({"id":"m1","type":"message","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"})");
    llm::proto::anthropic::request nreq;
    nreq.messages.push_back(llm::proto::anthropic::message{
        .role = "user", .content = {llm::proto::anthropic::text_block{"hi"}}});
    CHECK(llm::sync_wait(c.anthropic(ep).create(std::move(nreq))).has_value());
    auto native = last_body();
    CHECK_EQ(unified["thinking"]["type"], std::string{"disabled"});
    CHECK(native["thinking"] == unified["thinking"]);
  }
  tp->responses.clear();
}
