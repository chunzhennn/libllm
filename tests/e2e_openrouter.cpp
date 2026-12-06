#include <cstdlib>
#include <iostream>
#include <llm/llm.hpp>
#include <string>
#include <vector>
namespace {
int failures = 0;
void check(bool ok, char const* what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}
llm::generate_request text_req(std::string prompt, int max_tokens = 128) {
  llm::generate_request r;
  r.messages = {llm::msg::user(std::move(prompt))};
  r.options.max_tokens = max_tokens;
  r.options.temperature = 0.1;
  return r;
}
llm::generate_request image_req(std::string prompt, int max_tokens = 256) {
  constexpr std::string_view blue_png =
      "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+"
      "aJAAAAY0lEQVR4nO3PQQ3AIADAQEANEhGLmIngcVnSU9DOfe74s6UDXjWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNa"
      "A1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgfeBxAfxV9mOWAAAAAElFTkSuQmCC";
  llm::generate_request r;
  r.messages = {llm::msg::user({llm::part::text(std::move(prompt)),
                                llm::part::image_base64("image/png", std::string{blue_png})})};
  r.options.max_tokens = max_tokens;
  return r;
}
std::string text(llm::response const& r) {
  return r.text();
}
llm::task<void> run(llm::endpoint ep) {
  llm::client_options opts;
  opts.retry.max_retries = 2;
  opts.timeouts.first_byte = std::chrono::seconds{120};
  opts.timeouts.stream_idle = std::chrono::seconds{120};
  llm::client c(ep, opts);
  const std::string model = "google/gemma-3-12b-it";
  auto chat = c.model(ep, llm::protocol_kind::openai_chat, model);
  auto r = co_await chat.generate(text_req("Reply with exactly one lowercase word: pong"));
  check(r.has_value(), "chat text");
  if (r)
    std::cout << "[chat] " << text(*r) << '\n';
  std::string streamed;
  std::size_t deltas = 0;
  auto sr = co_await chat.stream(
      text_req("Reply with exactly one lowercase word: pong"), [&](llm::stream_event const& e) {
        if (auto const* t = std::get_if<llm::stream_events::text_delta>(&e)) {
          streamed += t->delta;
          ++deltas;
        }
      });
  check(sr.has_value() && deltas > 0, "chat stream");
  if (sr) {
    check(text(*sr) == streamed, "chat stream aggregate");
    std::cout << "[chat stream] deltas=" << deltas << '\n';
  }
  auto ir = co_await chat.generate(
      image_req("What is the dominant color of this image? Reply with one word."));
  check(ir.has_value() && !text(*ir).empty(), "chat image");
  if (ir)
    std::cout << "[chat image] " << text(*ir) << '\n';
  // Tool calling round-trip on Chat Completions.
  {
    llm::generate_request tr;
    tr.messages = {llm::msg::user("Call get_weather for Paris.")};
    std::vector<llm::tool> weather_tools{
        llm::tool{.name = "get_weather",
                  .description = "Get weather",
                  .parameters = llm::json{{"type", "object"},
                                          {"properties", {{"city", {{"type", "string"}}}}},
                                          {"required", llm::json::array({"city"})}}}};
    tr.tools = weather_tools;
    tr.choice = llm::tool_choice::required();
    tr.options.max_tokens = 128;
    auto first = co_await chat.generate(std::move(tr));
    check(first.has_value() && first->has_tool_calls(), "chat tool call");
    if (first && first->has_tool_calls()) {
      auto calls = first->tool_calls();
      auto call = *calls[0];
      llm::generate_request second;
      second.tools = weather_tools;
      second.messages.push_back(first->message);
      second.messages.push_back(
          llm::msg::tool_result(call.id, call.name, std::string{"18 C, sunny"}));
      second.options.max_tokens = 128;
      auto final = co_await chat.generate(std::move(second));
      check(final.has_value(), "chat tool round-trip");
      std::cout << "[chat tools] " << (final ? final->text() : "error") << "\n";
    }
  }

  // Persistent defaults + model handle overrides + ephemeral call.
  c.set_defaults(llm::request_defaults{.options = llm::generate_options{.max_tokens = 64}});
  auto persisted = co_await chat.generate(text_req("Say ok", 128));
  check(persisted.has_value(), "persistent defaults");
  auto tuned = chat.with_temperature(0.3).with_system("Be terse.");
  auto overridden = co_await tuned.generate(text_req("Say ok", 128));
  check(overridden.has_value(), "model handle defaults");
  c.clear_defaults();

  auto responses = c.model(ep, llm::protocol_kind::openai_responses, model);
  auto rr = co_await responses.generate(text_req("Reply with exactly one lowercase word: pong"));
  check(rr.has_value(), "responses text");
  if (rr)
    std::cout << "[responses] " << text(*rr) << '\n';
  std::string rstream;
  std::size_t rd = 0;
  auto rs = co_await responses.stream(
      text_req("Reply with exactly one lowercase word: pong"), [&](llm::stream_event const& e) {
        if (auto const* t = std::get_if<llm::stream_events::text_delta>(&e)) {
          rstream += t->delta;
          ++rd;
        }
      });
  check(rs.has_value() && rd > 0, "responses stream");
  if (rs)
    check(text(*rs) == rstream, "responses stream aggregate");
  auto rimg = co_await responses.generate(
      image_req("What is the dominant color of this image? Reply with one word."));
  check(rimg.has_value() && !text(*rimg).empty(), "responses image");
  if (rimg)
    std::cout << "[responses image] " << text(*rimg) << '\n';
  auto anth = c.model(ep, llm::protocol_kind::anthropic, model);
  auto ar = co_await anth.generate(text_req("Reply with exactly one lowercase word: pong", 128));
  check(ar.has_value(), "anthropic text");
  if (ar)
    std::cout << "[anthropic] " << text(*ar) << '\n';
  std::string astream;
  std::size_t ad = 0;
  auto as =
      co_await anth.stream(text_req("Reply with exactly one lowercase word: pong", 128),
                           [&](llm::stream_event const& e) {
                             if (auto const* t = std::get_if<llm::stream_events::text_delta>(&e)) {
                               astream += t->delta;
                               ++ad;
                             }
                           });
  check(as.has_value() && ad > 0, "anthropic stream");
  if (as)
    check(text(*as) == astream, "anthropic stream aggregate");
  auto aimg = co_await anth.generate(
      image_req("What is the dominant color of this image? Reply with one word."));
  check(aimg.has_value() && !text(*aimg).empty(), "anthropic image");
  if (aimg)
    std::cout << "[anthropic image] " << text(*aimg) << '\n';

  // Native protocol views.
  llm::proto::openai_chat::request ncr;
  ncr.model = model;
  llm::proto::openai_chat::chat_message nm;
  nm.role = llm::role::user;
  nm.content = std::string{"Reply with exactly one lowercase word: pong"};
  ncr.messages.push_back(std::move(nm));
  ncr.max_completion_tokens = 64;
  auto nr = co_await c.openai_chat(ep).create(std::move(ncr));
  check(nr.has_value() && !nr->choices.empty(), "native chat");
  llm::proto::openai_responses::request nrr;
  nrr.model = model;
  nrr.input = std::string{"Reply with exactly one lowercase word: pong"};
  nrr.max_output_tokens = 64;
  auto nrrr = co_await c.openai_responses(ep).create(std::move(nrr));
  check(nrrr.has_value() && !nrrr->output_text.empty(), "native responses");
  llm::proto::anthropic::request nar;
  nar.model = model;
  nar.max_tokens = 128;
  llm::proto::anthropic::native_message nam;
  nam.role = "user";
  nam.content = {llm::proto::anthropic::text_block{"Reply with exactly one lowercase word: pong"}};
  nar.messages.push_back(std::move(nam));
  auto nara = co_await c.anthropic(ep).create(std::move(nar));
  check(nara.has_value() && !nara->content.empty(), "native anthropic");
  std::cout << "[native] chats/responses/anthropic ok\n";
  if (auto const* gk = std::getenv("GEMINI_API_KEY"); gk && *gk) {
    auto gep = llm::endpoint::gemini(gk);
    auto gmodel = std::getenv("GEMINI_E2E_MODEL") ? std::string{std::getenv("GEMINI_E2E_MODEL")}
                                                  : std::string{"gemini-2.5-flash-lite"};
    llm::client_options gopts;
    gopts.retry.max_retries = 2;
    gopts.transport = opts.transport;  // use real transport
    llm::client gc(gep, gopts);
    auto gh = gc.model(gep, llm::protocol_kind::gemini, gmodel);
    auto gr = co_await gh.generate(text_req("Reply with exactly one lowercase word: pong", 64));
    check(gr.has_value(), "gemini text");
    if (gr)
      std::cout << "[gemini] " << gr->text() << '\n';
  }
}
}  // namespace
int main() {
  auto k = std::getenv("OPENROUTER_API_KEY");
  if (!k) {
    std::cerr << "OPENROUTER_API_KEY missing\n";
    return 2;
  }
  auto ep = llm::endpoint::openrouter(k);
  llm::sync_wait(run(std::move(ep)));
  if (failures) {
    std::cerr << failures << " failures\n";
    return 1;
  }
  std::cout << "e2e passed\n";
  return 0;
}
