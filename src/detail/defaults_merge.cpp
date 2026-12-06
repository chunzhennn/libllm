#include "detail/defaults_merge.hpp"

#include "detail/url.hpp"

#include <algorithm>

namespace llm::detail {
namespace {

void merge_options(generate_options& out, generate_options const& over) {
  bool both_extra = out.extra_body.has_value() && over.extra_body.has_value();
  json base_extra = both_extra ? out.extra_body.value() : json{};

#define LLM_MP(field) out.field = mp(out.field, over.field)
  LLM_MP(max_tokens);
  LLM_MP(temperature);
  LLM_MP(top_p);
  LLM_MP(top_k);
  LLM_MP(frequency_penalty);
  LLM_MP(presence_penalty);
  LLM_MP(seed);
  LLM_MP(parallel_tool_calls);
  LLM_MP(stop);
  LLM_MP(user);
  LLM_MP(format);
  LLM_MP(extra_body);
  LLM_MP(capture_raw_response);

  LLM_MP(reasoning.effort);
  LLM_MP(reasoning.budget_tokens);
  LLM_MP(reasoning.include_thoughts);

  LLM_MP(openai_chat.n);
  LLM_MP(openai_chat.logprobs);
  LLM_MP(openai_chat.top_logprobs);
  LLM_MP(openai_chat.service_tier);
  LLM_MP(openai_chat.store);
  LLM_MP(openai_chat.prediction_text);

  LLM_MP(openai_responses.previous_response_id);
  LLM_MP(openai_responses.conversation_id);
  LLM_MP(openai_responses.store);
  LLM_MP(openai_responses.truncation);
  LLM_MP(openai_responses.include);
  LLM_MP(openai_responses.background);

  LLM_MP(anthropic.cache_system);
  LLM_MP(anthropic.cache_tools);
  LLM_MP(anthropic.beta_headers);

  LLM_MP(gemini.cached_content);
  LLM_MP(gemini.candidate_count);
  LLM_MP(gemini.safety_settings);
  LLM_MP(gemini.response_modalities);

  LLM_MP(openrouter.fallback_models);
  LLM_MP(openrouter.provider_routing);
  LLM_MP(openrouter.plugins);
#undef LLM_MP

  if (both_extra) {
    out.extra_body = deep_merge_json(std::move(base_extra), over.extra_body.value());
  }
}

}  // namespace

json deep_merge_json(json base, json const& over) {
  if (!base.is_object() || !over.is_object()) {
    return over;
  }
  for (auto it = over.begin(); it != over.end(); ++it) {
    if (it.value().is_object() && base.contains(it.key()) && base[it.key()].is_object()) {
      base[it.key()] = deep_merge_json(std::move(base[it.key()]), it.value());
    } else {
      base[it.key()] = it.value();
    }
  }
  return base;
}

std::vector<http_header> merge_headers(std::vector<http_header> const& base,
                                       std::vector<http_header> const& over) {
  std::vector<http_header> out = base;
  for (auto const& h : over) {
    auto it =
        std::ranges::find_if(out, [&](auto const& x) { return iequals_ascii(x.name, h.name); });
    if (it == out.end()) {
      out.push_back(h);
    } else {
      it->value = h.value;
    }
  }
  return out;
}

request_defaults merge_defaults(request_defaults const& base, request_defaults const& over) {
  request_defaults out;
  out.model = mp(base.model, over.model);
  out.system = mp(base.system, over.system);
  out.tools = mp(base.tools, over.tools);
  out.choice = mp(base.choice, over.choice);
  out.options = base.options;
  merge_options(out.options, over.options);
  out.extra_headers = merge_headers(base.extra_headers, over.extra_headers);
  out.timeout = mp(base.timeout, over.timeout);
  out.retry = mp(base.retry, over.retry);
  return out;
}

generate_request merge_request(request_defaults const& client_defaults,
                               request_defaults const& model_defaults,
                               generate_request const& call) {
  if (!call.inherit_defaults) {
    return call;
  }
  auto persisted = merge_defaults(client_defaults, model_defaults);
  generate_request out;
  out.model = mp(persisted.model, call.model);
  out.system = mp(persisted.system, call.system);
  out.messages = call.messages;
  out.tools = mp(persisted.tools, call.tools);
  out.choice = mp(persisted.choice, call.choice);
  out.options = persisted.options;
  merge_options(out.options, call.options);
  out.extra_headers = merge_headers(persisted.extra_headers, call.extra_headers);
  out.timeout = mp(persisted.timeout, call.timeout);
  out.retry = mp(persisted.retry, call.retry);
  out.inherit_defaults = true;
  return out;
}

}  // namespace llm::detail
