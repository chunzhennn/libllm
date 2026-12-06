#include <llm/protocol/openai_chat.hpp>

#include "detail/defaults_merge.hpp"
#include "detail/http_error.hpp"
#include "detail/pipeline.hpp"
#include "detail/protocol_common.hpp"
#include "detail/protocol_factory.hpp"
#include "detail/stream_core.hpp"
#include "detail/yyjson_codec.hpp"

#include <llm/visit.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llm::proto::openai_chat {
namespace {

using namespace llm::detail;

request defaults_to_native(request_defaults const& d, endpoint const& ep) {
  request out;
  out.model = d.model;
  out.tools = d.tools;
  out.choice = d.choice;
  if (d.options.max_tokens.is_cleared()) {
    out.max_tokens = unset;
    out.max_completion_tokens = unset;
  } else if (d.options.max_tokens.has_value()) {
    if (ep.dialect.chat_prefer_max_completion_tokens) {
      out.max_completion_tokens = d.options.max_tokens.value();
    } else {
      out.max_tokens = d.options.max_tokens.value();
    }
  }
  out.temperature = d.options.temperature;
  out.top_p = d.options.top_p;
  out.frequency_penalty = d.options.frequency_penalty;
  out.presence_penalty = d.options.presence_penalty;
  out.n = d.options.openai_chat.n;
  out.seed = d.options.seed;
  out.top_logprobs = d.options.openai_chat.top_logprobs;
  out.logprobs = d.options.openai_chat.logprobs;
  out.parallel_tool_calls = d.options.parallel_tool_calls;
  out.store = d.options.openai_chat.store;
  out.stop = d.options.stop;
  out.user = d.options.user;
  if (d.options.reasoning.effort.is_cleared()) {
    out.reasoning_effort = unset;
  } else if (d.options.reasoning.effort.has_value()) {
    out.reasoning_effort = std::string{to_string(d.options.reasoning.effort.value())};
  }
  out.service_tier = d.options.openai_chat.service_tier;
  out.format = d.options.format;
  if (d.options.openai_chat.prediction_text.is_cleared()) {
    out.prediction = unset;
  } else if (d.options.openai_chat.prediction_text.has_value()) {
    out.prediction =
        json{{"type", "content"}, {"content", d.options.openai_chat.prediction_text.value()}};
  }
  // Not part of Chat Completions itself: sent as vendor extension fields.
  json extra = json::object();
  if (auto v = d.options.top_k.resolve()) {
    extra["top_k"] = *v;
  }
  if (ep.dialect.openrouter_extensions) {
    if (auto v = d.options.reasoning.budget_tokens.resolve()) {
      extra["reasoning"]["max_tokens"] = *v;
    }
    if (auto v = d.options.reasoning.include_thoughts.resolve()) {
      extra["reasoning"]["exclude"] = !*v;
    }
  }
  merge_gateway_extras(d.options, ep, extra);
  if (!extra.empty()) {
    out.extra_body = std::move(extra);
  }
  out.capture_raw = d.options.capture_raw_response;
  out.extra_headers = d.extra_headers;
  out.timeout = d.timeout;
  out.retry = d.retry;
  return out;
}

request merge_native_requests(request const& base, request const& over) {
  if (!over.inherit_defaults) {
    return over;
  }
  request out;
  out.model = mp(base.model, over.model);
  out.messages = over.messages.empty() ? base.messages : over.messages;
  out.max_tokens = mp(base.max_tokens, over.max_tokens);
  out.max_completion_tokens = mp(base.max_completion_tokens, over.max_completion_tokens);
  out.temperature = mp(base.temperature, over.temperature);
  out.top_p = mp(base.top_p, over.top_p);
  out.frequency_penalty = mp(base.frequency_penalty, over.frequency_penalty);
  out.presence_penalty = mp(base.presence_penalty, over.presence_penalty);
  out.n = mp(base.n, over.n);
  out.seed = mp(base.seed, over.seed);
  out.top_logprobs = mp(base.top_logprobs, over.top_logprobs);
  out.logprobs = mp(base.logprobs, over.logprobs);
  out.parallel_tool_calls = mp(base.parallel_tool_calls, over.parallel_tool_calls);
  out.store = mp(base.store, over.store);
  out.stop = mp(base.stop, over.stop);
  out.user = mp(base.user, over.user);
  out.reasoning_effort = mp(base.reasoning_effort, over.reasoning_effort);
  out.service_tier = mp(base.service_tier, over.service_tier);
  out.tools = mp(base.tools, over.tools);
  out.choice = mp(base.choice, over.choice);
  out.format = mp(base.format, over.format);
  out.prediction = mp(base.prediction, over.prediction);
  out.logit_bias = mp(base.logit_bias, over.logit_bias);
  out.metadata = mp(base.metadata, over.metadata);
  out.capture_raw = mp(base.capture_raw, over.capture_raw);
  if (base.extra_body.has_value() && over.extra_body.has_value()) {
    out.extra_body = deep_merge_json(base.extra_body.value(), over.extra_body.value());
  } else {
    out.extra_body = mp(base.extra_body, over.extra_body);
  }
  out.extra_headers = merge_headers(base.extra_headers, over.extra_headers);
  out.timeout = mp(base.timeout, over.timeout);
  out.retry = mp(base.retry, over.retry);
  out.inherit_defaults = true;
  return out;
}

result<yyjson_mut_val*> encode_content_part(yy_mut_doc const& doc, content_part const& p) {
  return match(
      p,
      [&](text_part const& t) -> result<yyjson_mut_val*> {
        auto* o = doc.obj();
        doc.add_str(o, "type", "text");
        doc.add_str(o, "text", t.text);
        return o;
      },
      [&](image_part const& img) -> result<yyjson_mut_val*> {
        if (std::holds_alternative<image_part::file_id_source>(img.source)) {
          return std::unexpected(
              error{error_kind::unsupported_feature,
                    "OpenAI Chat Completions does not support image file_id; use URL or base64"});
        }
        auto* o = doc.obj();
        doc.add_str(o, "type", "image_url");
        auto* iu = doc.obj();
        doc.add_str(iu, "url", image_data_uri(img));
        if (img.detail != image_detail::automatic) {
          doc.add_str(iu, "detail", to_string(img.detail));
        } else {
          doc.add_str(iu, "detail", "auto");
        }
        doc.add_val(o, "image_url", iu);
        return o;
      },
      [&](audio_part const& aud) -> result<yyjson_mut_val*> {
        if (std::holds_alternative<audio_part::file_id_source>(aud.source)) {
          return std::unexpected(error{error_kind::unsupported_feature,
                                       "OpenAI Chat Completions does not support audio file_id"});
        }
        auto const& b = std::get<audio_part::base64_source>(aud.source);
        auto* o = doc.obj();
        doc.add_str(o, "type", "input_audio");
        auto* ia = doc.obj();
        doc.add_str(ia, "data", b.data);
        doc.add_str(ia, "format", b.format);
        doc.add_val(o, "input_audio", ia);
        return o;
      },
      [&](document_part const& d) -> result<yyjson_mut_val*> {
        if (std::holds_alternative<document_part::url_source>(d.source)) {
          return std::unexpected(
              error{error_kind::unsupported_feature,
                    "OpenAI Chat Completions file part requires base64 data or file_id"});
        }
        auto* o = doc.obj();
        doc.add_str(o, "type", "file");
        auto* f = doc.obj();
        if (!d.filename.empty()) {
          doc.add_str(f, "filename", d.filename);
        }
        if (auto const* b = std::get_if<document_part::base64_source>(&d.source)) {
          doc.add_str(f, "file_data", make_data_uri(b->media_type, b->data));
        } else if (auto const* fid = std::get_if<document_part::file_id_source>(&d.source)) {
          doc.add_str(f, "file_id", fid->file_id);
        }
        doc.add_val(o, "file", f);
        return o;
      },
      [&](tool_call_part const&) -> result<yyjson_mut_val*> {
        return std::unexpected(error{error_kind::invalid_request,
                                     "tool_call_part cannot appear inside content array"});
      },
      [&](tool_result_part const&) -> result<yyjson_mut_val*> {
        return std::unexpected(error{error_kind::invalid_request,
                                     "tool_result_part cannot appear inside content array"});
      },
      [&](reasoning_part const&) -> result<yyjson_mut_val*> {
        return std::unexpected(error{error_kind::invalid_request,
                                     "reasoning_part cannot appear inside content array"});
      },
      [&](refusal_part const& r) -> result<yyjson_mut_val*> {
        auto* o = doc.obj();
        doc.add_str(o, "type", "refusal");
        doc.add_str(o, "refusal", r.refusal);
        return o;
      },
      [&](raw_part const& r) -> result<yyjson_mut_val*> { return doc.from_json(r.payload); });
}

result<encoded_wire_request> encode_native_request(request const& req, endpoint const& ep,
                                                   bool stream,
                                                   bool allow_or_fallback_empty_model = false) {
  auto model = req.model.resolve().value_or("");
  if (auto v =
          validate_endpoint_and_model(ep, model, allow_or_fallback_empty_model, req.extra_body);
      !v) {
    return std::unexpected(v.error());
  }

  yy_mut_doc doc;
  auto* root = doc.obj();
  if (!model.empty()) {
    doc.add_str(root, "model", model);
  }

  auto* msgs = doc.arr();
  for (auto const& m : req.messages) {
    auto* msg = doc.obj();
    doc.add_str(msg, "role", to_string(m.role));
    if (!m.name.empty()) {
      doc.add_str(msg, "name", m.name);
    }
    if (!m.tool_call_id.empty()) {
      doc.add_str(msg, "tool_call_id", m.tool_call_id);
    }
    if (!m.refusal.empty()) {
      doc.add_str(msg, "refusal", m.refusal);
    }
    if (!m.reasoning.empty()) {
      // Vendor extension: the field the response used ("reasoning" behind OpenRouter, otherwise
      // the "reasoning_content" of DeepSeek/Qwen-style APIs).
      doc.add_str(msg, ep.dialect.openrouter_extensions ? "reasoning" : "reasoning_content",
                  m.reasoning);
    }

    if (std::holds_alternative<std::monostate>(m.content)) {
      doc.add_null(msg, "content");
    } else if (auto const* s = std::get_if<std::string>(&m.content)) {
      doc.add_str(msg, "content", *s);
    } else if (auto const* parts = std::get_if<std::vector<content_part>>(&m.content)) {
      if (parts->empty() && !m.tool_calls.empty()) {
        doc.add_null(msg, "content");
      } else {
        auto* carr = doc.arr();
        for (auto const& p : *parts) {
          // Tool calls live in the message's tool_calls, tool results in their own message, and
          // reasoning in chat_message::reasoning: none of them is a content part on the wire.
          if (std::holds_alternative<tool_call_part>(p) ||
              std::holds_alternative<tool_result_part>(p) ||
              std::holds_alternative<reasoning_part>(p)) {
            continue;
          }
          auto encoded_p = encode_content_part(doc, p);
          if (!encoded_p) {
            return std::unexpected(encoded_p.error());
          }
          doc.arr_add_val(carr, *encoded_p);
        }
        if (yyjson_mut_arr_size(carr) == 0U && !m.tool_calls.empty()) {
          doc.add_null(msg, "content");
        } else {
          doc.add_val(msg, "content", carr);
        }
      }
    }

    if (!m.tool_calls.empty()) {
      auto* tc_arr = doc.arr();
      for (auto const& tc : m.tool_calls) {
        auto* tco = doc.obj();
        doc.add_str(tco, "id", tc.id);
        doc.add_str(tco, "type", "function");
        auto* fn = doc.obj();
        doc.add_str(fn, "name", tc.name);
        doc.add_str(fn, "arguments", tc.arguments_json.empty() ? "{}" : tc.arguments_json);
        doc.add_val(tco, "function", fn);
        doc.arr_add_val(tc_arr, tco);
      }
      doc.add_val(msg, "tool_calls", tc_arr);
    }

    doc.arr_add_val(msgs, msg);
  }
  doc.add_val(root, "messages", msgs);

  if (auto v = req.max_completion_tokens.resolve()) {
    doc.add_int(root, "max_completion_tokens", *v);
  }
  if (auto v = req.max_tokens.resolve()) {
    doc.add_int(root, "max_tokens", *v);
  }
  if (auto v = req.temperature.resolve()) {
    doc.add_real(root, "temperature", *v);
  }
  if (auto v = req.top_p.resolve()) {
    doc.add_real(root, "top_p", *v);
  }
  if (auto v = req.frequency_penalty.resolve()) {
    doc.add_real(root, "frequency_penalty", *v);
  }
  if (auto v = req.presence_penalty.resolve()) {
    doc.add_real(root, "presence_penalty", *v);
  }
  if (auto v = req.n.resolve()) {
    doc.add_int(root, "n", *v);
  }
  if (auto v = req.seed.resolve()) {
    doc.add_int(root, "seed", *v);
  }
  if (auto v = req.logprobs.resolve()) {
    doc.add_bool(root, "logprobs", *v);
  }
  if (auto v = req.top_logprobs.resolve()) {
    doc.add_int(root, "top_logprobs", *v);
  }
  if (auto v = req.parallel_tool_calls.resolve()) {
    doc.add_bool(root, "parallel_tool_calls", *v);
  }
  if (auto v = req.store.resolve()) {
    doc.add_bool(root, "store", *v);
  }
  if (auto v = req.stop.resolve()) {
    auto* sarr = doc.arr();
    for (auto const& s : *v) {
      doc.arr_add_str(sarr, s);
    }
    doc.add_val(root, "stop", sarr);
  }
  if (auto v = req.user.resolve()) {
    doc.add_str(root, "user", *v);
  }
  if (auto v = req.reasoning_effort.resolve()) {
    doc.add_str(root, "reasoning_effort", *v);
  }
  if (auto v = req.service_tier.resolve()) {
    doc.add_str(root, "service_tier", *v);
  }

  if (auto v = req.format.resolve()) {
    match(
        v->value, [](response_format::plain_text const&) {},
        [&](response_format::json_object const&) {
          auto* f = doc.obj();
          doc.add_str(f, "type", "json_object");
          doc.add_val(root, "response_format", f);
        },
        [&](response_format::json_schema const& s) {
          auto* f = doc.obj();
          doc.add_str(f, "type", "json_schema");
          auto* js = doc.obj();
          doc.add_str(js, "name", s.name);
          if (!s.description.empty()) {
            doc.add_str(js, "description", s.description);
          }
          doc.add_json(js, "schema", s.schema);
          doc.add_bool(js, "strict", s.strict);
          doc.add_val(f, "json_schema", js);
          doc.add_val(root, "response_format", f);
        });
  }

  if (auto v = req.tools.resolve(); v && !v->empty()) {
    auto* tarr = doc.arr();
    for (auto const& t : *v) {
      auto* wrapper = doc.obj();
      doc.add_str(wrapper, "type", "function");
      auto* fn = doc.obj();
      doc.add_str(fn, "name", t.name);
      if (!t.description.empty()) {
        doc.add_str(fn, "description", t.description);
      }
      doc.add_json(fn, "parameters", t.parameters);
      if (t.strict.has_value()) {
        doc.add_bool(fn, "strict", *t.strict);
      }
      doc.add_val(wrapper, "function", fn);
      doc.arr_add_val(tarr, wrapper);
    }
    doc.add_val(root, "tools", tarr);

    if (auto c = req.choice.resolve()) {
      match(
          c->value,
          [&](tool_choice::automatic const&) { doc.add_str(root, "tool_choice", "auto"); },
          [&](tool_choice::none const&) { doc.add_str(root, "tool_choice", "none"); },
          [&](tool_choice::required const&) { doc.add_str(root, "tool_choice", "required"); },
          [&](tool_choice::named const& n) {
            auto* co = doc.obj();
            doc.add_str(co, "type", "function");
            auto* fn = doc.obj();
            doc.add_str(fn, "name", n.name);
            doc.add_val(co, "function", fn);
            doc.add_val(root, "tool_choice", co);
          });
    }
  }

  if (auto v = req.prediction.resolve()) {
    doc.add_json(root, "prediction", *v);
  }
  if (auto v = req.logit_bias.resolve()) {
    doc.add_json(root, "logit_bias", *v);
  }
  if (auto v = req.metadata.resolve()) {
    doc.add_json(root, "metadata", *v);
  }

  doc.add_bool(root, "stream", stream);
  if (stream && ep.dialect.chat_send_stream_include_usage) {
    auto* so = doc.obj();
    doc.add_bool(so, "include_usage", true);
    doc.add_val(root, "stream_options", so);
  }

  if (auto eb = req.extra_body.resolve(); eb && eb->is_object()) {
    doc.merge_object(root, *eb);
  }

  encoded_wire_request wire;
  wire.path = "/chat/completions";
  auto body = doc.dump(root);
  if (!body) {
    return std::unexpected(error{error_kind::serialization, "failed to serialize request body"});
  }
  wire.body = std::move(*body);
  return wire;
}

usage_info parse_native_usage(yyjson_val* u) {
  usage_info out;
  if (u == nullptr || !yyjson_is_obj(u)) {
    return out;
  }
  out.prompt_tokens = yy_int(u, "prompt_tokens", 0);
  out.completion_tokens = yy_int(u, "completion_tokens", 0);
  out.total_tokens = yy_int(u, "total_tokens", out.prompt_tokens + out.completion_tokens);
  if (yyjson_val* pd = yy_obj(u, "prompt_tokens_details")) {
    out.prompt_tokens_details = yyjson_to_nlohmann(pd);
  }
  if (yyjson_val* cd = yy_obj(u, "completion_tokens_details")) {
    out.completion_tokens_details = yyjson_to_nlohmann(cd);
  }
  out.cost = yy_opt_num(u, "cost");
  return out;
}

token_usage native_usage_to_unified(usage_info const& u) {
  token_usage out;
  out.input_tokens = u.prompt_tokens;
  out.output_tokens = u.completion_tokens;
  out.total_tokens = u.total_tokens;
  out.cost_usd = u.cost;
  if (u.prompt_tokens_details && u.prompt_tokens_details->is_object()) {
    out.cache_read_tokens = u.prompt_tokens_details->value("cached_tokens", 0LL);
    out.cache_write_tokens = u.prompt_tokens_details->value("cache_write_tokens", 0LL);
  }
  if (u.completion_tokens_details && u.completion_tokens_details->is_object()) {
    out.reasoning_tokens = u.completion_tokens_details->value("reasoning_tokens", 0LL);
  }
  return out;
}

chat_message parse_native_message(yyjson_val* msg) {
  chat_message out;
  out.role = role::assistant;
  if (msg == nullptr || !yyjson_is_obj(msg)) {
    return out;
  }
  if (auto r = yy_opt_str(msg, "role")) {
    out.role = parse_role(*r);
  }
  out.name = yy_string(msg, "name");
  out.tool_call_id = yy_string(msg, "tool_call_id");
  out.refusal = yy_string(msg, "refusal");
  if (auto r = yy_opt_str(msg, "reasoning")) {
    out.reasoning = std::move(*r);
  } else if (auto rc = yy_opt_str(msg, "reasoning_content")) {
    out.reasoning = std::move(*rc);
  }

  yyjson_val* c = yyjson_obj_get(msg, "content");
  if (c == nullptr || yyjson_is_null(c)) {
    out.content = std::monostate{};
  } else if (yyjson_is_str(c)) {
    out.content = std::string{yyjson_get_str(c), yyjson_get_len(c)};
  } else if (yyjson_is_arr(c)) {
    std::vector<content_part> parts;
    yyjson_val* item = nullptr;
    yyjson_arr_iter iter = yyjson_arr_iter_with(c);
    while ((item = yyjson_arr_iter_next(&iter)) != nullptr) {
      if (yyjson_is_str(item)) {
        parts.push_back(text_part{std::string{yyjson_get_str(item), yyjson_get_len(item)}});
      } else if (yyjson_is_obj(item)) {
        auto type = yy_str(item, "type");
        if (type == "text") {
          parts.push_back(text_part{yy_string(item, "text")});
        } else if (type == "refusal") {
          parts.push_back(refusal_part{yy_string(item, "refusal")});
        } else if (type == "thinking" || type == "reasoning") {
          parts.push_back(
              reasoning_part{.text = yy_string(item, "thinking", yy_string(item, "text"))});
        } else {
          parts.push_back(
              raw_part{protocol_kind::openai_chat, std::string{type}, yyjson_to_nlohmann(item)});
        }
      }
    }
    out.content = std::move(parts);
  }

  if (yyjson_val* tcs = yy_arr(msg, "tool_calls")) {
    yyjson_val* tc = nullptr;
    yyjson_arr_iter iter = yyjson_arr_iter_with(tcs);
    while ((tc = yyjson_arr_iter_next(&iter)) != nullptr) {
      if (!yyjson_is_obj(tc)) {
        continue;
      }
      tool_call_part call;
      call.id = yy_string(tc, "id");
      if (yyjson_val* fn = yy_obj(tc, "function")) {
        call.name = yy_string(fn, "name");
        call.arguments_json = yy_string(fn, "arguments", "{}");
        if (call.arguments_json.empty()) {
          call.arguments_json = "{}";
        }
      }
      out.tool_calls.push_back(std::move(call));
    }
  }
  return out;
}

result<response> decode_native_response(std::string_view body, std::string_view request_id,
                                        bool capture_raw) {
  auto doc = read_yyjson(body);
  if (!doc) {
    return std::unexpected(doc.error());
  }
  if (!yyjson_is_obj(doc->root)) {
    return std::unexpected(
        error{error_kind::decode, "Chat Completions response must be a JSON object"});
  }
  if (yyjson_val* err_val = yyjson_obj_get(doc->root, "error");
      err_val != nullptr && !yyjson_is_null(err_val)) {
    return std::unexpected(
        vendor_error_from_yyjson(err_val, "OpenAI Chat provider error", 200, request_id));
  }

  response out;
  out.id = yy_string(doc->root, "id");
  out.object = yy_string(doc->root, "object");
  out.model = yy_string(doc->root, "model");
  out.system_fingerprint = yy_string(doc->root, "system_fingerprint");
  out.service_tier = yy_string(doc->root, "service_tier");
  out.created = yy_int(doc->root, "created", 0);
  out.request_id = std::string{request_id};
  if (yyjson_val* u = yy_obj(doc->root, "usage")) {
    out.usage = parse_native_usage(u);
  }

  if (yyjson_val* choices = yy_arr(doc->root, "choices")) {
    yyjson_val* c = nullptr;
    yyjson_arr_iter iter = yyjson_arr_iter_with(choices);
    while ((c = yyjson_arr_iter_next(&iter)) != nullptr) {
      if (!yyjson_is_obj(c)) {
        continue;
      }
      choice ch;
      ch.index = static_cast<std::int32_t>(yy_int(c, "index", 0));
      ch.message = parse_native_message(yy_obj(c, "message"));
      ch.finish_reason = yy_string(c, "finish_reason");
      ch.native_finish_reason = yy_string(c, "native_finish_reason", ch.finish_reason);
      ch.reason =
          with_tool_calls(parse_stop_reason(ch.finish_reason), !ch.message.tool_calls.empty());
      if (yyjson_val* lp = yyjson_obj_get(c, "logprobs"); lp != nullptr && !yyjson_is_null(lp)) {
        ch.logprobs = yyjson_to_nlohmann(lp);
      }
      out.choices.push_back(std::move(ch));
    }
  }

  std::ranges::sort(out.choices, {}, &choice::index);
  if (capture_raw) {
    out.raw = yyjson_to_nlohmann(doc->root);
  }
  return out;
}

llm::message native_message_to_unified(chat_message const& m) {
  llm::message out;
  out.role = m.role;
  out.name = m.name;
  if (!m.reasoning.empty()) {
    out.parts.push_back(reasoning_part{.text = m.reasoning});
  }
  if (auto const* s = std::get_if<std::string>(&m.content)) {
    if (!s->empty()) {
      out.parts.push_back(text_part{*s});
    }
  } else if (auto const* parts = std::get_if<std::vector<content_part>>(&m.content)) {
    for (auto const& p : *parts) {
      out.parts.push_back(p);
    }
  }
  if (!m.refusal.empty()) {
    out.parts.push_back(refusal_part{m.refusal});
  }
  for (auto const& tc : m.tool_calls) {
    out.parts.push_back(tc);
  }
  if (!m.tool_call_id.empty()) {
    tool_result_part tr;
    tr.call_id = m.tool_call_id;
    tr.content = {text_part{content_text(out.parts)}};
    out.parts = {std::move(tr)};
  }
  return out;
}

llm::response native_response_to_unified(response const& r) {
  llm::response out;
  out.protocol = protocol_kind::openai_chat;
  out.id = r.id;
  out.model = r.model;
  out.request_id = r.request_id;
  out.usage = native_usage_to_unified(r.usage);
  out.raw_response = r.raw;

  bool primary_set = false;
  for (auto const& ch : r.choices) {
    llm::message m = native_message_to_unified(ch.message);
    if (!primary_set) {
      out.message = std::move(m);
      out.finish_reason = ch.reason;
      out.native_finish_reason =
          ch.native_finish_reason.empty() ? ch.finish_reason : ch.native_finish_reason;
      primary_set = true;
    } else {
      out.alternatives.push_back(std::move(m));
    }
  }
  out.finish_reason = with_tool_calls(out.finish_reason, out.has_tool_calls());
  return out;
}

// Options go through the same mapping that serves native client_views (defaults_to_native), so a
// client-level default and a per-call value reach the wire identically on both layers.
request unified_to_native_request(generate_request const& req, endpoint const& ep) {
  request out = defaults_to_native(
      request_defaults{
          .model = req.model,
          .system = req.system,
          .tools = req.tools,
          .choice = req.choice,
          .options = req.options,
          .extra_headers = req.extra_headers,
          .timeout = req.timeout,
          .retry = req.retry,
      },
      ep);
  out.inherit_defaults = false;

  if (auto sys = req.system.resolve(); sys && !sys->empty()) {
    chat_message sm;
    sm.role = role::system;
    sm.content = *sys;
    out.messages.push_back(std::move(sm));
  }

  for (auto const& m : req.messages) {
    if (m.role == role::tool) {
      for (auto const& p : m.parts) {
        if (auto const* tr = std::get_if<tool_result_part>(&p)) {
          chat_message tm;
          tm.role = role::tool;
          tm.tool_call_id = tr->call_id;
          if (tr->content.size() == 1U && std::holds_alternative<text_part>(tr->content[0])) {
            tm.content = std::get<text_part>(tr->content[0]).text;
          } else if (tr->content.size() == 1U && std::holds_alternative<json>(tr->content[0])) {
            tm.content = dump_json_yy(std::get<json>(tr->content[0]));
          } else if (tr->content.empty()) {
            tm.content = std::string{};
          } else {
            std::vector<content_part> items;
            for (auto const& item : tr->content) {
              if (auto const* t = std::get_if<text_part>(&item)) {
                items.push_back(*t);
              } else if (auto const* i = std::get_if<image_part>(&item)) {
                items.push_back(*i);
              } else if (auto const* j = std::get_if<json>(&item)) {
                items.push_back(text_part{dump_json_yy(*j)});
              }
            }
            tm.content = std::move(items);
          }
          out.messages.push_back(std::move(tm));
        }
      }
      continue;
    }

    chat_message cm;
    cm.role = m.role;
    cm.name = m.name;
    std::vector<content_part> visible;
    for (auto const& p : m.parts) {
      if (auto const* tc = std::get_if<tool_call_part>(&p)) {
        cm.tool_calls.push_back(*tc);
      } else if (auto const* rp = std::get_if<reasoning_part>(&p)) {
        // Chat Completions cannot carry reasoning in history unless the backend supports the
        // extension; otherwise there is nothing to replay and the part is dropped.
        if (ep.dialect.chat_replay_reasoning && !rp->redacted) {
          if (!cm.reasoning.empty()) {
            cm.reasoning += "\n";
          }
          cm.reasoning += rp->text;
        }
      } else if (auto const* rf = std::get_if<refusal_part>(&p)) {
        if (m.role == role::assistant && visible.empty()) {
          cm.refusal += rf->refusal;
        } else {
          visible.push_back(*rf);
        }
      } else if (!std::holds_alternative<tool_result_part>(p)) {
        visible.push_back(p);
      }
    }

    if (visible.empty()) {
      if (!cm.tool_calls.empty() || !cm.refusal.empty()) {
        cm.content = std::monostate{};
      } else {
        cm.content = std::string{};
      }
    } else if (visible.size() == 1U && std::holds_alternative<text_part>(visible[0])) {
      cm.content = std::get<text_part>(visible[0]).text;
    } else {
      cm.content = std::move(visible);
    }
    out.messages.push_back(std::move(cm));
  }

  return out;
}

struct chat_stream_aggregator {
  struct tool_acc {
    std::string id;
    std::string name;
    std::string arguments_json;
  };
  struct choice_acc {
    std::string text;
    std::string reasoning;
    std::string refusal;
    std::string finish_reason;
    std::string native_finish_reason;
    stop_reason reason = stop_reason::none;
    std::vector<tool_acc> tools;
  };

  bool capture_raw = false;
  bool saw_any_frame = false;
  bool saw_done = false;
  bool saw_any_finish = false;
  std::string id;
  std::string model;
  std::string system_fingerprint;
  std::int64_t created = 0;
  std::optional<usage_info> usage;
  std::map<std::int32_t, choice_acc> choices;
  std::vector<json> raw_events;

  explicit chat_stream_aggregator(bool capture) : capture_raw(capture) {}

  // `partial` aggregates whatever arrived so far instead of insisting on a complete stream.
  result<response> build_final(std::string_view request_id, bool partial = false) const {
    if (!partial && (!saw_any_frame || (!saw_done && !saw_any_finish))) {
      return std::unexpected(
          error{error_kind::protocol, "OpenAI Chat SSE stream ended before completion"});
    }
    response out;
    out.id = id;
    out.object = "chat.completion";
    out.model = model;
    out.system_fingerprint = system_fingerprint;
    out.created = created;
    out.request_id = std::string{request_id};
    if (usage) {
      out.usage = *usage;
    }
    for (auto const& [idx, st] : choices) {
      choice ch;
      ch.index = idx;
      ch.message.role = role::assistant;
      ch.message.reasoning = st.reasoning;
      ch.message.refusal = st.refusal;
      for (auto const& t : st.tools) {
        if (!t.id.empty() || !t.name.empty()) {
          ch.message.tool_calls.push_back(tool_call_part{
              .id = t.id,
              .name = t.name,
              .arguments_json = t.arguments_json.empty() ? "{}" : t.arguments_json,
          });
        }
      }
      if (st.text.empty() && !ch.message.tool_calls.empty()) {
        ch.message.content = std::monostate{};
      } else {
        ch.message.content = st.text;
      }
      ch.finish_reason = st.finish_reason;
      ch.native_finish_reason =
          st.native_finish_reason.empty() ? st.finish_reason : st.native_finish_reason;
      ch.reason = with_tool_calls(st.reason, !ch.message.tool_calls.empty());
      out.choices.push_back(std::move(ch));
    }
    if (capture_raw && !raw_events.empty()) {
      out.raw = raw_events;
    }
    return out;
  }
};

// Parses one SSE frame (a chat.completion.chunk) and folds it into the aggregator. This is the one
// parsing and aggregation path behind both the native and the unified stream decoder.
class chat_stream_core {
 public:
  explicit chat_stream_core(bool capture_raw) : agg_(capture_raw) {}

  // A missing optional is the "[DONE]" sentinel.
  result<std::optional<chunk>> on_event(std::string_view, std::string_view data) {
    if (data == "[DONE]") {
      agg_.saw_done = true;
      return std::nullopt;
    }
    auto doc = read_yyjson(data);
    if (!doc) {
      return std::unexpected(doc.error());
    }
    if (!yyjson_is_obj(doc->root)) {
      return std::unexpected(error{error_kind::decode, "SSE chunk must be a JSON object"});
    }
    if (yyjson_val* err_val = yyjson_obj_get(doc->root, "error");
        err_val != nullptr && !yyjson_is_null(err_val)) {
      return std::unexpected(vendor_error_from_yyjson(err_val, "OpenAI Chat stream error", 200));
    }

    agg_.saw_any_frame = true;
    chunk ck;
    ck.id = yy_string(doc->root, "id");
    ck.model = yy_string(doc->root, "model");
    ck.system_fingerprint = yy_string(doc->root, "system_fingerprint");
    ck.created = yy_int(doc->root, "created", 0);

    if (!ck.id.empty()) {
      agg_.id = ck.id;
    }
    if (!ck.model.empty()) {
      agg_.model = ck.model;
    }
    if (!ck.system_fingerprint.empty()) {
      agg_.system_fingerprint = ck.system_fingerprint;
    }
    if (ck.created != 0) {
      agg_.created = ck.created;
    }

    if (yyjson_val* u = yy_obj(doc->root, "usage")) {
      ck.usage = parse_native_usage(u);
      agg_.usage = ck.usage;
    }

    if (yyjson_val* choices = yy_arr(doc->root, "choices")) {
      yyjson_val* c = nullptr;
      yyjson_arr_iter iter = yyjson_arr_iter_with(choices);
      while ((c = yyjson_arr_iter_next(&iter)) != nullptr) {
        if (!yyjson_is_obj(c)) {
          continue;
        }
        auto idx = static_cast<std::int32_t>(yy_int(c, "index", 0));
        auto& st = agg_.choices[idx];

        choice_delta cd;
        cd.index = idx;
        if (yyjson_val* delta = yy_obj(c, "delta")) {
          cd.role = yy_opt_str(delta, "role");
          if (auto content = yy_opt_str(delta, "content")) {
            st.text += *content;
            cd.content = std::move(*content);
          }
          if (auto r = yy_opt_str(delta, "reasoning")) {
            st.reasoning += *r;
            cd.reasoning = std::move(*r);
          } else if (auto rc = yy_opt_str(delta, "reasoning_content")) {
            st.reasoning += *rc;
            cd.reasoning = std::move(*rc);
          }
          if (auto rf = yy_opt_str(delta, "refusal")) {
            st.refusal += *rf;
            cd.refusal = std::move(*rf);
          }
          if (yyjson_val* tcs = yy_arr(delta, "tool_calls")) {
            yyjson_val* tc = nullptr;
            yyjson_arr_iter tc_iter = yyjson_arr_iter_with(tcs);
            while ((tc = yyjson_arr_iter_next(&tc_iter)) != nullptr) {
              if (!yyjson_is_obj(tc)) {
                continue;
              }
              auto ti = static_cast<std::size_t>(std::max<std::int64_t>(0, yy_int(tc, "index", 0)));
              if (st.tools.size() <= ti) {
                st.tools.resize(ti + 1U);
              }
              auto& tool = st.tools[ti];
              auto id = yy_string(tc, "id");
              std::string name;
              std::string args;
              if (yyjson_val* fn = yy_obj(tc, "function")) {
                name = yy_string(fn, "name");
                args = yy_string(fn, "arguments");
              }
              if (!id.empty()) {
                tool.id = id;
              }
              if (!name.empty()) {
                tool.name = name;
              }
              tool.arguments_json += args;
              cd.tool_calls.push_back(tool_call_delta{.index = ti,
                                                      .id = id.empty() ? tool.id : id,
                                                      .name = std::move(name),
                                                      .arguments_delta = std::move(args)});
            }
          }
        }

        if (auto fr = yy_opt_str(c, "finish_reason"); fr && !fr->empty()) {
          cd.finish_reason = *fr;
          cd.native_finish_reason = yy_string(c, "native_finish_reason", *fr);
          cd.reason = parse_stop_reason(cd.finish_reason);
          st.finish_reason = cd.finish_reason;
          st.native_finish_reason = cd.native_finish_reason;
          st.reason = cd.reason;
          agg_.saw_any_finish = true;
        }
        ck.choices.push_back(std::move(cd));
      }
    }

    if (agg_.capture_raw) {
      json raw_json = yyjson_to_nlohmann(doc->root);
      ck.raw = raw_json;
      agg_.raw_events.push_back(std::move(raw_json));
    }

    return std::optional<chunk>(std::move(ck));
  }

  result<response> finish(std::string_view request_id) const {
    return agg_.build_final(request_id);
  }

  // Aggregates what was received so far: the completeness checks of finish() are skipped.
  result<response> finish_partial(std::string_view request_id) const {
    return agg_.build_final(request_id, true);
  }

  const chat_stream_aggregator& state() const noexcept { return agg_; }

 private:
  chat_stream_aggregator agg_;
};

using native_chat_stream_decoder = core_stream_decoder<chunk, response, chat_stream_core>;

// The Unified view of the same state machine. A tool call is announced once its slot carries an id
// or a name, fed argument deltas, and completed when its choice finishes or "[DONE]" arrives.
class unified_chat_stream_decoder final : public stream_decoder {
 public:
  explicit unified_chat_stream_decoder(bool capture_raw) : core_(capture_raw) {}

  task<result<bool>> on_sse_event(std::string_view event_name, std::string_view data,
                                  event_emitter& emit) override {
    auto frame = core_.on_event(event_name, data);
    if (!frame) {
      co_return std::unexpected(frame.error());
    }
    if (!*frame) {
      co_return co_await flush_all(emit);
    }
    co_return co_await project(std::move(**frame), emit);
  }

  result<llm::response> finish(std::string_view request_id) override {
    auto nat = core_.finish(request_id);
    if (!nat) {
      return std::unexpected(nat.error());
    }
    return native_response_to_unified(*nat);
  }

  result<llm::response> finish_partial(std::string_view request_id) override {
    auto nat = core_.finish_partial(request_id);
    if (!nat) {
      return std::unexpected(nat.error());
    }
    return native_response_to_unified(*nat);
  }

 private:
  task<bool> project(chunk&& ck, event_emitter& emit) {
    auto const& agg = core_.state();
    if (!started_ && (!agg.id.empty() || !agg.model.empty())) {
      started_ = true;
      if (!co_await emit(stream_events::message_start{agg.id, agg.model})) {
        co_return false;
      }
    }

    if (ck.usage) {
      if (!co_await emit(stream_events::usage_update{native_usage_to_unified(*ck.usage)})) {
        co_return false;
      }
    }

    for (auto& cd : ck.choices) {
      auto choice_idx = static_cast<std::size_t>(std::max<std::int32_t>(0, cd.index));
      auto const& st = agg.choices.at(cd.index);

      if (cd.content && !cd.content->empty()) {
        if (!co_await emit(stream_events::text_delta{choice_idx, 0U, std::move(*cd.content)})) {
          co_return false;
        }
      }
      if (cd.reasoning && !cd.reasoning->empty()) {
        if (!co_await emit(
                stream_events::reasoning_delta{choice_idx, 0U, std::move(*cd.reasoning), {}})) {
          co_return false;
        }
      }
      for (auto const& td : cd.tool_calls) {
        auto const& tool = st.tools.at(td.index);
        auto key = std::make_pair(cd.index, td.index);
        if (!started_tools_.contains(key) && (!tool.id.empty() || !tool.name.empty())) {
          started_tools_.insert(key);
          if (!co_await emit(
                  stream_events::tool_call_start{choice_idx, td.index, tool.id, tool.name, {}})) {
            co_return false;
          }
        }
        if (!td.arguments_delta.empty()) {
          if (!co_await emit(stream_events::tool_call_delta{choice_idx, td.index, tool.id,
                                                            td.arguments_delta})) {
            co_return false;
          }
        }
      }
      if (cd.refusal && !cd.refusal->empty()) {
        if (!co_await emit(stream_events::refusal_delta{choice_idx, 0U, std::move(*cd.refusal)})) {
          co_return false;
        }
      }
      if (!cd.finish_reason.empty()) {
        if (!co_await flush_choice(cd.index, choice_idx, emit)) {
          co_return false;
        }
        if (!co_await emit(stream_events::message_finish{
                choice_idx, with_tool_calls(st.reason, !st.tools.empty()),
                st.native_finish_reason})) {
          co_return false;
        }
      }
    }
    co_return true;
  }

  task<bool> flush_choice(std::int32_t choice, std::size_t choice_idx, event_emitter& emit) {
    auto const& tools = core_.state().choices.at(choice).tools;
    for (std::size_t i = 0; i < tools.size(); ++i) {
      auto key = std::make_pair(choice, i);
      if (!started_tools_.contains(key) || done_tools_.contains(key)) {
        continue;
      }
      done_tools_.insert(key);
      auto const& t = tools[i];
      tool_call_part call{.id = t.id,
                          .name = t.name,
                          .arguments_json = t.arguments_json.empty() ? "{}" : t.arguments_json};
      if (!co_await emit(stream_events::tool_call_done{choice_idx, i, std::move(call)})) {
        co_return false;
      }
    }
    co_return true;
  }

  task<bool> flush_all(event_emitter& emit) {
    for (auto const& [choice, st] : core_.state().choices) {
      (void)st;
      if (!co_await flush_choice(
              choice, static_cast<std::size_t>(std::max<std::int32_t>(0, choice)), emit)) {
        co_return false;
      }
    }
    co_return true;
  }

  chat_stream_core core_;
  bool started_ = false;
  std::set<std::pair<std::int32_t, std::size_t>> started_tools_;
  std::set<std::pair<std::int32_t, std::size_t>> done_tools_;
};

class chat_adapter final : public protocol_adapter {
 public:
  protocol_kind kind() const noexcept override { return protocol_kind::openai_chat; }

  result<encoded_wire_request> encode_request(generate_request const& req, endpoint const& ep,
                                              bool stream) const override {
    if (auto v = validate_req(req, ep); !v) {
      return std::unexpected(v.error());
    }
    bool allow_empty_model = ep.dialect.openrouter_extensions &&
                             req.options.openrouter.fallback_models.has_value() &&
                             !req.options.openrouter.fallback_models.value().empty();
    auto nat = unified_to_native_request(req, ep);
    return encode_native_request(nat, ep, stream, allow_empty_model);
  }

  result<llm::response> decode_response(std::string_view body, std::string_view request_id,
                                        bool capture_raw) const override {
    auto nat = decode_native_response(body, request_id, capture_raw);
    if (!nat) {
      return std::unexpected(nat.error());
    }
    return native_response_to_unified(*nat);
  }

  std::unique_ptr<stream_decoder> make_stream_decoder(endpoint const&,
                                                      bool capture_raw) const override {
    return std::make_unique<unified_chat_stream_decoder>(capture_raw);
  }
};

request resolve_view_request(client_core const& core, endpoint const& ep,
                             request const& view_defaults, request const& call) {
  if (!call.inherit_defaults) {
    return call;
  }
  auto client_defs = core.defaults.load(std::memory_order_acquire);
  auto base = defaults_to_native(*client_defs, ep);
  auto mid = merge_native_requests(base, view_defaults);
  return merge_native_requests(mid, call);
}

}  // namespace

task<result<response>> client_view::create(request req) const {
  auto effective = resolve_view_request(*core_, endpoint_, defaults_, req);
  auto wire = encode_native_request(effective, endpoint_, false);
  if (!wire) {
    co_return std::unexpected(wire.error());
  }
  bool capture_raw = effective.capture_raw.resolve().value_or(true);
  execution_params params{
      .ep = endpoint_,
      .proto = protocol_kind::openai_chat,
      .model = effective.model.resolve().value_or(""),
      .extra_headers = std::move(effective.extra_headers),
      .timeout = effective.timeout.resolve(),
      .retry = effective.retry.resolve(),
  };
  co_return co_await core_->execute_unary_custom<response>(
      std::move(params), std::move(*wire),
      [capture_raw](std::string_view body, std::string_view rid) {
        return decode_native_response(body, rid, capture_raw);
      });
}

task<result<chat_stream>> client_view::create_stream(request req) const {
  auto effective = resolve_view_request(*core_, endpoint_, defaults_, req);
  auto wire = encode_native_request(effective, endpoint_, true);
  if (!wire) {
    co_return std::unexpected(wire.error());
  }
  bool capture_raw_stream = effective.capture_raw.resolve().value_or(false);
  bool capture_raw_fallback = effective.capture_raw.resolve().value_or(true);
  execution_params params{
      .ep = endpoint_,
      .proto = protocol_kind::openai_chat,
      .model = effective.model.resolve().value_or(""),
      .extra_headers = std::move(effective.extra_headers),
      .timeout = effective.timeout.resolve(),
      .retry = effective.retry.resolve(),
  };
  co_return co_await core_->execute_stream_custom<chunk, response>(
      std::move(params), std::move(*wire),
      [capture_raw_stream]() -> std::unique_ptr<typed_stream_decoder<chunk, response>> {
        return std::make_unique<native_chat_stream_decoder>(capture_raw_stream);
      },
      [capture_raw_fallback](std::string_view body, std::string_view rid) {
        return decode_native_response(body, rid, capture_raw_fallback);
      });
}

client_view client_view::with_defaults(request defaults) const {
  auto copy = *this;
  copy.defaults_ = merge_native_requests(copy.defaults_, defaults);
  return copy;
}

client_view client_view::with_default_headers(std::vector<http_header> headers) const {
  auto copy = *this;
  copy.defaults_.extra_headers = merge_headers(copy.defaults_.extra_headers, headers);
  return copy;
}

client_view client_view::with_timeout(timeout_policy timeout) const {
  auto copy = *this;
  copy.defaults_.timeout = std::move(timeout);
  return copy;
}

client_view client_view::with_retry(retry_policy retry) const {
  auto copy = *this;
  copy.defaults_.retry = std::move(retry);
  return copy;
}

}  // namespace llm::proto::openai_chat

namespace llm::detail {
std::shared_ptr<protocol_adapter> make_openai_chat_adapter() {
  return std::make_shared<proto::openai_chat::chat_adapter>();
}
}  // namespace llm::detail
