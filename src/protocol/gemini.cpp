#include <llm/protocol/gemini.hpp>

#include "detail/base64.hpp"
#include "detail/defaults_merge.hpp"
#include "detail/http_error.hpp"
#include "detail/pipeline.hpp"
#include "detail/protocol_common.hpp"
#include "detail/protocol_factory.hpp"
#include "detail/stream_core.hpp"
#include "detail/url.hpp"
#include "detail/yyjson_codec.hpp"

#include <llm/visit.hpp>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llm::proto::gemini {
namespace {

using namespace llm::detail;

std::string effort_to_gemini_level(reasoning_effort eff) {
  switch (eff) {
    case reasoning_effort::minimal:
      return "MINIMAL";
    case reasoning_effort::low:
      return "LOW";
    case reasoning_effort::medium:
      return "MEDIUM";
    case reasoning_effort::high:
    case reasoning_effort::xhigh:
      return "HIGH";
    case reasoning_effort::none:
      return {};
  }
  return "MEDIUM";
}

request defaults_to_native(request_defaults const& d) {
  request out;
  out.model = d.model;
  if (d.system.is_cleared()) {
    out.system_instruction = unset;
  } else if (d.system.has_value() && !d.system.value().empty()) {
    out.system_instruction =
        content{.role = "user", .parts = {text_part{.text = d.system.value()}}};
  }
  out.generation.max_output_tokens = d.options.max_tokens;
  out.generation.temperature = d.options.temperature;
  out.generation.top_p = d.options.top_p;
  out.generation.top_k = d.options.top_k;
  out.generation.candidate_count = d.options.gemini.candidate_count;
  out.generation.seed = d.options.seed;
  out.generation.presence_penalty = d.options.presence_penalty;
  out.generation.frequency_penalty = d.options.frequency_penalty;
  out.generation.stop_sequences = d.options.stop;
  out.generation.response_modalities = d.options.gemini.response_modalities;
  out.generation.thinking.include_thoughts = d.options.reasoning.include_thoughts;
  out.generation.thinking.thinking_budget = d.options.reasoning.budget_tokens;

  if (d.options.reasoning.effort.is_cleared()) {
    out.generation.thinking.thinking_level = unset;
  } else if (auto eff = d.options.reasoning.effort.resolve()) {
    if (*eff == reasoning_effort::none) {
      if (!out.generation.thinking.thinking_budget.has_value()) {
        out.generation.thinking.thinking_budget = 0;
      }
    } else {
      out.generation.thinking.thinking_level = effort_to_gemini_level(*eff);
    }
  }

  if (d.options.format.is_cleared()) {
    out.generation.response_mime_type = unset;
    out.generation.response_json_schema = unset;
  } else if (auto fmt = d.options.format.resolve()) {
    match(
        fmt->value, [](response_format::plain_text const&) {},
        [&](response_format::json_object const&) {
          out.generation.response_mime_type = std::string{"application/json"};
        },
        [&](response_format::json_schema const& s) {
          out.generation.response_mime_type = std::string{"application/json"};
          out.generation.response_json_schema = s.schema;
        });
  }

  if (d.tools.is_cleared()) {
    out.tools = unset;
  } else if (d.tools.has_value() && !d.tools.value().empty()) {
    function_declarations_tool fdt;
    for (auto const& t : d.tools.value()) {
      fdt.function_declarations.push_back(function_declaration{
          .name = t.name,
          .description = t.description,
          .parameters_json_schema = t.parameters,
      });
    }
    out.tools = std::vector<tool_def>{std::move(fdt)};
  }

  if (d.choice.is_cleared()) {
    out.tool_cfg = unset;
  } else if (auto c = d.choice.resolve()) {
    out.tool_cfg = match(
        c->value, [](llm::tool_choice::automatic const&) { return tool_config{"AUTO", {}}; },
        [](llm::tool_choice::none const&) { return tool_config{"NONE", {}}; },
        [](llm::tool_choice::required const&) { return tool_config{"ANY", {}}; },
        [](llm::tool_choice::named const& n) { return tool_config{"ANY", {n.name}}; });
  }

  out.safety_settings = d.options.gemini.safety_settings;
  out.cached_content = d.options.gemini.cached_content;
  out.extra_body = d.options.extra_body;
  out.capture_raw = d.options.capture_raw_response;
  out.extra_headers = d.extra_headers;
  out.timeout = d.timeout;
  out.retry = d.retry;
  return out;
}

generation_config merge_generation(generation_config const& base, generation_config const& over) {
  generation_config out;
  out.max_output_tokens = mp(base.max_output_tokens, over.max_output_tokens);
  out.top_k = mp(base.top_k, over.top_k);
  out.candidate_count = mp(base.candidate_count, over.candidate_count);
  out.seed = mp(base.seed, over.seed);
  out.temperature = mp(base.temperature, over.temperature);
  out.top_p = mp(base.top_p, over.top_p);
  out.presence_penalty = mp(base.presence_penalty, over.presence_penalty);
  out.frequency_penalty = mp(base.frequency_penalty, over.frequency_penalty);
  out.stop_sequences = mp(base.stop_sequences, over.stop_sequences);
  out.response_mime_type = mp(base.response_mime_type, over.response_mime_type);
  out.response_json_schema = mp(base.response_json_schema, over.response_json_schema);
  out.response_modalities = mp(base.response_modalities, over.response_modalities);
  out.thinking.include_thoughts =
      mp(base.thinking.include_thoughts, over.thinking.include_thoughts);
  out.thinking.thinking_budget = mp(base.thinking.thinking_budget, over.thinking.thinking_budget);
  out.thinking.thinking_level = mp(base.thinking.thinking_level, over.thinking.thinking_level);
  return out;
}

request merge_native_requests(request const& base, request const& over) {
  if (!over.inherit_defaults) {
    return over;
  }
  request out;
  out.model = mp(base.model, over.model);
  out.system_instruction = mp(base.system_instruction, over.system_instruction);
  out.contents = over.contents.empty() ? base.contents : over.contents;
  out.tools = mp(base.tools, over.tools);
  out.tool_cfg = mp(base.tool_cfg, over.tool_cfg);
  out.generation = merge_generation(base.generation, over.generation);
  out.safety_settings = mp(base.safety_settings, over.safety_settings);
  out.cached_content = mp(base.cached_content, over.cached_content);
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

result<std::string> build_gemini_path(std::string model, bool stream) {
  if (model.starts_with("models/")) {
    model.erase(0U, 7U);
  }
  if (model.empty() || model.find_first_of("?# \t\r\n/") != std::string::npos) {
    return std::unexpected(error{error_kind::invalid_request, "invalid Gemini model identifier"});
  }
  return "/models/" + url_encode(model) + (stream ? ":streamGenerateContent" : ":generateContent");
}

result<yyjson_mut_val*> encode_part(yy_mut_doc const& doc, part const& p) {
  return match(
      p,
      [&](text_part const& x) -> result<yyjson_mut_val*> {
        auto* o = doc.obj();
        doc.add_str(o, "text", x.text);
        if (x.thought) {
          doc.add_bool(o, "thought", true);
        }
        if (!x.thought_signature.empty()) {
          doc.add_str(o, "thoughtSignature", x.thought_signature);
        }
        return o;
      },
      [&](inline_data_part const& x) -> result<yyjson_mut_val*> {
        auto* o = doc.obj();
        auto* inl = doc.obj();
        doc.add_str(inl, "mimeType", x.mime_type);
        doc.add_str(inl, "data", x.data_base64);
        doc.add_val(o, "inlineData", inl);
        if (!x.thought_signature.empty()) {
          doc.add_str(o, "thoughtSignature", x.thought_signature);
        }
        return o;
      },
      [&](file_data_part const& x) -> result<yyjson_mut_val*> {
        auto* o = doc.obj();
        auto* fd = doc.obj();
        if (!x.mime_type.empty()) {
          doc.add_str(fd, "mimeType", x.mime_type);
        }
        doc.add_str(fd, "fileUri", x.file_uri);
        doc.add_val(o, "fileData", fd);
        if (!x.thought_signature.empty()) {
          doc.add_str(o, "thoughtSignature", x.thought_signature);
        }
        return o;
      },
      [&](function_call_part const& x) -> result<yyjson_mut_val*> {
        auto* o = doc.obj();
        auto* fc = doc.obj();
        if (!x.id.empty()) {
          doc.add_str(fc, "id", x.id);
        }
        doc.add_str(fc, "name", x.name);
        doc.add_json(fc, "args", x.args.is_object() ? x.args : json::object());
        doc.add_val(o, "functionCall", fc);
        if (!x.thought_signature.empty()) {
          doc.add_str(o, "thoughtSignature", x.thought_signature);
        }
        return o;
      },
      [&](function_response_part const& x) -> result<yyjson_mut_val*> {
        if (x.name.empty()) {
          return std::unexpected(error{error_kind::invalid_request,
                                       "Gemini functionResponse requires non-empty name"});
        }
        if (!x.response.is_object()) {
          return std::unexpected(error{error_kind::invalid_request,
                                       "Gemini functionResponse.response must be a JSON object"});
        }
        auto* o = doc.obj();
        auto* fr = doc.obj();
        if (!x.id.empty()) {
          doc.add_str(fr, "id", x.id);
        }
        doc.add_str(fr, "name", x.name);
        doc.add_json(fr, "response", x.response);
        if (!x.parts.empty()) {
          auto* parr = doc.arr();
          for (auto const& sub : x.parts) {
            auto* so = doc.obj();
            auto* inl = doc.obj();
            doc.add_str(inl, "mimeType", sub.mime_type);
            doc.add_str(inl, "data", sub.data_base64);
            doc.add_val(so, "inlineData", inl);
            doc.arr_add_val(parr, so);
          }
          doc.add_val(fr, "parts", parr);
        }
        doc.add_val(o, "functionResponse", fr);
        return o;
      },
      [&](raw_part const& x) -> result<yyjson_mut_val*> { return doc.from_json(x.payload); });
}

result<yyjson_mut_val*> encode_content(yy_mut_doc const& doc, content const& c, bool include_role) {
  auto* co = doc.obj();
  if (include_role && !c.role.empty()) {
    doc.add_str(co, "role", c.role);
  }
  auto* parr = doc.arr();
  for (auto const& p : c.parts) {
    auto ep = encode_part(doc, p);
    if (!ep) {
      return std::unexpected(ep.error());
    }
    doc.arr_add_val(parr, *ep);
  }
  doc.add_val(co, "parts", parr);
  return co;
}

result<encoded_wire_request> encode_native_request(request const& req, endpoint const& ep,
                                                   bool stream) {
  auto model = req.model.resolve().value_or("");
  if (auto v = validate_endpoint_and_model(ep, model, false, req.extra_body); !v) {
    return std::unexpected(v.error());
  }
  auto path = build_gemini_path(model, stream);
  if (!path) {
    return std::unexpected(path.error());
  }

  yy_mut_doc doc;
  auto* root = doc.obj();

  if (auto sys = req.system_instruction.resolve(); sys && !sys->parts.empty()) {
    auto sc = encode_content(doc, *sys, false);
    if (!sc) {
      return std::unexpected(sc.error());
    }
    doc.add_val(root, "systemInstruction", *sc);
  }

  auto* carr = doc.arr();
  for (auto const& c : req.contents) {
    content normalized = c;
    if (normalized.role.empty()) {
      normalized.role = "user";
    }
    auto ec = encode_content(doc, normalized, true);
    if (!ec) {
      return std::unexpected(ec.error());
    }
    doc.arr_add_val(carr, *ec);
  }
  doc.add_val(root, "contents", carr);

  auto* gen = doc.obj();
  if (auto v = req.generation.max_output_tokens.resolve()) {
    doc.add_int(gen, "maxOutputTokens", *v);
  }
  if (auto v = req.generation.temperature.resolve()) {
    doc.add_real(gen, "temperature", *v);
  }
  if (auto v = req.generation.top_p.resolve()) {
    doc.add_real(gen, "topP", *v);
  }
  if (auto v = req.generation.top_k.resolve()) {
    doc.add_int(gen, "topK", *v);
  }
  if (auto v = req.generation.candidate_count.resolve()) {
    doc.add_int(gen, "candidateCount", *v);
  }
  if (auto v = req.generation.seed.resolve()) {
    doc.add_int(gen, "seed", *v);
  }
  if (auto v = req.generation.presence_penalty.resolve()) {
    doc.add_real(gen, "presencePenalty", *v);
  }
  if (auto v = req.generation.frequency_penalty.resolve()) {
    doc.add_real(gen, "frequencyPenalty", *v);
  }
  if (auto v = req.generation.stop_sequences.resolve()) {
    auto* sarr = doc.arr();
    for (auto const& s : *v) {
      doc.arr_add_str(sarr, s);
    }
    doc.add_val(gen, "stopSequences", sarr);
  }
  if (auto v = req.generation.response_modalities.resolve()) {
    auto* marr = doc.arr();
    for (auto const& m : *v) {
      doc.arr_add_str(marr, m);
    }
    doc.add_val(gen, "responseModalities", marr);
  }
  if (auto v = req.generation.response_mime_type.resolve()) {
    doc.add_str(gen, "responseMimeType", *v);
  }
  if (auto v = req.generation.response_json_schema.resolve()) {
    if (!req.generation.response_mime_type.has_value()) {
      doc.add_str(gen, "responseMimeType", "application/json");
    }
    doc.add_json(
        gen, ep.dialect.gemini_use_json_schema_field ? "responseJsonSchema" : "responseSchema", *v);
  }

  auto* th = doc.obj();
  if (auto v = req.generation.thinking.include_thoughts.resolve()) {
    doc.add_bool(th, "includeThoughts", *v);
  }
  if (auto v = req.generation.thinking.thinking_budget.resolve()) {
    doc.add_int(th, "thinkingBudget", *v);
  }
  if (auto v = req.generation.thinking.thinking_level.resolve(); v && !v->empty()) {
    doc.add_str(th, "thinkingLevel", *v);
  }
  if (yyjson_mut_obj_size(th) > 0U) {
    doc.add_val(gen, "thinkingConfig", th);
  }
  if (yyjson_mut_obj_size(gen) > 0U) {
    doc.add_val(root, "generationConfig", gen);
  }

  if (auto ts = req.tools.resolve(); ts && !ts->empty()) {
    auto* tarr = doc.arr();
    for (auto const& td : *ts) {
      auto* to = match(
          td,
          [&](function_declarations_tool const& fdt) {
            auto* o = doc.obj();
            auto* darr = doc.arr();
            for (auto const& fd : fdt.function_declarations) {
              auto* fo = doc.obj();
              doc.add_str(fo, "name", fd.name);
              if (!fd.description.empty()) {
                doc.add_str(fo, "description", fd.description);
              }
              doc.add_json(
                  fo,
                  ep.dialect.gemini_use_json_schema_field ? "parametersJsonSchema" : "parameters",
                  fd.parameters_json_schema);
              doc.arr_add_val(darr, fo);
            }
            doc.add_val(o, "functionDeclarations", darr);
            return o;
          },
          [&](google_search_tool const&) {
            auto* o = doc.obj();
            doc.add_val(o, "googleSearch", doc.obj());
            return o;
          },
          [&](code_execution_tool const&) {
            auto* o = doc.obj();
            doc.add_val(o, "codeExecution", doc.obj());
            return o;
          },
          [&](url_context_tool const&) {
            auto* o = doc.obj();
            doc.add_val(o, "urlContext", doc.obj());
            return o;
          },
          [&](raw_tool const& rt) { return doc.from_json(rt.payload); });
      doc.arr_add_val(tarr, to);
    }
    doc.add_val(root, "tools", tarr);

    if (auto tc = req.tool_cfg.resolve()) {
      auto* tco = doc.obj();
      auto* fcc = doc.obj();
      doc.add_str(fcc, "mode", tc->mode.empty() ? "AUTO" : tc->mode);
      if (!tc->allowed_function_names.empty()) {
        auto* narr = doc.arr();
        for (auto const& n : tc->allowed_function_names) {
          doc.arr_add_str(narr, n);
        }
        doc.add_val(fcc, "allowedFunctionNames", narr);
      }
      doc.add_val(tco, "functionCallingConfig", fcc);
      doc.add_val(root, "toolConfig", tco);
    }
  }

  if (auto ss = req.safety_settings.resolve(); ss && !ss->empty()) {
    auto* sarr = doc.arr();
    for (auto const& s : *ss) {
      auto* so = doc.obj();
      doc.add_str(so, "category", s.category);
      doc.add_str(so, "threshold", s.threshold);
      doc.arr_add_val(sarr, so);
    }
    doc.add_val(root, "safetySettings", sarr);
  }
  if (auto cc = req.cached_content.resolve(); cc && !cc->empty()) {
    doc.add_str(root, "cachedContent", *cc);
  }

  if (auto eb = req.extra_body.resolve(); eb && eb->is_object()) {
    doc.merge_object(root, *eb);
  }

  encoded_wire_request out;
  out.path = std::move(*path);
  if (stream) {
    out.query.push_back({"alt", "sse"});
  }
  auto body = doc.dump(root);
  if (!body) {
    return std::unexpected(error{error_kind::serialization, "failed to serialize request body"});
  }
  out.body = std::move(*body);
  return out;
}

usage_metadata_info parse_native_usage(yyjson_val* u) {
  usage_metadata_info out;
  if (u == nullptr || !yyjson_is_obj(u)) {
    return out;
  }
  out.prompt_token_count = yy_int(u, "promptTokenCount", 0);
  out.candidates_token_count = yy_int(u, "candidatesTokenCount", 0);
  out.total_token_count =
      yy_int(u, "totalTokenCount", out.prompt_token_count + out.candidates_token_count);
  out.cached_content_token_count = yy_int(u, "cachedContentTokenCount", 0);
  out.thoughts_token_count = yy_int(u, "thoughtsTokenCount", 0);
  return out;
}

token_usage native_usage_to_unified(usage_metadata_info const& u) {
  token_usage out;
  out.input_tokens = u.prompt_token_count;
  out.output_tokens = u.candidates_token_count;
  out.total_tokens = u.total_token_count;
  out.cache_read_tokens = u.cached_content_token_count;
  out.reasoning_tokens = u.thoughts_token_count;
  return out;
}

part parse_native_part(yyjson_val* p, std::size_t& synth_call_counter) {
  if (p == nullptr || !yyjson_is_obj(p)) {
    return raw_part{nullptr};
  }
  auto sig = yy_string(p, "thoughtSignature");
  if (yyjson_obj_get(p, "text") != nullptr && yyjson_is_str(yyjson_obj_get(p, "text"))) {
    return text_part{
        .text = yy_string(p, "text"),
        .thought = yy_bool(p, "thought", false),
        .thought_signature = std::move(sig),
    };
  }
  if (yyjson_val* fc = yy_obj(p, "functionCall")) {
    function_call_part out;
    out.id = yy_string(fc, "id");
    if (out.id.empty()) {
      out.id = "gemini_call_" + std::to_string(synth_call_counter);
    }
    ++synth_call_counter;
    out.name = yy_string(fc, "name");
    if (yyjson_val* args = yy_obj(fc, "args")) {
      out.args = yyjson_to_nlohmann(args);
    } else {
      out.args = json::object();
    }
    out.thought_signature = std::move(sig);
    return out;
  }
  if (yyjson_val* inl = yy_obj(p, "inlineData")) {
    return inline_data_part{
        .mime_type = yy_string(inl, "mimeType"),
        .data_base64 = yy_string(inl, "data"),
        .thought_signature = std::move(sig),
    };
  }
  if (yyjson_val* fd = yy_obj(p, "fileData")) {
    return file_data_part{
        .mime_type = yy_string(fd, "mimeType"),
        .file_uri = yy_string(fd, "fileUri"),
        .thought_signature = std::move(sig),
    };
  }
  return raw_part{yyjson_to_nlohmann(p)};
}

response parse_native_response_obj(yyjson_val* root, std::string_view request_id, bool capture_raw,
                                   std::size_t& synth_call_counter) {
  response out;
  out.response_id = yy_string(root, "responseId");
  out.model_version = yy_string(root, "modelVersion");
  out.request_id = std::string{request_id};

  if (yyjson_val* pf = yy_obj(root, "promptFeedback")) {
    prompt_feedback fb;
    fb.block_reason = yy_string(pf, "blockReason");
    if (yyjson_val* sr = yy_arr(pf, "safetyRatings")) {
      fb.safety_ratings = yyjson_to_nlohmann(sr);
    }
    out.prompt_feedback = std::move(fb);
  }

  if (yyjson_val* u = yy_obj(root, "usageMetadata")) {
    out.usage_metadata = parse_native_usage(u);
  }

  if (yyjson_val* cands = yy_arr(root, "candidates")) {
    yyjson_val* c = nullptr;
    yyjson_arr_iter iter = yyjson_arr_iter_with(cands);
    while ((c = yyjson_arr_iter_next(&iter)) != nullptr) {
      if (!yyjson_is_obj(c)) {
        continue;
      }
      candidate cand;
      cand.index = static_cast<std::int32_t>(yy_int(c, "index", 0));
      cand.native_finish_reason = yy_string(c, "finishReason");
      cand.finish_reason = parse_stop_reason(cand.native_finish_reason);

      bool has_fc = false;
      if (yyjson_val* cont = yy_obj(c, "content")) {
        cand.content.role = yy_string(cont, "role", "model");
        if (yyjson_val* parr = yy_arr(cont, "parts")) {
          yyjson_val* p = nullptr;
          yyjson_arr_iter p_iter = yyjson_arr_iter_with(parr);
          while ((p = yyjson_arr_iter_next(&p_iter)) != nullptr) {
            auto parsed_p = parse_native_part(p, synth_call_counter);
            if (std::holds_alternative<function_call_part>(parsed_p)) {
              has_fc = true;
            }
            cand.content.parts.push_back(std::move(parsed_p));
          }
        }
      }
      cand.finish_reason = with_tool_calls(cand.finish_reason, has_fc);
      if (yyjson_val* sr = yy_arr(c, "safetyRatings")) {
        cand.safety_ratings = yyjson_to_nlohmann(sr);
      }
      if (yyjson_val* gm = yy_obj(c, "groundingMetadata")) {
        cand.grounding_metadata = yyjson_to_nlohmann(gm);
      }
      if (yyjson_val* cm = yy_obj(c, "citationMetadata")) {
        cand.citation_metadata = yyjson_to_nlohmann(cm);
      }
      out.candidates.push_back(std::move(cand));
    }
  }

  std::ranges::sort(out.candidates, {}, &candidate::index);
  if (capture_raw) {
    out.raw = yyjson_to_nlohmann(root);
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
    return std::unexpected(error{error_kind::decode, "Gemini response must be a JSON object"});
  }
  if (yyjson_val* err_val = yyjson_obj_get(doc->root, "error");
      err_val != nullptr && !yyjson_is_null(err_val)) {
    return std::unexpected(
        vendor_error_from_yyjson(err_val, "Gemini provider error", 200, request_id));
  }

  std::size_t synth_counter = 0;
  auto parsed = parse_native_response_obj(doc->root, request_id, capture_raw, synth_counter);
  if (parsed.candidates.empty() && parsed.prompt_feedback &&
      !parsed.prompt_feedback->block_reason.empty()) {
    error err;
    err.kind = error_kind::content_filtered;
    err.vendor_code = parsed.prompt_feedback->block_reason;
    err.message = "Gemini prompt blocked: " + parsed.prompt_feedback->block_reason;
    err.request_id = std::string{request_id};
    return std::unexpected(std::move(err));
  }
  return parsed;
}

void append_native_part_to_unified(part const& p, std::vector<content_part>& out) {
  match(
      p,
      [&](text_part const& x) {
        if (x.thought) {
          out.push_back(reasoning_part{.text = x.text, .signature = x.thought_signature});
        } else {
          out.push_back(llm::text_part{x.text});
          if (!x.thought_signature.empty()) {
            out.push_back(reasoning_part{.signature = x.thought_signature});
          }
        }
      },
      [&](inline_data_part const& x) {
        out.push_back(llm::part::image_base64(x.mime_type, x.data_base64));
      },
      [&](file_data_part const& x) { out.push_back(llm::part::image_url(x.file_uri)); },
      [&](function_call_part const& x) {
        out.push_back(tool_call_part{
            .id = x.id,
            .name = x.name,
            .arguments_json = dump_json_yy(x.args),
            .thought_signature = x.thought_signature,
        });
      },
      [&](function_response_part const& x) {
        out.push_back(tool_result_part{
            .call_id = x.id,
            .tool_name = x.name,
            .content = {x.response},
        });
      },
      [&](raw_part const& x) {
        out.push_back(llm::raw_part{protocol_kind::gemini, "raw", x.payload});
      });
}

llm::response native_response_to_unified(response const& r) {
  llm::response out;
  out.protocol = protocol_kind::gemini;
  out.id = r.response_id;
  out.model = r.model_version;
  out.request_id = r.request_id;
  out.usage = native_usage_to_unified(r.usage_metadata);
  out.raw_response = r.raw;

  bool first = true;
  for (auto const& c : r.candidates) {
    llm::message m;
    m.role = role::assistant;
    for (auto const& p : c.content.parts) {
      append_native_part_to_unified(p, m.parts);
    }
    if (first) {
      out.message = std::move(m);
      out.finish_reason = c.finish_reason;
      out.native_finish_reason = c.native_finish_reason;
      first = false;
    } else {
      out.alternatives.push_back(std::move(m));
    }
  }
  out.finish_reason = with_tool_calls(out.finish_reason, out.has_tool_calls());
  return out;
}

result<part> unified_part_to_native(content_part const& p) {
  return match(
      p, [](llm::text_part const& x) -> result<part> { return text_part{.text = x.text}; },
      [](image_part const& x) -> result<part> {
        return match(
            x.source,
            [](image_part::base64_source const& b) -> result<part> {
              return inline_data_part{.mime_type = b.media_type, .data_base64 = b.data};
            },
            [](image_part::url_source const& u) -> result<part> {
              if (auto data_uri = parse_data_uri(u.url)) {
                return inline_data_part{
                    .mime_type = std::move(data_uri->first),
                    .data_base64 = std::move(data_uri->second),
                };
              }
              return file_data_part{.file_uri = u.url};
            },
            [](image_part::file_id_source const& f) -> result<part> {
              return file_data_part{.file_uri = f.file_id};
            });
      },
      [](audio_part const& x) -> result<part> {
        return match(
            x.source,
            [](audio_part::base64_source const& b) -> result<part> {
              return inline_data_part{.mime_type = "audio/" + b.format, .data_base64 = b.data};
            },
            [](audio_part::file_id_source const& f) -> result<part> {
              return file_data_part{.file_uri = f.file_id};
            });
      },
      [](document_part const& x) -> result<part> {
        return match(
            x.source,
            [](document_part::base64_source const& b) -> result<part> {
              return inline_data_part{.mime_type = b.media_type, .data_base64 = b.data};
            },
            [](document_part::url_source const& u) -> result<part> {
              return file_data_part{.file_uri = u.url};
            },
            [](document_part::file_id_source const& f) -> result<part> {
              return file_data_part{.file_uri = f.file_id};
            });
      },
      [](reasoning_part const& x) -> result<part> {
        return text_part{.text = x.text, .thought = true, .thought_signature = x.signature};
      },
      [](tool_call_part const& x) -> result<part> {
        json args = json::object();
        if (!x.arguments_json.empty()) {
          auto parsed = parse_json_yy(x.arguments_json);
          if (!parsed || !parsed->is_object()) {
            return std::unexpected(error{error_kind::serialization,
                                         "Gemini functionCall.args must be a valid JSON object"});
          }
          args = std::move(*parsed);
        }
        return function_call_part{
            .id = x.id,
            .name = x.name,
            .args = std::move(args),
            .thought_signature = x.thought_signature,
        };
      },
      [](tool_result_part const& x) -> result<part> {
        if (x.tool_name.empty()) {
          return std::unexpected(
              error{error_kind::invalid_request, "Gemini tool_result requires tool_name"});
        }
        function_response_part fr;
        fr.id = x.call_id;
        fr.name = x.tool_name;
        fr.response = json::object();

        bool assigned_obj = false;
        std::string text_joined;
        for (auto const& item : x.content) {
          if (auto const* tp = std::get_if<llm::text_part>(&item)) {
            if (!text_joined.empty()) {
              text_joined.push_back('\n');
            }
            text_joined += tp->text;
          } else if (auto const* ip = std::get_if<image_part>(&item)) {
            if (auto const* b = std::get_if<image_part::base64_source>(&ip->source)) {
              fr.parts.push_back(
                  inline_data_part{.mime_type = b->media_type, .data_base64 = b->data});
            } else if (auto const* u = std::get_if<image_part::url_source>(&ip->source)) {
              if (auto du = parse_data_uri(u->url)) {
                fr.parts.push_back(inline_data_part{
                    .mime_type = std::move(du->first),
                    .data_base64 = std::move(du->second),
                });
              }
            }
          } else if (auto const* jp = std::get_if<json>(&item)) {
            if (jp->is_object() && x.content.size() == 1U) {
              fr.response = *jp;
              assigned_obj = true;
            } else {
              fr.response[x.is_error ? "error" : "result"] = *jp;
              assigned_obj = true;
            }
          }
        }
        if (!assigned_obj && !text_joined.empty()) {
          fr.response[x.is_error ? "error" : "result"] = std::move(text_joined);
        }
        if (x.is_error && !fr.response.contains("error")) {
          fr.response["is_error"] = true;
        }
        return fr;
      },
      [](refusal_part const& x) -> result<part> { return text_part{.text = x.refusal}; },
      [](llm::raw_part const& x) -> result<part> { return raw_part{x.payload}; });
}

result<request> unified_to_native_request(generate_request const& req) {
  request out = defaults_to_native(request_defaults{
      .model = req.model,
      .system = req.system,
      .tools = req.tools,
      .choice = req.choice,
      .options = req.options,
      .extra_headers = req.extra_headers,
      .timeout = req.timeout,
      .retry = req.retry,
  });
  out.inherit_defaults = false;

  std::string sys = req.system.resolve().value_or("");
  for (auto const& m : req.messages) {
    if (m.role == role::system || m.role == role::developer) {
      auto t = content_text(m.parts);
      if (!t.empty()) {
        if (!sys.empty()) {
          sys += "\n\n";
        }
        sys += t;
      }
      continue;
    }

    std::string target_role = (m.role == role::assistant) ? "model" : "user";
    std::vector<part> converted_parts;
    for (auto const& p : m.parts) {
      if (std::holds_alternative<reasoning_part>(p)) {
        auto const& rp = std::get<reasoning_part>(p);
        if (rp.text.empty() && rp.signature.empty()) {
          continue;
        }
      }
      auto cp = unified_part_to_native(p);
      if (!cp) {
        return std::unexpected(cp.error());
      }
      converted_parts.push_back(std::move(*cp));
    }

    if (m.role == role::tool && !out.contents.empty() && out.contents.back().role == "user") {
      for (auto& cp : converted_parts) {
        out.contents.back().parts.push_back(std::move(cp));
      }
    } else {
      out.contents.push_back(
          content{.role = std::move(target_role), .parts = std::move(converted_parts)});
    }
  }

  if (!sys.empty()) {
    out.system_instruction = content{.role = "user", .parts = {text_part{.text = std::move(sys)}}};
  }
  return out;
}

struct gemini_stream_aggregator {
  struct cand_acc {
    std::string text;
    std::string reasoning;
    std::string reasoning_sig;
    std::string text_sig;
    std::string native_finish;
    stop_reason finish = stop_reason::none;
    std::vector<part> extra_parts;
    bool has_fc = false;
  };

  bool capture_raw = false;
  bool saw_any_frame = false;
  std::string response_id;
  std::string model_version;
  usage_metadata_info usage;
  std::map<std::int32_t, cand_acc> candidates;
  std::vector<json> raw_events;

  explicit gemini_stream_aggregator(bool capture) : capture_raw(capture) {}

  // Folds one decoded GenerateContentResponse frame into the aggregates. `had_usage` tells whether
  // the frame carried usageMetadata at all; the counts are cumulative, so only such a frame is
  // allowed to overwrite the previous ones.
  void absorb(response const& frame, bool had_usage) {
    saw_any_frame = true;
    if (!frame.response_id.empty()) {
      response_id = frame.response_id;
    }
    if (!frame.model_version.empty()) {
      model_version = frame.model_version;
    }
    if (had_usage) {
      usage = frame.usage_metadata;
    }
    for (auto const& c : frame.candidates) {
      auto& st = candidates[c.index];
      for (auto const& p : c.content.parts) {
        if (auto const* tp = std::get_if<text_part>(&p)) {
          if (tp->thought) {
            st.reasoning += tp->text;
            if (!tp->thought_signature.empty()) {
              st.reasoning_sig = tp->thought_signature;
            }
          } else {
            st.text += tp->text;
            if (!tp->thought_signature.empty()) {
              st.text_sig = tp->thought_signature;
            }
          }
        } else {
          if (std::holds_alternative<function_call_part>(p)) {
            st.has_fc = true;
          }
          st.extra_parts.push_back(p);
        }
      }
      if (!c.native_finish_reason.empty()) {
        st.native_finish = c.native_finish_reason;
        st.finish = c.finish_reason;
      }
    }
    if (capture_raw && frame.raw.has_value()) {
      raw_events.push_back(*frame.raw);
    }
  }

  // `partial` aggregates whatever arrived so far instead of insisting on a complete stream.
  result<response> build_final(std::string_view request_id, bool partial = false) const {
    if (!partial && !saw_any_frame) {
      return std::unexpected(error{error_kind::protocol, "Gemini SSE stream ended without frames"});
    }
    response out;
    out.response_id = response_id;
    out.model_version = model_version;
    out.request_id = std::string{request_id};
    out.usage_metadata = usage;

    for (auto const& [idx, st] : candidates) {
      candidate cand;
      cand.index = idx;
      cand.content.role = "model";
      if (!st.reasoning.empty() || !st.reasoning_sig.empty()) {
        cand.content.parts.push_back(text_part{
            .text = st.reasoning,
            .thought = true,
            .thought_signature = st.reasoning_sig,
        });
      }
      if (!st.text.empty() || !st.text_sig.empty()) {
        cand.content.parts.push_back(text_part{
            .text = st.text,
            .thought = false,
            .thought_signature = st.text_sig,
        });
      }
      for (auto const& ep : st.extra_parts) {
        cand.content.parts.push_back(ep);
      }
      cand.native_finish_reason = st.native_finish;
      cand.finish_reason = with_tool_calls(st.finish, st.has_fc);
      out.candidates.push_back(std::move(cand));
    }

    if (capture_raw && !raw_events.empty()) {
      out.raw = raw_events;
    }
    return out;
  }
};

// Decodes one SSE frame (a whole GenerateContentResponse) and folds it into the aggregator. This
// is the one parsing and aggregation path behind both the native and the unified stream decoder.
class gemini_stream_core {
 public:
  explicit gemini_stream_core(bool capture_raw) : agg_(capture_raw) {}

  // A missing optional is the "[DONE]" sentinel some gateways append.
  result<std::optional<response>> on_event(std::string_view, std::string_view data) {
    if (data == "[DONE]") {
      return std::nullopt;
    }
    auto doc = read_yyjson(data);
    if (!doc) {
      return std::unexpected(doc.error());
    }
    if (!yyjson_is_obj(doc->root)) {
      return std::unexpected(error{error_kind::decode, "Gemini SSE frame must be JSON object"});
    }
    if (yyjson_val* err_val = yyjson_obj_get(doc->root, "error");
        err_val != nullptr && !yyjson_is_null(err_val)) {
      return std::unexpected(vendor_error_from_yyjson(err_val, "Gemini stream error", 200));
    }

    response frame =
        parse_native_response_obj(doc->root, {}, agg_.capture_raw, synth_call_counter_);
    if (frame.candidates.empty() && frame.prompt_feedback &&
        !frame.prompt_feedback->block_reason.empty()) {
      return std::unexpected(error{error_kind::content_filtered,
                                   "Gemini prompt blocked: " + frame.prompt_feedback->block_reason,
                                   200, frame.prompt_feedback->block_reason});
    }
    last_had_usage_ = yy_obj(doc->root, "usageMetadata") != nullptr;
    agg_.absorb(frame, last_had_usage_);
    return std::optional<response>(std::move(frame));
  }

  result<response> finish(std::string_view request_id) const {
    return agg_.build_final(request_id);
  }

  // Aggregates what was received so far: the completeness checks of finish() are skipped.
  result<response> finish_partial(std::string_view request_id) const {
    return agg_.build_final(request_id, true);
  }

  const gemini_stream_aggregator& state() const noexcept { return agg_; }

  // Whether the frame most recently handed to on_event() carried usageMetadata.
  bool last_frame_had_usage() const noexcept { return last_had_usage_; }

 private:
  gemini_stream_aggregator agg_;
  std::size_t synth_call_counter_ = 0;
  bool last_had_usage_ = false;
};

using native_gemini_stream_decoder = core_stream_decoder<response, response, gemini_stream_core>;

// The Unified view of the same state machine. Gemini delivers function calls whole, so each one is
// announced and completed back to back; parts without a Unified counterpart become vendor_event.
class unified_gemini_stream_decoder final : public stream_decoder {
 public:
  explicit unified_gemini_stream_decoder(bool capture_raw) : core_(capture_raw) {}

  task<result<bool>> on_sse_event(std::string_view event_name, std::string_view data,
                                  event_emitter& emit) override {
    auto frame = core_.on_event(event_name, data);
    if (!frame) {
      co_return std::unexpected(frame.error());
    }
    if (!*frame) {
      co_return true;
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
  task<bool> project(response&& frame, event_emitter& emit) {
    auto const& agg = core_.state();
    if (!started_ && (!agg.response_id.empty() || !agg.model_version.empty())) {
      started_ = true;
      if (!co_await emit(stream_events::message_start{agg.response_id, agg.model_version})) {
        co_return false;
      }
    }
    if (core_.last_frame_had_usage()) {
      if (!co_await emit(stream_events::usage_update{native_usage_to_unified(agg.usage)})) {
        co_return false;
      }
    }

    for (auto const& c : frame.candidates) {
      auto ci = static_cast<std::size_t>(std::max<std::int32_t>(0, c.index));
      auto const& st = agg.candidates.at(c.index);
      // absorb() appended this frame's non-text parts at the end of extra_parts, in order.
      std::size_t extra_left = 0;
      for (auto const& p : c.content.parts) {
        extra_left += std::holds_alternative<text_part>(p) ? 0U : 1U;
      }
      for (auto const& p : c.content.parts) {
        if (auto const* tp = std::get_if<text_part>(&p)) {
          if (tp->thought) {
            if (!co_await emit(
                    stream_events::reasoning_delta{ci, 0U, tp->text, tp->thought_signature})) {
              co_return false;
            }
          } else if (!tp->text.empty()) {
            if (!co_await emit(stream_events::text_delta{ci, 0U, tp->text})) {
              co_return false;
            }
          }
          continue;
        }
        std::size_t ti = st.extra_parts.size() - extra_left;  // non-text parts after this one
        --extra_left;
        if (auto const* fc = std::get_if<function_call_part>(&p)) {
          tool_call_part call{.id = fc->id,
                              .name = fc->name,
                              .arguments_json = dump_json_yy(fc->args),
                              .thought_signature = fc->thought_signature};
          if (!co_await emit(stream_events::tool_call_start{ci, ti, call.id, call.name,
                                                            call.thought_signature})) {
            co_return false;
          }
          if (!co_await emit(stream_events::tool_call_done{ci, ti, std::move(call)})) {
            co_return false;
          }
        } else if (!co_await vendor_part(p, emit)) {
          co_return false;
        }
      }
      if (!c.native_finish_reason.empty()) {
        if (!co_await emit(stream_events::message_finish{
                ci, with_tool_calls(c.finish_reason, st.has_fc), c.native_finish_reason})) {
          co_return false;
        }
      }
    }
    co_return true;
  }

  task<bool> vendor_part(part const& p, event_emitter& emit) {
    std::string type = "part";
    json payload = json::object();
    match(
        p,
        [&](inline_data_part const& x) {
          type = "inlineData";
          payload["inlineData"] = {{"mimeType", x.mime_type}, {"data", x.data_base64}};
          if (!x.thought_signature.empty()) {
            payload["thoughtSignature"] = x.thought_signature;
          }
        },
        [&](file_data_part const& x) {
          type = "fileData";
          payload["fileData"] = {{"mimeType", x.mime_type}, {"fileUri", x.file_uri}};
          if (!x.thought_signature.empty()) {
            payload["thoughtSignature"] = x.thought_signature;
          }
        },
        [&](raw_part const& x) { payload = x.payload; }, [](auto const&) {});
    co_return co_await emit(stream_events::vendor_event{std::move(type), std::move(payload)});
  }

  gemini_stream_core core_;
  bool started_ = false;
};

class gemini_adapter final : public protocol_adapter {
 public:
  protocol_kind kind() const noexcept override { return protocol_kind::gemini; }

  result<encoded_wire_request> encode_request(generate_request const& req, endpoint const& ep,
                                              bool stream) const override {
    if (auto v = validate_req(req, ep); !v) {
      return std::unexpected(v.error());
    }
    auto nat = unified_to_native_request(req);
    if (!nat) {
      return std::unexpected(nat.error());
    }
    return encode_native_request(*nat, ep, stream);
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
    return std::make_unique<unified_gemini_stream_decoder>(capture_raw);
  }
};

request resolve_view_request(client_core const& core, request const& view_defaults,
                             request const& call) {
  if (!call.inherit_defaults) {
    return call;
  }
  auto client_defs = core.defaults.load(std::memory_order_acquire);
  auto base = defaults_to_native(*client_defs);
  auto mid = merge_native_requests(base, view_defaults);
  return merge_native_requests(mid, call);
}

}  // namespace

task<result<response>> client_view::generate_content(request req) const {
  auto effective = resolve_view_request(*core_, defaults_, req);
  auto wire = encode_native_request(effective, endpoint_, false);
  if (!wire) {
    co_return std::unexpected(wire.error());
  }
  bool capture_raw = effective.capture_raw.resolve().value_or(true);
  execution_params params{
      .ep = endpoint_,
      .proto = protocol_kind::gemini,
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

task<result<gemini_stream>> client_view::stream_generate_content(request req) const {
  auto effective = resolve_view_request(*core_, defaults_, req);
  auto wire = encode_native_request(effective, endpoint_, true);
  if (!wire) {
    co_return std::unexpected(wire.error());
  }
  bool capture_raw_stream = effective.capture_raw.resolve().value_or(false);
  bool capture_raw_fallback = effective.capture_raw.resolve().value_or(true);
  execution_params params{
      .ep = endpoint_,
      .proto = protocol_kind::gemini,
      .model = effective.model.resolve().value_or(""),
      .extra_headers = std::move(effective.extra_headers),
      .timeout = effective.timeout.resolve(),
      .retry = effective.retry.resolve(),
  };
  co_return co_await core_->execute_stream_custom<response, response>(
      std::move(params), std::move(*wire),
      [capture_raw_stream]() -> std::unique_ptr<typed_stream_decoder<response, response>> {
        return std::make_unique<native_gemini_stream_decoder>(capture_raw_stream);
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

}  // namespace llm::proto::gemini

namespace llm::detail {
std::shared_ptr<protocol_adapter> make_gemini_adapter() {
  return std::make_shared<proto::gemini::gemini_adapter>();
}
}  // namespace llm::detail
