#include <llm/protocol/anthropic.hpp>

#include "detail/defaults_merge.hpp"
#include "detail/http_error.hpp"
#include "detail/pipeline.hpp"
#include "detail/protocol_common.hpp"
#include "detail/protocol_factory.hpp"
#include "detail/stream_core.hpp"
#include "detail/yyjson_codec.hpp"

#include <llm/visit.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llm::proto::anthropic {
namespace {

using namespace llm::detail;

// Maps the Unified options to the native request. It is the one mapping for both layers: native
// client_views apply it to the client-level defaults, the Unified layer to the merged request.
request defaults_to_native(request_defaults const& d, endpoint const& ep) {
  request out;
  out.model = d.model;
  out.max_tokens = d.options.max_tokens;
  if (d.system.is_cleared()) {
    out.system = unset;
  } else if (d.system.has_value()) {
    if (d.options.anthropic.cache_system.resolve().value_or(false)) {
      out.system = std::vector<system_block>{system_block{d.system.value(), cache_control{}}};
    } else {
      out.system = d.system.value();
    }
  }
  out.temperature = d.options.temperature;
  out.top_p = d.options.top_p;
  out.top_k = d.options.top_k;
  out.stop_sequences = d.options.stop;
  out.metadata_user_id = d.options.user;
  out.beta_headers = d.options.anthropic.beta_headers;
  json extra = json::object();
  merge_gateway_extras(d.options, ep, extra);
  if (!extra.empty()) {
    out.extra_body = std::move(extra);
  }
  out.capture_raw = d.options.capture_raw_response;
  out.extra_headers = d.extra_headers;
  out.timeout = d.timeout;
  out.retry = d.retry;

  if (d.tools.is_cleared()) {
    out.tools = unset;
  } else if (d.tools.has_value()) {
    bool cache_last = d.options.anthropic.cache_tools.resolve().value_or(false);
    std::vector<tool_def> defs;
    auto const& src = d.tools.value();
    defs.reserve(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
      tool_def td{
          .name = src[i].name,
          .description = src[i].description,
          .input_schema = src[i].parameters,
      };
      if (cache_last && i + 1U == src.size()) {
        td.cache = cache_control{};
      }
      defs.push_back(std::move(td));
    }
    out.tools = std::move(defs);
  }

  if (d.choice.is_cleared()) {
    out.choice = unset;
  } else if (d.choice.has_value()) {
    bool disable_parallel = !d.options.parallel_tool_calls.resolve().value_or(true);
    out.choice = match(
        d.choice.value().value,
        [&](llm::tool_choice::automatic const&) -> tool_choice {
          return auto_choice{disable_parallel};
        },
        [&](llm::tool_choice::none const&) -> tool_choice { return none_choice{}; },
        [&](llm::tool_choice::required const&) -> tool_choice {
          return any_choice{disable_parallel};
        },
        [&](llm::tool_choice::named const& n) -> tool_choice {
          return tool_name_choice{n.name, disable_parallel};
        });
  }

  if (d.options.reasoning.budget_tokens.is_cleared() || d.options.reasoning.effort.is_cleared()) {
    out.thinking = unset;
  } else if (auto b = d.options.reasoning.budget_tokens.resolve(); b && *b > 0) {
    out.thinking = thinking_enabled{*b};
  } else if (auto eff = d.options.reasoning.effort.resolve()) {
    if (*eff == reasoning_effort::none) {
      out.thinking = thinking_disabled{};
    } else {
      out.thinking = thinking_adaptive{};
    }
  }
  return out;
}

request merge_native_requests(request const& base, request const& over) {
  if (!over.inherit_defaults) {
    return over;
  }
  request out;
  out.model = mp(base.model, over.model);
  out.max_tokens = mp(base.max_tokens, over.max_tokens);
  out.system = mp(base.system, over.system);
  out.messages = over.messages.empty() ? base.messages : over.messages;
  out.temperature = mp(base.temperature, over.temperature);
  out.top_p = mp(base.top_p, over.top_p);
  out.top_k = mp(base.top_k, over.top_k);
  out.stop_sequences = mp(base.stop_sequences, over.stop_sequences);
  out.tools = mp(base.tools, over.tools);
  out.choice = mp(base.choice, over.choice);
  out.thinking = mp(base.thinking, over.thinking);
  out.metadata_user_id = mp(base.metadata_user_id, over.metadata_user_id);
  out.beta_headers = mp(base.beta_headers, over.beta_headers);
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

void write_cache_control(yy_mut_doc const& doc, yyjson_mut_val* target,
                         std::optional<cache_control> const& cc) {
  if (!cc.has_value()) {
    return;
  }
  auto* co = doc.obj();
  doc.add_str(co, "type", cc->type.empty() ? "ephemeral" : cc->type);
  if (cc->ttl.has_value() && !cc->ttl->empty()) {
    doc.add_str(co, "ttl", *cc->ttl);
  }
  doc.add_val(target, "cache_control", co);
}

yyjson_mut_val* encode_image_block(yy_mut_doc const& doc, image_block const& img) {
  auto* o = doc.obj();
  doc.add_str(o, "type", "image");
  auto* src = doc.obj();
  match(
      img.source,
      [&](base64_source const& s) {
        doc.add_str(src, "type", "base64");
        doc.add_str(src, "media_type", s.media_type);
        doc.add_str(src, "data", s.data);
      },
      [&](url_source const& s) {
        doc.add_str(src, "type", "url");
        doc.add_str(src, "url", s.url);
      },
      [&](file_id_source const& s) {
        doc.add_str(src, "type", "file");
        doc.add_str(src, "file_id", s.file_id);
      });
  doc.add_val(o, "source", src);
  write_cache_control(doc, o, img.cache);
  return o;
}

yyjson_mut_val* encode_text_block(yy_mut_doc const& doc, text_block const& t) {
  auto* o = doc.obj();
  doc.add_str(o, "type", "text");
  doc.add_str(o, "text", t.text);
  write_cache_control(doc, o, t.cache);
  if (t.citations.has_value()) {
    doc.add_json(o, "citations", *t.citations);
  }
  return o;
}

yyjson_mut_val* encode_content_block(yy_mut_doc const& doc, content_block const& blk) {
  return match(
      blk, [&](text_block const& x) { return encode_text_block(doc, x); },
      [&](image_block const& x) { return encode_image_block(doc, x); },
      [&](document_block const& x) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "document");
        auto* src = doc.obj();
        match(
            x.source,
            [&](base64_source const& s) {
              doc.add_str(src, "type", "base64");
              doc.add_str(src, "media_type", s.media_type);
              doc.add_str(src, "data", s.data);
            },
            [&](url_source const& s) {
              doc.add_str(src, "type", "url");
              doc.add_str(src, "url", s.url);
            },
            [&](plain_text_source const& s) {
              doc.add_str(src, "type", "text");
              doc.add_str(src, "media_type", s.media_type);
              doc.add_str(src, "data", s.data);
            },
            [&](file_id_source const& s) {
              doc.add_str(src, "type", "file");
              doc.add_str(src, "file_id", s.file_id);
            });
        doc.add_val(o, "source", src);
        if (!x.title.empty()) {
          doc.add_str(o, "title", x.title);
        }
        if (!x.context.empty()) {
          doc.add_str(o, "context", x.context);
        }
        write_cache_control(doc, o, x.cache);
        return o;
      },
      [&](thinking_block const& x) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "thinking");
        doc.add_str(o, "thinking", x.thinking);
        doc.add_str(o, "signature", x.signature);
        return o;
      },
      [&](redacted_thinking_block const& x) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "redacted_thinking");
        doc.add_str(o, "data", x.data);
        return o;
      },
      [&](tool_use_block const& x) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "tool_use");
        doc.add_str(o, "id", x.id);
        doc.add_str(o, "name", x.name);
        doc.add_json(o, "input", x.input.is_object() ? x.input : json::object());
        write_cache_control(doc, o, x.cache);
        return o;
      },
      [&](tool_result_block const& x) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "tool_result");
        doc.add_str(o, "tool_use_id", x.tool_use_id);
        doc.add_bool(o, "is_error", x.is_error);
        if (auto const* s = std::get_if<std::string>(&x.content)) {
          doc.add_str(o, "content", *s);
        } else if (auto const* subs = std::get_if<std::vector<tool_result_subblock>>(&x.content)) {
          auto* carr = doc.arr();
          for (auto const& sub : *subs) {
            match(
                sub.content,
                [&](text_block const& tb) { doc.arr_add_val(carr, encode_text_block(doc, tb)); },
                [&](image_block const& ib) { doc.arr_add_val(carr, encode_image_block(doc, ib)); });
          }
          doc.add_val(o, "content", carr);
        }
        write_cache_control(doc, o, x.cache);
        return o;
      },
      [&](raw_block const& x) { return doc.from_json(x.payload); });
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
  auto max_toks = req.max_tokens.resolve();
  if (!max_toks || *max_toks <= 0) {
    return std::unexpected(
        error{error_kind::invalid_request, "Anthropic Messages API requires max_tokens > 0"});
  }

  yy_mut_doc doc;
  auto* root = doc.obj();
  if (!model.empty()) {
    doc.add_str(root, "model", model);
  }
  doc.add_int(root, "max_tokens", *max_toks);

  if (auto sys = req.system.resolve()) {
    match(
        *sys,
        [&](std::string const& s) {
          if (!s.empty()) {
            doc.add_str(root, "system", s);
          }
        },
        [&](std::vector<system_block> const& blocks) {
          if (!blocks.empty()) {
            auto* sarr = doc.arr();
            for (auto const& sb : blocks) {
              auto* bo = doc.obj();
              doc.add_str(bo, "type", "text");
              doc.add_str(bo, "text", sb.text);
              write_cache_control(doc, bo, sb.cache);
              doc.arr_add_val(sarr, bo);
            }
            doc.add_val(root, "system", sarr);
          }
        });
  }

  auto* msgs = doc.arr();
  for (auto const& m : req.messages) {
    auto* mo = doc.obj();
    doc.add_str(mo, "role", m.role == "assistant" ? "assistant" : "user");
    auto* carr = doc.arr();
    for (auto const& b : m.content) {
      doc.arr_add_val(carr, encode_content_block(doc, b));
    }
    doc.add_val(mo, "content", carr);
    doc.arr_add_val(msgs, mo);
  }
  doc.add_val(root, "messages", msgs);

  if (auto v = req.temperature.resolve()) {
    doc.add_real(root, "temperature", *v);
  }
  if (auto v = req.top_p.resolve()) {
    doc.add_real(root, "top_p", *v);
  }
  if (auto v = req.top_k.resolve()) {
    doc.add_int(root, "top_k", *v);
  }
  if (auto v = req.stop_sequences.resolve()) {
    auto* sarr = doc.arr();
    for (auto const& s : *v) {
      doc.arr_add_str(sarr, s);
    }
    doc.add_val(root, "stop_sequences", sarr);
  }
  if (auto v = req.metadata_user_id.resolve(); v && !v->empty()) {
    auto* meta = doc.obj();
    doc.add_str(meta, "user_id", *v);
    doc.add_val(root, "metadata", meta);
  }

  if (auto v = req.tools.resolve(); v && !v->empty()) {
    auto* tarr = doc.arr();
    for (auto const& t : *v) {
      auto* to = doc.obj();
      if (t.type.has_value() && !t.type->empty()) {
        doc.add_str(to, "type", *t.type);
      }
      doc.add_str(to, "name", t.name);
      if (!t.description.empty()) {
        doc.add_str(to, "description", t.description);
      }
      if (!t.input_schema.is_null()) {
        doc.add_json(to, "input_schema", t.input_schema);
      }
      write_cache_control(doc, to, t.cache);
      doc.arr_add_val(tarr, to);
    }
    doc.add_val(root, "tools", tarr);

    if (auto c = req.choice.resolve()) {
      auto* co = doc.obj();
      match(
          *c,
          [&](auto_choice const& x) {
            doc.add_str(co, "type", "auto");
            if (x.disable_parallel) {
              doc.add_bool(co, "disable_parallel_tool_use", true);
            }
          },
          [&](any_choice const& x) {
            doc.add_str(co, "type", "any");
            if (x.disable_parallel) {
              doc.add_bool(co, "disable_parallel_tool_use", true);
            }
          },
          [&](none_choice const&) { doc.add_str(co, "type", "none"); },
          [&](tool_name_choice const& x) {
            doc.add_str(co, "type", "tool");
            doc.add_str(co, "name", x.name);
            if (x.disable_parallel) {
              doc.add_bool(co, "disable_parallel_tool_use", true);
            }
          });
      doc.add_val(root, "tool_choice", co);
    }
  }

  if (auto th = req.thinking.resolve()) {
    auto* to = doc.obj();
    match(
        *th, [&](thinking_disabled const&) { doc.add_str(to, "type", "disabled"); },
        [&](thinking_enabled const& e) {
          doc.add_str(to, "type", "enabled");
          doc.add_int(to, "budget_tokens", e.budget_tokens);
        },
        [&](thinking_adaptive const&) { doc.add_str(to, "type", "adaptive"); });
    doc.add_val(root, "thinking", to);
  }

  doc.add_bool(root, "stream", stream);

  if (auto eb = req.extra_body.resolve(); eb && eb->is_object()) {
    doc.merge_object(root, *eb);
  }

  encoded_wire_request out;
  out.path = "/messages";
  if (auto betas = req.beta_headers.resolve(); betas && !betas->empty()) {
    std::string joined;
    for (auto const& b : *betas) {
      if (!joined.empty()) {
        joined.push_back(',');
      }
      joined += b;
    }
    if (!joined.empty()) {
      out.headers.push_back({"anthropic-beta", std::move(joined)});
    }
  }
  auto body = doc.dump(root);
  if (!body) {
    return std::unexpected(error{error_kind::serialization, "failed to serialize request body"});
  }
  out.body = std::move(*body);
  return out;
}

usage_info parse_native_usage(yyjson_val* u) {
  usage_info out;
  if (u == nullptr || !yyjson_is_obj(u)) {
    return out;
  }
  out.input_tokens = yy_int(u, "input_tokens", 0);
  out.output_tokens = yy_int(u, "output_tokens", 0);
  out.cache_creation_input_tokens = yy_int(u, "cache_creation_input_tokens", 0);
  out.cache_read_input_tokens = yy_int(u, "cache_read_input_tokens", 0);
  return out;
}

token_usage native_usage_to_unified(usage_info const& u) {
  token_usage out;
  out.input_tokens = u.input_tokens;
  out.output_tokens = u.output_tokens;
  out.cache_write_tokens = u.cache_creation_input_tokens;
  out.cache_read_tokens = u.cache_read_input_tokens;
  out.total_tokens = u.input_tokens + u.output_tokens;
  return out;
}

content_block parse_native_block(yyjson_val* b) {
  if (b == nullptr || !yyjson_is_obj(b)) {
    return raw_block{"unknown", nullptr};
  }
  auto type = yy_str(b, "type");
  if (type == "text") {
    text_block tb;
    tb.text = yy_string(b, "text");
    if (yyjson_val* cit = yyjson_obj_get(b, "citations"); cit != nullptr && !yyjson_is_null(cit)) {
      tb.citations = yyjson_to_nlohmann(cit);
    }
    return tb;
  }
  if (type == "thinking") {
    return thinking_block{
        .thinking = yy_string(b, "thinking"),
        .signature = yy_string(b, "signature"),
    };
  }
  if (type == "redacted_thinking") {
    return redacted_thinking_block{.data = yy_string(b, "data")};
  }
  if (type == "tool_use") {
    tool_use_block tu;
    tu.id = yy_string(b, "id");
    tu.name = yy_string(b, "name");
    if (yyjson_val* in = yyjson_obj_get(b, "input"); in != nullptr && yyjson_is_obj(in)) {
      tu.input = yyjson_to_nlohmann(in);
    } else {
      tu.input = json::object();
    }
    return tu;
  }
  return raw_block{std::string{type}, yyjson_to_nlohmann(b)};
}

response parse_native_response_obj(yyjson_val* root, std::string_view request_id,
                                   bool capture_raw) {
  response out;
  out.id = yy_string(root, "id");
  out.type = yy_string(root, "type");
  out.role = yy_string(root, "role");
  out.model = yy_string(root, "model");
  out.request_id = std::string{request_id};
  out.native_stop_reason = yy_string(root, "stop_reason");
  out.stop_sequence = yy_string(root, "stop_sequence");
  out.stop = parse_stop_reason(out.native_stop_reason);
  if (yyjson_val* u = yy_obj(root, "usage")) {
    out.usage = parse_native_usage(u);
  }
  bool has_tool_use = false;
  if (yyjson_val* arr = yy_arr(root, "content")) {
    yyjson_val* b = nullptr;
    yyjson_arr_iter iter = yyjson_arr_iter_with(arr);
    while ((b = yyjson_arr_iter_next(&iter)) != nullptr) {
      auto blk = parse_native_block(b);
      has_tool_use = has_tool_use || std::holds_alternative<tool_use_block>(blk);
      out.content.push_back(std::move(blk));
    }
  }
  out.stop = with_tool_calls(out.stop, has_tool_use);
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
    return std::unexpected(error{error_kind::decode, "Anthropic response must be a JSON object"});
  }
  if (yy_str(doc->root, "type") == "error" ||
      (yyjson_obj_get(doc->root, "error") != nullptr &&
       !yyjson_is_null(yyjson_obj_get(doc->root, "error")))) {
    yyjson_val* err_val = yyjson_obj_get(doc->root, "error");
    return std::unexpected(vendor_error_from_yyjson(err_val != nullptr ? err_val : doc->root,
                                                    "Anthropic provider error", 200, request_id));
  }
  return parse_native_response_obj(doc->root, request_id, capture_raw);
}

content_part native_block_to_unified(content_block const& b) {
  return match(
      b, [](text_block const& x) -> content_part { return text_part{x.text}; },
      [](image_block const& x) -> content_part {
        return match(
            x.source,
            [](base64_source const& s) -> content_part {
              return part::image_base64(s.media_type, s.data);
            },
            [](url_source const& s) -> content_part { return part::image_url(s.url); },
            [](file_id_source const& s) -> content_part {
              return image_part{image_part::file_id_source{s.file_id}};
            });
      },
      [](document_block const& x) -> content_part {
        return match(
            x.source,
            [&](base64_source const& s) -> content_part {
              return part::document_base64(s.media_type, s.data, x.title);
            },
            [&](url_source const& s) -> content_part {
              return document_part{document_part::url_source{s.url}, x.title};
            },
            [&](plain_text_source const& s) -> content_part {
              return part::document_base64(s.media_type, s.data, x.title);
            },
            [&](file_id_source const& s) -> content_part {
              return document_part{document_part::file_id_source{s.file_id}, x.title};
            });
      },
      [](thinking_block const& x) -> content_part {
        return reasoning_part{.text = x.thinking, .signature = x.signature};
      },
      [](redacted_thinking_block const& x) -> content_part {
        return reasoning_part{.signature = x.data, .redacted = true};
      },
      [](tool_use_block const& x) -> content_part {
        return tool_call_part{
            .id = x.id,
            .name = x.name,
            .arguments_json = dump_json_yy(x.input),
        };
      },
      [](tool_result_block const& x) -> content_part {
        tool_result_part tr;
        tr.call_id = x.tool_use_id;
        tr.is_error = x.is_error;
        if (auto const* str_val = std::get_if<std::string>(&x.content)) {
          tr.content.push_back(text_part{*str_val});
        } else if (auto const* subs = std::get_if<std::vector<tool_result_subblock>>(&x.content)) {
          for (auto const& sub : *subs) {
            match(
                sub.content,
                [&](text_block const& tb) { tr.content.push_back(text_part{tb.text}); },
                [&](image_block const& ib) {
                  match(
                      ib.source,
                      [&](base64_source const& s) {
                        tr.content.push_back(
                            image_part{image_part::base64_source{s.media_type, s.data}});
                      },
                      [&](url_source const& s) {
                        tr.content.push_back(image_part{image_part::url_source{s.url}});
                      },
                      [&](file_id_source const& s) {
                        tr.content.push_back(image_part{image_part::file_id_source{s.file_id}});
                      });
                });
          }
        }
        return tr;
      },
      [](raw_block const& x) -> content_part {
        return raw_part{protocol_kind::anthropic, x.type, x.payload};
      });
}

llm::response native_response_to_unified(response const& r) {
  llm::response out;
  out.protocol = protocol_kind::anthropic;
  out.id = r.id;
  out.model = r.model;
  out.request_id = r.request_id;
  out.finish_reason = r.stop;
  out.native_finish_reason = r.native_stop_reason;
  out.usage = native_usage_to_unified(r.usage);
  out.raw_response = r.raw;
  out.message.role = role::assistant;
  for (auto const& b : r.content) {
    out.message.parts.push_back(native_block_to_unified(b));
  }
  out.finish_reason = with_tool_calls(out.finish_reason, out.has_tool_calls());
  return out;
}

image_block unified_image_to_native(image_part const& i) {
  image_block ib;
  ib.source = match(
      i.source,
      [](image_part::base64_source const& s)
          -> std::variant<base64_source, url_source, file_id_source> {
        return base64_source{s.media_type, s.data};
      },
      [](image_part::url_source const& s)
          -> std::variant<base64_source, url_source, file_id_source> { return url_source{s.url}; },
      [](image_part::file_id_source const& s)
          -> std::variant<base64_source, url_source, file_id_source> {
        return file_id_source{s.file_id};
      });
  return ib;
}

result<content_block> unified_part_to_native(content_part const& p) {
  return match(
      p, [](text_part const& t) -> result<content_block> { return text_block{.text = t.text}; },
      [](image_part const& i) -> result<content_block> { return unified_image_to_native(i); },
      [](audio_part const&) -> result<content_block> {
        return std::unexpected(error{error_kind::unsupported_feature,
                                     "Anthropic Messages API does not support audio_part"});
      },
      [](document_part const& d) -> result<content_block> {
        document_block db;
        db.title = d.filename;
        db.source = match(
            d.source,
            [](document_part::base64_source const& b)
                -> std::variant<base64_source, url_source, plain_text_source, file_id_source> {
              return base64_source{b.media_type, b.data};
            },
            [](document_part::url_source const& u)
                -> std::variant<base64_source, url_source, plain_text_source, file_id_source> {
              return url_source{u.url};
            },
            [](document_part::file_id_source const& f)
                -> std::variant<base64_source, url_source, plain_text_source, file_id_source> {
              return file_id_source{f.file_id};
            });
        return db;
      },
      [](reasoning_part const& r) -> result<content_block> {
        if (r.redacted) {
          return redacted_thinking_block{.data = r.signature};
        }
        return thinking_block{.thinking = r.text, .signature = r.signature};
      },
      [](tool_call_part const& t) -> result<content_block> {
        json parsed_in = json::object();
        if (!t.arguments_json.empty()) {
          auto parsed = parse_json_yy(t.arguments_json);
          if (!parsed || !parsed->is_object()) {
            return std::unexpected(error{error_kind::serialization,
                                         "Anthropic tool_use input must be a valid JSON object"});
          }
          parsed_in = std::move(*parsed);
        }
        return tool_use_block{.id = t.id, .name = t.name, .input = std::move(parsed_in)};
      },
      [](tool_result_part const& t) -> result<content_block> {
        tool_result_block tr;
        tr.tool_use_id = t.call_id;
        tr.is_error = t.is_error;
        if (t.content.empty()) {
          tr.content = std::string{};
        } else if (t.content.size() == 1U && std::holds_alternative<text_part>(t.content[0])) {
          tr.content = std::get<text_part>(t.content[0]).text;
        } else {
          std::vector<tool_result_subblock> subs;
          for (auto const& item : t.content) {
            if (auto const* tp = std::get_if<text_part>(&item)) {
              subs.push_back(tool_result_subblock{text_block{.text = tp->text}});
            } else if (auto const* ip = std::get_if<image_part>(&item)) {
              subs.push_back(tool_result_subblock{unified_image_to_native(*ip)});
            } else if (auto const* jp = std::get_if<json>(&item)) {
              subs.push_back(tool_result_subblock{text_block{.text = dump_json_yy(*jp)}});
            }
          }
          tr.content = std::move(subs);
        }
        return tr;
      },
      [](refusal_part const& r) -> result<content_block> { return text_block{.text = r.refusal}; },
      [](raw_part const& r) -> result<content_block> {
        return raw_block{.type = r.type, .payload = r.payload};
      });
}

result<request> unified_to_native_request(generate_request const& req, endpoint const& ep) {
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

    std::string target_role = (m.role == role::assistant) ? "assistant" : "user";
    std::vector<content_block> blocks;
    for (auto const& p : m.parts) {
      auto converted = unified_part_to_native(p);
      if (!converted) {
        return std::unexpected(converted.error());
      }
      blocks.push_back(std::move(*converted));
    }

    // Merge consecutive messages of the same Anthropic role ("user" + "tool", etc.)
    if (!out.messages.empty() && out.messages.back().role == target_role) {
      for (auto& b : blocks) {
        out.messages.back().content.push_back(std::move(b));
      }
    } else {
      out.messages.push_back(
          native_message{.role = std::move(target_role), .content = std::move(blocks)});
    }
  }

  if (!sys.empty()) {
    if (req.options.anthropic.cache_system.resolve().value_or(false)) {
      out.system =
          std::vector<system_block>{system_block{.text = std::move(sys), .cache = cache_control{}}};
    } else {
      out.system = std::move(sys);
    }
  }

  return out;
}

struct anthropic_stream_aggregator {
  struct block_acc {
    std::string type;
    std::string text;
    std::string thinking;
    std::string signature;
    std::string redacted_data;
    std::string id;
    std::string name;
    std::string partial_json;
    json raw_payload;
  };

  bool capture_raw = false;
  bool saw_start = false;
  bool saw_end = false;
  std::string id;
  std::string model;
  std::string native_stop;
  std::string stop_seq;
  stop_reason stop = stop_reason::none;
  usage_info usage;
  std::vector<block_acc> blocks;
  std::vector<json> raw_events;

  explicit anthropic_stream_aggregator(bool capture) : capture_raw(capture) {}

  void ensure_block(std::size_t idx) {
    if (blocks.size() <= idx) {
      blocks.resize(idx + 1U);
    }
  }

  // `partial` aggregates whatever arrived so far instead of insisting on a complete stream.
  result<response> build_final(std::string_view request_id, bool partial = false) const {
    if (!partial && (!saw_start || !saw_end)) {
      return std::unexpected(
          error{error_kind::protocol, "Anthropic SSE stream ended before completion"});
    }
    response out;
    out.id = id;
    out.type = "message";
    out.role = "assistant";
    out.model = model;
    out.request_id = std::string{request_id};
    out.native_stop_reason = native_stop;
    out.stop_sequence = stop_seq;
    out.usage = usage;

    bool has_tool_use = false;
    for (auto const& b : blocks) {
      if (b.type == "text") {
        out.content.push_back(text_block{.text = b.text});
      } else if (b.type == "thinking") {
        out.content.push_back(thinking_block{.thinking = b.thinking, .signature = b.signature});
      } else if (b.type == "redacted_thinking") {
        out.content.push_back(redacted_thinking_block{.data = b.redacted_data});
      } else if (b.type == "tool_use") {
        has_tool_use = true;
        auto parsed_in =
            parse_json_yy(b.partial_json.empty() ? "{}" : b.partial_json).value_or(json::object());
        out.content.push_back(
            tool_use_block{.id = b.id, .name = b.name, .input = std::move(parsed_in)});
      } else if (!b.type.empty()) {
        out.content.push_back(raw_block{.type = b.type, .payload = b.raw_payload});
      }
    }
    out.stop = with_tool_calls(stop, has_tool_use);
    if (capture_raw && !raw_events.empty()) {
      out.raw = raw_events;
    }
    return out;
  }
};

// Parses one SSE event into an Anthropic event and folds it into the aggregator. This is the one
// parsing and aggregation path behind both the native and the unified stream decoder.
class anthropic_stream_core {
 public:
  explicit anthropic_stream_core(bool capture_raw) : agg_(capture_raw) {}

  // A missing optional is the "[DONE]" sentinel some gateways append after message_stop.
  result<std::optional<event>> on_event(std::string_view event_name, std::string_view data) {
    if (data == "[DONE]") {
      agg_.saw_end = true;
      return std::nullopt;
    }
    auto doc = read_yyjson(data);
    if (!doc) {
      return std::unexpected(doc.error());
    }
    if (!yyjson_is_obj(doc->root)) {
      return std::unexpected(error{error_kind::decode, "Anthropic SSE data must be JSON object"});
    }

    std::string_view name = event_name;
    if (name.empty() || name == "message") {
      name = yy_str(doc->root, "type", "message");
    }
    last_event_type_.assign(name);

    if (agg_.capture_raw) {
      agg_.raw_events.push_back(yyjson_to_nlohmann(doc->root));
    }

    if (name == "error") {
      yyjson_val* e = yyjson_obj_get(doc->root, "error");
      return std::unexpected(
          vendor_error_from_yyjson(e != nullptr ? e : doc->root, "Anthropic stream error", 200));
    }

    auto ev = [](auto&& e) { return std::optional<event>(event(std::forward<decltype(e)>(e))); };
    auto idx_of = [](yyjson_val* root) {
      return static_cast<std::size_t>(std::max<std::int64_t>(0, yy_int(root, "index", 0)));
    };

    if (name == "message_start") {
      agg_.saw_start = true;
      yyjson_val* m = yy_obj(doc->root, "message");
      response init = m != nullptr ? parse_native_response_obj(m, {}, false) : response{};
      agg_.id = init.id;
      agg_.model = init.model;
      agg_.usage = init.usage;
      return ev(events::message_start{std::move(init)});
    }

    if (name == "content_block_start") {
      auto idx = idx_of(doc->root);
      agg_.ensure_block(idx);
      yyjson_val* cb = yy_obj(doc->root, "content_block");
      auto& slot = agg_.blocks[idx];
      slot.type = yy_string(cb, "type");
      if (slot.type == "text") {
        slot.text = yy_string(cb, "text");
      } else if (slot.type == "thinking") {
        slot.thinking = yy_string(cb, "thinking");
        slot.signature = yy_string(cb, "signature");
      } else if (slot.type == "redacted_thinking") {
        slot.redacted_data = yy_string(cb, "data");
      } else if (slot.type == "tool_use") {
        slot.id = yy_string(cb, "id");
        slot.name = yy_string(cb, "name");
      } else if (cb != nullptr) {
        slot.raw_payload = yyjson_to_nlohmann(cb);
      }
      return ev(events::content_block_start{idx, parse_native_block(cb)});
    }

    if (name == "content_block_delta") {
      auto idx = idx_of(doc->root);
      agg_.ensure_block(idx);
      auto& slot = agg_.blocks[idx];
      yyjson_val* d = yy_obj(doc->root, "delta");
      auto dtype = yy_str(d, "type");
      if (dtype == "text_delta") {
        auto v = yy_string(d, "text");
        slot.text += v;
        return ev(events::content_block_delta{idx, events::text_delta{idx, std::move(v)}});
      }
      if (dtype == "thinking_delta") {
        auto v = yy_string(d, "thinking");
        slot.thinking += v;
        return ev(events::content_block_delta{idx, events::thinking_delta{idx, std::move(v)}});
      }
      if (dtype == "signature_delta") {
        auto v = yy_string(d, "signature");
        slot.signature += v;
        return ev(events::content_block_delta{idx, events::signature_delta{idx, std::move(v)}});
      }
      if (dtype == "input_json_delta") {
        auto v = yy_string(d, "partial_json");
        slot.partial_json += v;
        return ev(events::content_block_delta{idx, events::input_json_delta{idx, std::move(v)}});
      }
      return ev(events::raw_event{std::string{dtype}, yyjson_to_nlohmann(doc->root)});
    }

    if (name == "content_block_stop") {
      return ev(events::content_block_stop{idx_of(doc->root)});
    }

    if (name == "message_delta") {
      agg_.saw_end = true;
      yyjson_val* d = yy_obj(doc->root, "delta");
      agg_.native_stop = yy_string(d, "stop_reason");
      agg_.stop_seq = yy_string(d, "stop_sequence");
      agg_.stop = parse_stop_reason(agg_.native_stop);
      if (yyjson_val* u = yy_obj(doc->root, "usage")) {
        agg_.usage.output_tokens = yy_int(u, "output_tokens", agg_.usage.output_tokens);
        agg_.usage.input_tokens = yy_int(u, "input_tokens", agg_.usage.input_tokens);
        agg_.usage.cache_read_input_tokens =
            yy_int(u, "cache_read_input_tokens", agg_.usage.cache_read_input_tokens);
        agg_.usage.cache_creation_input_tokens =
            yy_int(u, "cache_creation_input_tokens", agg_.usage.cache_creation_input_tokens);
      }
      return ev(events::message_delta{agg_.stop, agg_.native_stop, agg_.stop_seq, agg_.usage});
    }

    if (name == "message_stop") {
      agg_.saw_end = true;
      return ev(events::message_stop{});
    }

    if (name == "ping") {
      return ev(events::ping{});
    }

    return ev(events::raw_event{std::string{name}, yyjson_to_nlohmann(doc->root)});
  }

  result<response> finish(std::string_view request_id) const {
    return agg_.build_final(request_id);
  }

  // Aggregates what was received so far: the completeness checks of finish() are skipped.
  result<response> finish_partial(std::string_view request_id) const {
    return agg_.build_final(request_id, true);
  }

  const anthropic_stream_aggregator& state() const noexcept { return agg_; }

  // Event name ("type") of the frame most recently handed to on_event().
  std::string_view last_event_type() const noexcept { return last_event_type_; }

 private:
  anthropic_stream_aggregator agg_;
  std::string last_event_type_;
};

using native_anthropic_stream_decoder = core_stream_decoder<event, response, anthropic_stream_core>;

// The Unified view of the same state machine. Events with a Unified counterpart are mapped, the
// others are forwarded verbatim as vendor_event (ping is only a keep-alive and is dropped).
class unified_anthropic_stream_decoder final : public stream_decoder {
 public:
  explicit unified_anthropic_stream_decoder(bool capture_raw) : core_(capture_raw) {}

  task<result<bool>> on_sse_event(std::string_view event_name, std::string_view data,
                                  event_emitter& emit) override {
    auto frame = core_.on_event(event_name, data);
    if (!frame) {
      co_return std::unexpected(frame.error());
    }
    if (!*frame) {
      co_return true;
    }
    co_return co_await project(std::move(**frame), data, emit);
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
  task<bool> project(event&& ev, std::string_view data, event_emitter& emit) {
    co_return co_await match(
        std::move(ev),
        [&](events::message_start&& e) { return on_message_start(std::move(e), emit); },
        [&](events::content_block_start&& e) { return on_block_start(std::move(e), data, emit); },
        [&](events::content_block_delta&& e) { return on_block_delta(std::move(e), emit); },
        [&](events::content_block_stop&& e) { return on_block_stop(std::move(e), data, emit); },
        [&](events::message_delta&& e) { return on_message_delta(std::move(e), emit); },
        [&](events::ping&&) { return ready<bool>(true); },
        [&](events::raw_event&& e) {
          return emit(stream_events::vendor_event{std::move(e.type), std::move(e.payload)});
        },
        [&](auto&&) { return vendor(data, emit); });
  }

  task<bool> vendor(std::string_view data, event_emitter& emit) {
    co_return co_await emit(stream_events::vendor_event{
        std::string{core_.last_event_type()}, parse_json_yy(data).value_or(json(nullptr))});
  }

  task<bool> on_message_start(events::message_start&& e, event_emitter& emit) {
    co_return co_await emit(stream_events::message_start{e.value.id, e.value.model});
  }

  task<bool> on_block_start(events::content_block_start&& e, std::string_view data,
                            event_emitter& emit) {
    if (auto const* tu = std::get_if<tool_use_block>(&e.block)) {
      co_return co_await emit(stream_events::tool_call_start{0U, e.index, tu->id, tu->name, {}});
    }
    co_return co_await vendor(data, emit);
  }

  task<bool> on_block_delta(events::content_block_delta&& e, event_emitter& emit) {
    auto const& blocks = core_.state().blocks;
    co_return co_await match(
        std::move(e.delta),
        [&](events::text_delta&& d) {
          return emit(stream_events::text_delta{0U, e.index, std::move(d.text)});
        },
        [&](events::thinking_delta&& d) {
          return emit(stream_events::reasoning_delta{0U, e.index, std::move(d.thinking), {}});
        },
        [&](events::signature_delta&& d) {
          return emit(stream_events::reasoning_delta{0U, e.index, {}, std::move(d.signature)});
        },
        [&](events::input_json_delta&& d) {
          std::string id = e.index < blocks.size() ? blocks[e.index].id : std::string{};
          return emit(stream_events::tool_call_delta{0U, e.index, std::move(id),
                                                     std::move(d.partial_json)});
        },
        [&](events::raw_event&& d) {
          return emit(stream_events::vendor_event{std::move(d.type), std::move(d.payload)});
        });
  }

  task<bool> on_block_stop(events::content_block_stop&& e, std::string_view data,
                           event_emitter& emit) {
    auto const& blocks = core_.state().blocks;
    if (e.index >= blocks.size() || blocks[e.index].type != "tool_use") {
      co_return co_await vendor(data, emit);
    }
    auto const& slot = blocks[e.index];
    tool_call_part call{.id = slot.id,
                        .name = slot.name,
                        .arguments_json = slot.partial_json.empty() ? "{}" : slot.partial_json};
    co_return co_await emit(stream_events::tool_call_done{0U, e.index, std::move(call)});
  }

  task<bool> on_message_delta(events::message_delta&& e, event_emitter& emit) {
    bool has_tool_use = false;
    for (auto const& b : core_.state().blocks) {
      has_tool_use = has_tool_use || b.type == "tool_use";
    }
    if (!co_await emit(stream_events::usage_update{native_usage_to_unified(e.use)})) {
      co_return false;
    }
    co_return co_await emit(stream_events::message_finish{0U, with_tool_calls(e.stop, has_tool_use),
                                                          e.native_stop_reason});
  }

  anthropic_stream_core core_;
};

class anthropic_adapter final : public protocol_adapter {
 public:
  protocol_kind kind() const noexcept override { return protocol_kind::anthropic; }

  result<encoded_wire_request> encode_request(generate_request const& req, endpoint const& ep,
                                              bool stream) const override {
    if (auto v = validate_req(req, ep); !v) {
      return std::unexpected(v.error());
    }
    bool allow_empty_model = ep.dialect.openrouter_extensions &&
                             req.options.openrouter.fallback_models.has_value() &&
                             !req.options.openrouter.fallback_models.value().empty();
    auto nat = unified_to_native_request(req, ep);
    if (!nat) {
      return std::unexpected(nat.error());
    }
    return encode_native_request(*nat, ep, stream, allow_empty_model);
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
    return std::make_unique<unified_anthropic_stream_decoder>(capture_raw);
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
      .proto = protocol_kind::anthropic,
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

task<result<messages_stream>> client_view::create_stream(request req) const {
  auto effective = resolve_view_request(*core_, endpoint_, defaults_, req);
  auto wire = encode_native_request(effective, endpoint_, true);
  if (!wire) {
    co_return std::unexpected(wire.error());
  }
  bool capture_raw_stream = effective.capture_raw.resolve().value_or(false);
  bool capture_raw_fallback = effective.capture_raw.resolve().value_or(true);
  execution_params params{
      .ep = endpoint_,
      .proto = protocol_kind::anthropic,
      .model = effective.model.resolve().value_or(""),
      .extra_headers = std::move(effective.extra_headers),
      .timeout = effective.timeout.resolve(),
      .retry = effective.retry.resolve(),
  };
  co_return co_await core_->execute_stream_custom<event, response>(
      std::move(params), std::move(*wire),
      [capture_raw_stream]() -> std::unique_ptr<typed_stream_decoder<event, response>> {
        return std::make_unique<native_anthropic_stream_decoder>(capture_raw_stream);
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

}  // namespace llm::proto::anthropic

namespace llm::detail {
std::shared_ptr<protocol_adapter> make_anthropic_adapter() {
  return std::make_shared<proto::anthropic::anthropic_adapter>();
}
}  // namespace llm::detail
