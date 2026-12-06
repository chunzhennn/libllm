#include <llm/protocol/openai_responses.hpp>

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

namespace llm::proto::openai_responses {
namespace {

using namespace llm::detail;

// Maps the Unified options to the native request. It is the one mapping for both layers: native
// client_views apply it to the client-level defaults, the Unified layer to the merged request.
request defaults_to_native(request_defaults const& d, endpoint const& ep) {
  request out;
  out.model = d.model;
  out.instructions = d.system;
  out.previous_response_id = d.options.openai_responses.previous_response_id;
  out.conversation = d.options.openai_responses.conversation_id;
  out.truncation = d.options.openai_responses.truncation;
  out.user = d.options.user;
  out.max_output_tokens = d.options.max_tokens;
  out.temperature = d.options.temperature;
  out.top_p = d.options.top_p;
  out.parallel_tool_calls = d.options.parallel_tool_calls;
  out.store = d.options.openai_responses.store;
  out.background = d.options.openai_responses.background;
  out.include = d.options.openai_responses.include;
  out.choice = d.choice;
  json extra = json::object();
  merge_gateway_extras(d.options, ep, extra);
  if (!extra.empty()) {
    out.extra_body = std::move(extra);
  }
  out.capture_raw = d.options.capture_raw_response;
  out.extra_headers = d.extra_headers;
  out.timeout = d.timeout;
  out.retry = d.retry;

  if (d.options.format.is_cleared()) {
    out.text = unset;
  } else if (d.options.format.has_value()) {
    out.text = text_config{.format = d.options.format.value()};
  }

  if (d.options.reasoning.effort.is_cleared() &&
      d.options.reasoning.include_thoughts.is_cleared()) {
    out.reasoning = unset;
  } else if (d.options.reasoning.effort.has_value() ||
             d.options.reasoning.include_thoughts.has_value()) {
    reasoning_param rp;
    rp.effort = d.options.reasoning.effort;
    if (d.options.reasoning.include_thoughts.resolve().value_or(false)) {
      rp.summary = std::string{"auto"};
    }
    out.reasoning = std::move(rp);
  }

  if (d.tools.is_cleared()) {
    out.tools = unset;
  } else if (d.tools.has_value()) {
    std::vector<tool_def> defs;
    for (auto const& t : d.tools.value()) {
      defs.push_back(function_tool{t.name, t.description, t.parameters, t.strict});
    }
    out.tools = std::move(defs);
  }
  return out;
}

request merge_native_requests(request const& base, request const& over) {
  if (!over.inherit_defaults) {
    return over;
  }
  request out;
  out.model = mp(base.model, over.model);
  out.instructions = mp(base.instructions, over.instructions);
  out.previous_response_id = mp(base.previous_response_id, over.previous_response_id);
  out.conversation = mp(base.conversation, over.conversation);
  out.truncation = mp(base.truncation, over.truncation);
  out.service_tier = mp(base.service_tier, over.service_tier);
  out.user = mp(base.user, over.user);

  bool over_empty = (std::holds_alternative<std::string>(over.input) &&
                     std::get<std::string>(over.input).empty()) ||
                    (std::holds_alternative<std::vector<input_item>>(over.input) &&
                     std::get<std::vector<input_item>>(over.input).empty());
  out.input = over_empty ? base.input : over.input;

  out.max_output_tokens = mp(base.max_output_tokens, over.max_output_tokens);
  out.max_tool_calls = mp(base.max_tool_calls, over.max_tool_calls);
  out.top_logprobs = mp(base.top_logprobs, over.top_logprobs);
  out.temperature = mp(base.temperature, over.temperature);
  out.top_p = mp(base.top_p, over.top_p);
  out.parallel_tool_calls = mp(base.parallel_tool_calls, over.parallel_tool_calls);
  out.store = mp(base.store, over.store);
  out.background = mp(base.background, over.background);

  if (over.reasoning.is_cleared()) {
    out.reasoning = unset;
  } else if (over.reasoning.is_inherited()) {
    out.reasoning = base.reasoning;
  } else if (base.reasoning.has_value()) {
    reasoning_param rp;
    rp.effort = mp(base.reasoning.value().effort, over.reasoning.value().effort);
    rp.summary = mp(base.reasoning.value().summary, over.reasoning.value().summary);
    out.reasoning = std::move(rp);
  } else {
    out.reasoning = over.reasoning;
  }

  out.text = mp(base.text, over.text);
  out.tools = mp(base.tools, over.tools);
  out.choice = mp(base.choice, over.choice);
  out.include = mp(base.include, over.include);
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

yyjson_mut_val* encode_input_content(yy_mut_doc const& doc, input_content const& c) {
  return match(
      c,
      [&](input_text const& x) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "input_text");
        doc.add_str(o, "text", x.text);
        return o;
      },
      [&](input_image const& x) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "input_image");
        doc.add_str(o, "detail", to_string(x.detail));
        if (!x.file_id.empty()) {
          doc.add_str(o, "file_id", x.file_id);
        } else {
          doc.add_str(o, "image_url", x.url);
        }
        return o;
      },
      [&](input_file const& x) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "input_file");
        if (!x.filename.empty()) {
          doc.add_str(o, "filename", x.filename);
        }
        if (!x.file_id.empty()) {
          doc.add_str(o, "file_id", x.file_id);
        } else if (!x.file_url.empty()) {
          doc.add_str(o, "file_url", x.file_url);
        } else if (!x.file_data.empty()) {
          doc.add_str(o, "file_data", x.file_data);
        }
        return o;
      },
      [&](output_text const& x) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "output_text");
        doc.add_str(o, "text", x.text);
        if (x.annotations.is_array() && !x.annotations.empty()) {
          doc.add_json(o, "annotations", x.annotations);
        }
        return o;
      },
      [&](refusal_content const& x) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "refusal");
        doc.add_str(o, "refusal", x.refusal);
        return o;
      });
}

yyjson_mut_val* encode_input_item(yy_mut_doc const& doc, input_item const& item) {
  return match(
      item,
      [&](message_item const& m) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "message");
        if (!m.id.empty()) {
          doc.add_str(o, "id", m.id);
        }
        doc.add_str(o, "role", to_string(m.role));
        auto* carr = doc.arr();
        for (auto const& part : m.content) {
          doc.arr_add_val(carr, encode_input_content(doc, part));
        }
        doc.add_val(o, "content", carr);
        return o;
      },
      [&](function_call_item const& fc) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "function_call");
        if (!fc.id.empty()) {
          doc.add_str(o, "id", fc.id);
        }
        doc.add_str(o, "call_id", fc.call_id.empty() ? fc.id : fc.call_id);
        doc.add_str(o, "name", fc.name);
        doc.add_str(o, "arguments", fc.arguments.empty() ? "{}" : fc.arguments);
        if (!fc.status.empty()) {
          doc.add_str(o, "status", fc.status);
        }
        return o;
      },
      [&](function_call_output_item const& fco) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "function_call_output");
        doc.add_str(o, "call_id", fco.call_id);
        if (auto const* s = std::get_if<std::string>(&fco.output)) {
          doc.add_str(o, "output", *s);
        } else if (auto const* arr = std::get_if<std::vector<input_content>>(&fco.output)) {
          auto* oarr = doc.arr();
          for (auto const& sub : *arr) {
            doc.arr_add_val(oarr, encode_input_content(doc, sub));
          }
          doc.add_val(o, "output", oarr);
        }
        if (!fco.status.empty()) {
          doc.add_str(o, "status", fco.status);
        }
        return o;
      },
      [&](reasoning_item const& r) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "reasoning");
        if (!r.id.empty()) {
          doc.add_str(o, "id", r.id);
        }
        auto* sarr = doc.arr();
        for (auto const& s : r.summary) {
          auto* so = doc.obj();
          doc.add_str(so, "type", "summary_text");
          doc.add_str(so, "text", s);
          doc.arr_add_val(sarr, so);
        }
        doc.add_val(o, "summary", sarr);
        if (!r.encrypted_content.empty()) {
          doc.add_str(o, "encrypted_content", r.encrypted_content);
        }
        if (!r.status.empty()) {
          doc.add_str(o, "status", r.status);
        }
        return o;
      },
      [&](item_reference_item const& ref) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "item_reference");
        doc.add_str(o, "id", ref.id);
        return o;
      },
      [&](raw_item const& raw) { return doc.from_json(raw.payload); });
}

yyjson_mut_val* encode_tool_def(yy_mut_doc const& doc, tool_def const& td) {
  return match(
      td,
      [&](function_tool const& f) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "function");
        doc.add_str(o, "name", f.name);
        if (!f.description.empty()) {
          doc.add_str(o, "description", f.description);
        }
        doc.add_json(o, "parameters", f.parameters);
        if (f.strict.has_value()) {
          doc.add_bool(o, "strict", *f.strict);
        }
        return o;
      },
      [&](web_search_tool const& w) {
        auto* o = doc.obj();
        doc.add_str(o, "type", w.type.empty() ? "web_search_preview" : w.type);
        if (!w.search_context_size.empty()) {
          doc.add_str(o, "search_context_size", w.search_context_size);
        }
        if (!w.user_location.is_null() && !w.user_location.empty()) {
          doc.add_json(o, "user_location", w.user_location);
        }
        return o;
      },
      [&](file_search_tool const& fs) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "file_search");
        auto* ids = doc.arr();
        for (auto const& id : fs.vector_store_ids) {
          doc.arr_add_str(ids, id);
        }
        doc.add_val(o, "vector_store_ids", ids);
        if (fs.max_num_results.has_value()) {
          doc.add_int(o, "max_num_results", *fs.max_num_results);
        }
        return o;
      },
      [&](code_interpreter_tool const& ci) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "code_interpreter");
        if (!ci.container.is_null()) {
          doc.add_json(o, "container", ci.container);
        }
        return o;
      },
      [&](mcp_tool const& m) {
        auto* o = doc.obj();
        doc.add_str(o, "type", "mcp");
        doc.add_str(o, "server_label", m.server_label);
        doc.add_str(o, "server_url", m.server_url);
        if (!m.headers.empty()) {
          auto* ho = doc.obj();
          for (auto const& h : m.headers) {
            doc.add_str(ho, h.name.c_str(), h.value);
          }
          doc.add_val(o, "headers", ho);
        }
        if (!m.allowed_tools.empty()) {
          auto* at = doc.arr();
          for (auto const& s : m.allowed_tools) {
            doc.arr_add_str(at, s);
          }
          doc.add_val(o, "allowed_tools", at);
        }
        if (!m.require_approval.empty()) {
          doc.add_str(o, "require_approval", m.require_approval);
        }
        return o;
      },
      [&](raw_tool const& rt) { return doc.from_json(rt.payload); });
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
  if (auto v = req.instructions.resolve(); v && !v->empty()) {
    doc.add_str(root, "instructions", *v);
  }

  if (auto const* s = std::get_if<std::string>(&req.input)) {
    doc.add_str(root, "input", *s);
  } else if (auto const* items = std::get_if<std::vector<input_item>>(&req.input)) {
    auto* iarr = doc.arr();
    for (auto const& it : *items) {
      doc.arr_add_val(iarr, encode_input_item(doc, it));
    }
    doc.add_val(root, "input", iarr);
  }

  if (auto v = req.previous_response_id.resolve()) {
    doc.add_str(root, "previous_response_id", *v);
  }
  if (auto v = req.conversation.resolve()) {
    doc.add_str(root, "conversation", *v);
  }
  if (auto v = req.truncation.resolve()) {
    doc.add_str(root, "truncation", *v);
  }
  if (auto v = req.service_tier.resolve()) {
    doc.add_str(root, "service_tier", *v);
  }
  if (auto v = req.user.resolve()) {
    doc.add_str(root, "user", *v);
  }
  if (auto v = req.max_output_tokens.resolve()) {
    doc.add_int(root, "max_output_tokens", *v);
  }
  if (auto v = req.max_tool_calls.resolve()) {
    doc.add_int(root, "max_tool_calls", *v);
  }
  if (auto v = req.top_logprobs.resolve()) {
    doc.add_int(root, "top_logprobs", *v);
  }
  if (auto v = req.temperature.resolve()) {
    doc.add_real(root, "temperature", *v);
  }
  if (auto v = req.top_p.resolve()) {
    doc.add_real(root, "top_p", *v);
  }
  if (auto v = req.parallel_tool_calls.resolve()) {
    doc.add_bool(root, "parallel_tool_calls", *v);
  }
  if (auto v = req.background.resolve()) {
    doc.add_bool(root, "background", *v);
  }

  if (auto v = req.store.resolve()) {
    doc.add_bool(root, "store", *v);
  } else if (!req.store.is_cleared() && ep.dialect.responses_stateless_default) {
    doc.add_bool(root, "store", false);
  }

  if (auto rp = req.reasoning.resolve()) {
    auto* ro = doc.obj();
    if (auto eff = rp->effort.resolve()) {
      doc.add_str(ro, "effort", to_string(*eff));
    }
    if (auto sum = rp->summary.resolve(); sum && !sum->empty()) {
      doc.add_str(ro, "summary", *sum);
    }
    if (yyjson_mut_obj_size(ro) > 0U) {
      doc.add_val(root, "reasoning", ro);
    }
  }

  if (auto txt = req.text.resolve()) {
    if (auto fmt = txt->format.resolve()) {
      match(
          fmt->value, [](response_format::plain_text const&) {},
          [&](response_format::json_object const&) {
            auto* to = doc.obj();
            auto* fo = doc.obj();
            doc.add_str(fo, "type", "json_object");
            doc.add_val(to, "format", fo);
            doc.add_val(root, "text", to);
          },
          [&](response_format::json_schema const& s) {
            auto* to = doc.obj();
            auto* fo = doc.obj();
            doc.add_str(fo, "type", "json_schema");
            doc.add_str(fo, "name", s.name);
            if (!s.description.empty()) {
              doc.add_str(fo, "description", s.description);
            }
            doc.add_json(fo, "schema", s.schema);
            doc.add_bool(fo, "strict", s.strict);
            doc.add_val(to, "format", fo);
            doc.add_val(root, "text", to);
          });
    }
  }

  if (auto ts = req.tools.resolve(); ts && !ts->empty()) {
    auto* tarr = doc.arr();
    for (auto const& td : *ts) {
      doc.arr_add_val(tarr, encode_tool_def(doc, td));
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
            doc.add_str(co, "name", n.name);
            doc.add_val(root, "tool_choice", co);
          });
    }
  }

  if (auto inc = req.include.resolve(); inc && !inc->empty()) {
    auto* iarr = doc.arr();
    for (auto const& s : *inc) {
      doc.arr_add_str(iarr, s);
    }
    doc.add_val(root, "include", iarr);
  }
  if (auto meta = req.metadata.resolve()) {
    doc.add_json(root, "metadata", *meta);
  }

  doc.add_bool(root, "stream", stream);

  if (auto eb = req.extra_body.resolve(); eb && eb->is_object()) {
    doc.merge_object(root, *eb);
  }

  encoded_wire_request wire;
  wire.path = "/responses";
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
  out.input_tokens = yy_int(u, "input_tokens", yy_int(u, "prompt_tokens", 0));
  out.output_tokens = yy_int(u, "output_tokens", yy_int(u, "completion_tokens", 0));
  out.total_tokens = yy_int(u, "total_tokens", out.input_tokens + out.output_tokens);
  if (yyjson_val* id = yy_obj(u, "input_tokens_details")) {
    out.cached_tokens = yy_int(id, "cached_tokens", 0);
  }
  if (yyjson_val* od = yy_obj(u, "output_tokens_details")) {
    out.reasoning_tokens = yy_int(od, "reasoning_tokens", 0);
  }
  out.cost = yy_opt_num(u, "cost");
  return out;
}

token_usage native_usage_to_unified(usage_info const& u) {
  token_usage out;
  out.input_tokens = u.input_tokens;
  out.output_tokens = u.output_tokens;
  out.total_tokens = u.total_tokens;
  out.cache_read_tokens = u.cached_tokens;
  out.reasoning_tokens = u.reasoning_tokens;
  out.cost_usd = u.cost;
  return out;
}

input_content parse_content_part_yy(yyjson_val* p) {
  if (p == nullptr || !yyjson_is_obj(p)) {
    return output_text{};
  }
  auto type = yy_str(p, "type");
  if (type == "output_text") {
    output_text ot;
    ot.text = yy_string(p, "text");
    if (yyjson_val* ann = yy_arr(p, "annotations")) {
      ot.annotations = yyjson_to_nlohmann(ann);
    }
    return ot;
  }
  if (type == "refusal") {
    return refusal_content{yy_string(p, "refusal")};
  }
  if (type == "input_text" || type == "text") {
    return input_text{yy_string(p, "text")};
  }
  return output_text{yy_string(p, "text")};
}

output_item parse_output_item_yy(yyjson_val* item) {
  if (item == nullptr || !yyjson_is_obj(item)) {
    return output_raw_item{};
  }
  auto type = yy_str(item, "type");
  if (type == "message") {
    output_message_item m;
    m.id = yy_string(item, "id");
    m.status = yy_string(item, "status");
    m.role = parse_role(yy_str(item, "role", "assistant"));
    if (yyjson_val* carr = yy_arr(item, "content")) {
      yyjson_val* cp = nullptr;
      yyjson_arr_iter iter = yyjson_arr_iter_with(carr);
      while ((cp = yyjson_arr_iter_next(&iter)) != nullptr) {
        m.content.push_back(parse_content_part_yy(cp));
      }
    }
    return m;
  }
  if (type == "reasoning") {
    output_reasoning_item r;
    r.id = yy_string(item, "id");
    r.status = yy_string(item, "status");
    r.encrypted_content = yy_string(item, "encrypted_content");
    if (yyjson_val* sarr = yy_arr(item, "summary")) {
      yyjson_val* s = nullptr;
      yyjson_arr_iter iter = yyjson_arr_iter_with(sarr);
      while ((s = yyjson_arr_iter_next(&iter)) != nullptr) {
        if (yyjson_is_str(s)) {
          r.summary.emplace_back(yyjson_get_str(s), yyjson_get_len(s));
        } else if (yyjson_is_obj(s)) {
          auto txt = yy_string(s, "text");
          if (!txt.empty()) {
            r.summary.push_back(std::move(txt));
          }
        }
      }
    }
    if (r.summary.empty()) {
      if (yyjson_val* carr = yy_arr(item, "content")) {
        yyjson_val* cp = nullptr;
        yyjson_arr_iter iter = yyjson_arr_iter_with(carr);
        while ((cp = yyjson_arr_iter_next(&iter)) != nullptr) {
          if (yyjson_is_obj(cp)) {
            auto txt = yy_string(cp, "text");
            if (!txt.empty()) {
              r.summary.push_back(std::move(txt));
            }
          }
        }
      }
    }
    return r;
  }
  if (type == "function_call") {
    output_function_call_item fc;
    fc.id = yy_string(item, "id");
    fc.call_id = yy_string(item, "call_id", fc.id);
    fc.name = yy_string(item, "name");
    fc.arguments = yy_string(item, "arguments", "{}");
    if (fc.arguments.empty()) {
      fc.arguments = "{}";
    }
    fc.status = yy_string(item, "status");
    return fc;
  }
  return output_raw_item{
      .type = std::string{type},
      .id = yy_string(item, "id"),
      .status = yy_string(item, "status"),
      .payload = yyjson_to_nlohmann(item),
  };
}

response parse_native_response_obj(yyjson_val* root, std::string_view request_id,
                                   bool capture_raw) {
  response out;
  out.id = yy_string(root, "id");
  out.model = yy_string(root, "model");
  out.status = yy_string(root, "status");
  out.created_at = yy_int(root, "created_at", 0);
  out.request_id = std::string{request_id};

  if (yyjson_val* inc = yy_obj(root, "incomplete_details")) {
    out.incomplete_reason = yy_string(inc, "reason");
  }
  if (yyjson_val* err_val = yyjson_obj_get(root, "error");
      err_val != nullptr && !yyjson_is_null(err_val)) {
    out.error_obj = yyjson_to_nlohmann(err_val);
  }
  if (yyjson_val* u = yy_obj(root, "usage")) {
    out.usage = parse_native_usage(u);
  }

  if (yyjson_val* oarr = yy_arr(root, "output")) {
    yyjson_val* item = nullptr;
    yyjson_arr_iter iter = yyjson_arr_iter_with(oarr);
    while ((item = yyjson_arr_iter_next(&iter)) != nullptr) {
      auto parsed_item = parse_output_item_yy(item);
      if (auto const* m = std::get_if<output_message_item>(&parsed_item)) {
        for (auto const& cp : m->content) {
          if (auto const* ot = std::get_if<output_text>(&cp)) {
            out.output_text += ot->text;
          }
        }
      }
      out.output.push_back(std::move(parsed_item));
    }
  }
  if (out.output_text.empty()) {
    out.output_text = yy_string(root, "output_text");
  }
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
    return std::unexpected(error{error_kind::decode, "Responses payload must be a JSON object"});
  }
  if (yyjson_val* err_val = yyjson_obj_get(doc->root, "error");
      err_val != nullptr && !yyjson_is_null(err_val)) {
    return std::unexpected(
        vendor_error_from_yyjson(err_val, "OpenAI Responses error", 200, request_id));
  }
  if (yy_str(doc->root, "status") == "failed") {
    return std::unexpected(
        error{error_kind::server, "OpenAI Responses failed", 200, {}, {}, std::string{request_id}});
  }
  return parse_native_response_obj(doc->root, request_id, capture_raw);
}

llm::response native_response_to_unified(response const& r) {
  llm::response out;
  out.protocol = protocol_kind::openai_responses;
  out.id = r.id;
  out.model = r.model;
  out.request_id = r.request_id;
  out.usage = native_usage_to_unified(r.usage);
  out.raw_response = r.raw;
  out.message.role = role::assistant;

  if (r.status == "incomplete") {
    out.native_finish_reason = r.incomplete_reason.empty() ? "incomplete" : r.incomplete_reason;
    out.finish_reason = parse_stop_reason(out.native_finish_reason);
    if (out.finish_reason == stop_reason::other) {
      out.finish_reason = stop_reason::length;
    }
  } else {
    out.native_finish_reason = r.status.empty() ? "completed" : r.status;
    out.finish_reason = parse_stop_reason(out.native_finish_reason);
  }

  for (auto const& item : r.output) {
    match(
        item,
        [&](output_message_item const& m) {
          for (auto const& cp : m.content) {
            if (auto const* ot = std::get_if<output_text>(&cp)) {
              out.message.parts.push_back(text_part{ot->text});
            } else if (auto const* rf = std::get_if<refusal_content>(&cp)) {
              out.message.parts.push_back(refusal_part{rf->refusal});
              if (out.finish_reason == stop_reason::stop) {
                out.finish_reason = stop_reason::refusal;
              }
            }
          }
        },
        [&](output_reasoning_item const& ri) {
          std::string joined;
          for (auto const& s : ri.summary) {
            if (!joined.empty()) {
              joined.push_back('\n');
            }
            joined += s;
          }
          out.message.parts.push_back(reasoning_part{
              .text = std::move(joined),
              .encrypted_content = ri.encrypted_content,
              .id = ri.id,
          });
        },
        [&](output_function_call_item const& fc) {
          out.message.parts.push_back(tool_call_part{
              .id = fc.call_id.empty() ? fc.id : fc.call_id,
              .name = fc.name,
              .arguments_json = fc.arguments.empty() ? "{}" : fc.arguments,
          });
        },
        [&](output_raw_item const& raw) {
          out.message.parts.push_back(
              raw_part{protocol_kind::openai_responses, raw.type, raw.payload});
        });
  }

  if (out.message.parts.empty() && !r.output_text.empty()) {
    out.message.parts.push_back(text_part{r.output_text});
  }
  out.finish_reason = with_tool_calls(out.finish_reason, out.has_tool_calls());
  return out;
}

result<input_content> unified_user_part_to_native(content_part const& p) {
  return match(
      p, [](text_part const& t) -> result<input_content> { return input_text{t.text}; },
      [](image_part const& i) -> result<input_content> {
        input_image out;
        out.detail = i.detail;
        if (auto const* fid = std::get_if<image_part::file_id_source>(&i.source)) {
          out.file_id = fid->file_id;
        } else {
          out.url = image_data_uri(i);
        }
        return out;
      },
      [](audio_part const&) -> result<input_content> {
        return std::unexpected(error{error_kind::unsupported_feature,
                                     "OpenAI Responses API does not support input_audio"});
      },
      [](document_part const& d) -> result<input_content> {
        input_file f;
        f.filename = d.filename;
        if (auto const* fid = std::get_if<document_part::file_id_source>(&d.source)) {
          f.file_id = fid->file_id;
        } else if (auto const* u = std::get_if<document_part::url_source>(&d.source)) {
          f.file_url = u->url;
        } else if (auto const* b = std::get_if<document_part::base64_source>(&d.source)) {
          f.file_data = make_data_uri(b->media_type, b->data);
        }
        return f;
      },
      [](reasoning_part const& r) -> result<input_content> { return input_text{r.text}; },
      [](tool_call_part const&) -> result<input_content> {
        return std::unexpected(
            error{error_kind::invalid_request, "tool_call_part invalid in user message"});
      },
      [](tool_result_part const&) -> result<input_content> {
        return std::unexpected(
            error{error_kind::invalid_request, "tool_result_part must use role::tool"});
      },
      [](refusal_part const& r) -> result<input_content> { return refusal_content{r.refusal}; },
      [](raw_part const& r) -> result<input_content> {
        return input_text{dump_json_yy(r.payload)};
      });
}

function_call_output_item unified_tool_result_to_native(tool_result_part const& tr) {
  function_call_output_item out;
  out.call_id = tr.call_id;
  if (tr.content.empty()) {
    out.output = std::string{};
  } else if (tr.content.size() == 1U && std::holds_alternative<text_part>(tr.content[0])) {
    out.output = std::get<text_part>(tr.content[0]).text;
  } else if (tr.content.size() == 1U && std::holds_alternative<json>(tr.content[0])) {
    out.output = dump_json_yy(std::get<json>(tr.content[0]));
  } else {
    std::vector<input_content> parts;
    for (auto const& item : tr.content) {
      if (auto const* t = std::get_if<text_part>(&item)) {
        parts.push_back(input_text{t->text});
      } else if (auto const* i = std::get_if<image_part>(&item)) {
        input_image im;
        im.detail = i->detail;
        if (auto const* fid = std::get_if<image_part::file_id_source>(&i->source)) {
          im.file_id = fid->file_id;
        } else {
          im.url = image_data_uri(*i);
        }
        parts.push_back(std::move(im));
      } else if (auto const* j = std::get_if<json>(&item)) {
        parts.push_back(input_text{dump_json_yy(*j)});
      }
    }
    out.output = std::move(parts);
  }
  return out;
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

  std::string instructions = req.system.resolve().value_or("");
  std::vector<input_item> items;

  for (auto const& m : req.messages) {
    if (m.role == role::system) {
      auto t = content_text(m.parts);
      if (!t.empty()) {
        if (!instructions.empty()) {
          instructions += "\n\n";
        }
        instructions += t;
      }
      continue;
    }

    if (m.role == role::tool) {
      for (auto const& p : m.parts) {
        if (auto const* tr = std::get_if<tool_result_part>(&p)) {
          items.push_back(unified_tool_result_to_native(*tr));
        }
      }
      continue;
    }

    if (m.role == role::assistant) {
      // Preserve exact item ordering (reasoning -> message -> function_call)!
      std::vector<input_content> pending_msg;
      auto flush_msg = [&]() {
        if (!pending_msg.empty()) {
          items.push_back(message_item{.role = role::assistant, .content = std::move(pending_msg)});
          pending_msg.clear();
        }
      };

      for (auto const& p : m.parts) {
        if (auto const* t = std::get_if<text_part>(&p)) {
          pending_msg.push_back(output_text{.text = t->text});
        } else if (auto const* rf = std::get_if<refusal_part>(&p)) {
          pending_msg.push_back(refusal_content{.refusal = rf->refusal});
        } else if (auto const* r = std::get_if<reasoning_part>(&p)) {
          if (!r->id.empty() || !r->encrypted_content.empty()) {
            flush_msg();
            reasoning_item ri;
            ri.id = r->id;
            ri.encrypted_content = r->encrypted_content;
            if (!r->text.empty()) {
              ri.summary.push_back(r->text);
            }
            items.push_back(std::move(ri));
          }
        } else if (auto const* tc = std::get_if<tool_call_part>(&p)) {
          flush_msg();
          items.push_back(function_call_item{
              .call_id = tc->id,
              .name = tc->name,
              .arguments = tc->arguments_json.empty() ? "{}" : tc->arguments_json,
          });
        } else if (auto const* raw = std::get_if<raw_part>(&p)) {
          flush_msg();
          items.push_back(raw_item{.type = raw->type, .payload = raw->payload});
        }
      }
      flush_msg();
      continue;
    }

    // user or developer
    message_item mi;
    mi.role = m.role;
    for (auto const& p : m.parts) {
      if (auto const* tr = std::get_if<tool_result_part>(&p)) {
        if (!mi.content.empty()) {
          items.push_back(std::move(mi));
          mi = message_item{.role = m.role};
        }
        items.push_back(unified_tool_result_to_native(*tr));
        continue;
      }
      auto converted = unified_user_part_to_native(p);
      if (!converted) {
        return std::unexpected(converted.error());
      }
      mi.content.push_back(std::move(*converted));
    }
    if (!mi.content.empty()) {
      items.push_back(std::move(mi));
    }
  }

  if (!instructions.empty()) {
    out.instructions = std::move(instructions);
  }
  out.input = std::move(items);

  return out;
}

struct responses_stream_aggregator {
  struct call_acc {
    std::size_t output_index = 0;
    std::string item_id;
    std::string call_id;
    std::string name;
    std::string arguments;
  };

  bool accept_done_sentinel = true;
  bool capture_raw = false;
  bool saw_any_event = false;
  bool saw_completion = false;
  std::string id;
  std::string model;
  std::string text_acc;
  std::string refusal_acc;
  std::string reasoning_acc;
  std::vector<output_reasoning_item> reasoning_items;
  std::map<std::size_t, call_acc> calls_by_index;
  std::map<std::string, std::size_t> index_by_item_id;
  usage_info usage;
  std::optional<response> completed_response;
  std::vector<json> raw_events;

  responses_stream_aggregator(bool accept_done, bool capture)
      : accept_done_sentinel(accept_done), capture_raw(capture) {}

  call_acc& get_call(std::size_t out_idx, std::string const& item_id) {
    if (!item_id.empty()) {
      if (auto it = index_by_item_id.find(item_id); it != index_by_item_id.end()) {
        return calls_by_index[it->second];
      }
      index_by_item_id[item_id] = out_idx;
    }
    auto& acc = calls_by_index[out_idx];
    acc.output_index = out_idx;
    if (!item_id.empty() && acc.item_id.empty()) {
      acc.item_id = item_id;
    }
    return acc;
  }

  // `partial` aggregates whatever arrived so far instead of insisting on a complete stream.
  result<response> build_final(std::string_view request_id, bool partial = false) const {
    if (!partial && (!saw_any_event || !saw_completion)) {
      return std::unexpected(
          error{error_kind::protocol, "OpenAI Responses SSE stream ended before completion"});
    }
    if (completed_response) {
      response out = *completed_response;  // build_final() is const: a copy
      out.request_id = std::string{request_id};
      if (capture_raw && !raw_events.empty()) {
        out.raw = raw_events;
      }
      return out;
    }

    response out;
    out.id = id;
    out.model = model;
    out.status = "completed";
    out.request_id = std::string{request_id};
    out.usage = usage;
    out.output_text = text_acc;

    if (!reasoning_items.empty()) {
      for (auto const& ri : reasoning_items) {
        out.output.push_back(ri);
      }
    } else if (!reasoning_acc.empty()) {
      output_reasoning_item ri;
      ri.summary.push_back(reasoning_acc);
      out.output.push_back(std::move(ri));
    }

    if (!text_acc.empty() || !refusal_acc.empty()) {
      output_message_item m;
      m.id = id.empty() ? "msg_0" : (id + "_msg");
      m.status = "completed";
      m.role = role::assistant;
      if (!text_acc.empty()) {
        m.content.push_back(output_text{.text = text_acc});
      }
      if (!refusal_acc.empty()) {
        m.content.push_back(refusal_content{.refusal = refusal_acc});
      }
      out.output.push_back(std::move(m));
    }

    for (auto const& [_, c] : calls_by_index) {
      if (!c.call_id.empty() || !c.name.empty() || !c.item_id.empty()) {
        out.output.push_back(output_function_call_item{
            .id = c.item_id,
            .call_id = c.call_id.empty() ? c.item_id : c.call_id,
            .name = c.name,
            .arguments = c.arguments.empty() ? "{}" : c.arguments,
            .status = "completed",
        });
      }
    }

    if (capture_raw && !raw_events.empty()) {
      out.raw = raw_events;
    }
    return out;
  }
};

// Parses one SSE event into a Responses event and folds it into the aggregator. This is the one
// parsing and aggregation path behind both the native and the unified stream decoder.
class responses_stream_core {
 public:
  responses_stream_core(bool accept_done, bool capture_raw) : agg_(accept_done, capture_raw) {}

  // A missing optional is the "[DONE]" sentinel that some gateways append.
  result<std::optional<event>> on_event(std::string_view event_name, std::string_view data) {
    if (data == "[DONE]") {
      if (agg_.accept_done_sentinel) {
        agg_.saw_completion = true;
      }
      return std::nullopt;
    }

    auto doc = read_yyjson(data);
    if (!doc) {
      return std::unexpected(doc.error());
    }
    if (!yyjson_is_obj(doc->root)) {
      return std::unexpected(error{error_kind::decode, "Responses SSE event must be JSON object"});
    }

    std::string_view name = event_name;
    if (name.empty() || name == "message") {
      name = yy_str(doc->root, "type", "message");
    }
    last_event_type_.assign(name);

    if (agg_.capture_raw) {
      agg_.raw_events.push_back(yyjson_to_nlohmann(doc->root));
    }

    if (name == "error" || name == "response.failed") {
      yyjson_val* e = yyjson_obj_get(doc->root, "error");
      if ((e == nullptr || yyjson_is_null(e)) && yy_obj(doc->root, "response") != nullptr) {
        e = yyjson_obj_get(yy_obj(doc->root, "response"), "error");
      }
      return std::unexpected(vendor_error_from_yyjson(e != nullptr ? e : doc->root,
                                                      "OpenAI Responses stream failed", 200));
    }

    agg_.saw_any_event = true;
    auto ev = [](auto&& e) { return std::optional<event>(event(std::forward<decltype(e)>(e))); };
    auto index_of = [&](char const* key) {
      return static_cast<std::size_t>(std::max<std::int64_t>(0, yy_int(doc->root, key, 0)));
    };
    auto output_index = [&] { return index_of("output_index"); };
    auto content_index = [&] { return index_of("content_index"); };

    if (name == "response.created" || name == "response.in_progress") {
      yyjson_val* r = yy_obj(doc->root, "response");
      auto rid = yy_string(r != nullptr ? r : doc->root, "id");
      auto mod = yy_string(r != nullptr ? r : doc->root, "model");
      if (!rid.empty()) {
        agg_.id = rid;
      }
      if (!mod.empty()) {
        agg_.model = mod;
      }
      if (name == "response.created") {
        return ev(events::response_created{std::move(rid), std::move(mod)});
      }
      return ev(events::response_in_progress{std::move(rid), std::move(mod)});
    }

    if (name == "response.output_item.added") {
      auto oidx = output_index();
      auto item = parse_output_item_yy(yy_obj(doc->root, "item"));
      if (auto const* fc = std::get_if<output_function_call_item>(&item)) {
        auto& acc = agg_.get_call(oidx, fc->id);
        acc.call_id = fc->call_id.empty() ? fc->id : fc->call_id;
        acc.name = fc->name;
      }
      return ev(events::output_item_added{oidx, std::move(item)});
    }

    if (name == "response.output_item.done") {
      auto oidx = output_index();
      auto item = parse_output_item_yy(yy_obj(doc->root, "item"));
      if (auto const* fc = std::get_if<output_function_call_item>(&item)) {
        auto& acc = agg_.get_call(oidx, fc->id);
        acc.call_id = fc->call_id.empty() ? fc->id : fc->call_id;
        acc.name = fc->name;
        if (!fc->arguments.empty()) {
          acc.arguments = fc->arguments;
        }
      } else if (auto const* ri = std::get_if<output_reasoning_item>(&item)) {
        agg_.reasoning_items.push_back(*ri);
      }
      return ev(events::output_item_done{oidx, std::move(item)});
    }

    if (name == "response.content_part.added" || name == "response.content_part.done") {
      auto oidx = output_index();
      auto cidx = content_index();
      auto part = parse_content_part_yy(yy_obj(doc->root, "part"));
      if (name == "response.content_part.added") {
        return ev(events::content_part_added{oidx, cidx, std::move(part)});
      }
      return ev(events::content_part_done{oidx, cidx, std::move(part)});
    }

    if (name == "response.output_text.delta") {
      auto d = yy_string(doc->root, "delta");
      agg_.text_acc += d;
      return ev(events::output_text_delta{output_index(), content_index(), std::move(d)});
    }

    if (name == "response.output_text.done") {
      return ev(
          events::output_text_done{output_index(), content_index(), yy_string(doc->root, "text")});
    }

    if (name == "response.refusal.delta") {
      auto d = yy_string(doc->root, "delta");
      agg_.refusal_acc += d;
      return ev(events::refusal_delta{output_index(), content_index(), std::move(d)});
    }

    if (name == "response.reasoning_summary_text.delta") {
      auto d = yy_string(doc->root, "delta");
      agg_.reasoning_acc += d;
      return ev(events::reasoning_summary_text_delta{output_index(), index_of("summary_index"),
                                                     std::move(d)});
    }

    if (name == "response.reasoning_text.delta") {
      auto d = yy_string(doc->root, "delta");
      agg_.reasoning_acc += d;
      return ev(events::reasoning_text_delta{output_index(), content_index(), std::move(d)});
    }

    if (name == "response.function_call_arguments.delta") {
      auto oidx = output_index();
      auto item_id = yy_string(doc->root, "item_id");
      auto d = yy_string(doc->root, "delta");
      auto& acc = agg_.get_call(oidx, item_id);
      if (auto cid = yy_opt_str(doc->root, "call_id"); cid && !cid->empty()) {
        acc.call_id = *cid;
      }
      if (auto nm = yy_opt_str(doc->root, "name"); nm && !nm->empty()) {
        acc.name = *nm;
      }
      acc.arguments += d;
      return ev(events::function_call_arguments_delta{oidx, acc.item_id, acc.call_id, acc.name,
                                                      std::move(d)});
    }

    if (name == "response.function_call_arguments.done") {
      auto oidx = output_index();
      auto item_id = yy_string(doc->root, "item_id");
      auto args = yy_string(doc->root, "arguments");
      auto& acc = agg_.get_call(oidx, item_id);
      if (!args.empty()) {
        acc.arguments = args;
      }
      return ev(events::function_call_arguments_done{oidx, acc.item_id, acc.call_id, acc.name,
                                                     acc.arguments});
    }

    if (name == "response.completed" || name == "response.incomplete") {
      agg_.saw_completion = true;
      yyjson_val* r = yy_obj(doc->root, "response");
      response parsed = parse_native_response_obj(r != nullptr ? r : doc->root, {}, false);
      agg_.completed_response = parsed;
      if (name == "response.completed") {
        return ev(events::response_completed{std::move(parsed)});
      }
      return ev(events::response_incomplete{std::move(parsed)});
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

  const responses_stream_aggregator& state() const noexcept { return agg_; }

  // Event type of the frame most recently handed to on_event().
  std::string_view last_event_type() const noexcept { return last_event_type_; }

 private:
  responses_stream_aggregator agg_;
  std::string last_event_type_;
};

using native_responses_stream_decoder = core_stream_decoder<event, response, responses_stream_core>;

// The Unified view of the same state machine. `part_index` of every event is the Responses
// output_index, so text, reasoning and tool calls share one index space; `choice_index` is always 0
// because a Responses stream has a single candidate. Events without a Unified counterpart are
// forwarded verbatim as vendor_event.
class unified_responses_stream_decoder final : public stream_decoder {
 public:
  unified_responses_stream_decoder(bool accept_done, bool capture_raw)
      : core_(accept_done, capture_raw) {}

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
        std::move(ev), [&](events::response_created&&) { return start(emit); },
        [&](events::response_in_progress&&) { return start(emit); },
        [&](events::output_item_added&& e) -> task<bool> {
          if (std::holds_alternative<output_function_call_item>(e.item)) {
            return start_call(e.output_index, emit);
          }
          if (std::holds_alternative<output_reasoning_item>(e.item)) {
            return ready<bool>(true);
          }
          return vendor(data, emit);
        },
        [&](events::output_item_done&& e) -> task<bool> {
          if (std::holds_alternative<output_function_call_item>(e.item)) {
            return done_call(e.output_index, emit);
          }
          if (std::holds_alternative<output_reasoning_item>(e.item)) {
            return ready<bool>(true);
          }
          return vendor(data, emit);
        },
        [&](events::output_text_delta&& e) {
          return emit(stream_events::text_delta{0U, e.output_index, std::move(e.delta)});
        },
        [&](events::refusal_delta&& e) {
          return emit(stream_events::refusal_delta{0U, e.output_index, std::move(e.delta)});
        },
        [&](events::reasoning_summary_text_delta&& e) {
          return emit(stream_events::reasoning_delta{0U, e.output_index, std::move(e.delta), {}});
        },
        [&](events::reasoning_text_delta&& e) {
          return emit(stream_events::reasoning_delta{0U, e.output_index, std::move(e.delta), {}});
        },
        [&](events::function_call_arguments_delta&& e) {
          return on_arguments_delta(e.output_index, std::move(e.delta), emit);
        },
        [&](events::function_call_arguments_done&& e) { return done_call(e.output_index, emit); },
        [&](events::response_completed&& e) { return on_completed(std::move(e.final), emit); },
        [&](events::response_incomplete&& e) { return on_completed(std::move(e.final), emit); },
        [&](events::raw_event&& e) {
          return emit(stream_events::vendor_event{std::move(e.type), std::move(e.payload)});
        },
        [&](auto&&) { return vendor(data, emit); });
  }

  task<bool> start(event_emitter& emit) {
    if (started_) {
      co_return true;
    }
    started_ = true;
    auto const& agg = core_.state();
    co_return co_await emit(stream_events::message_start{agg.id, agg.model});
  }

  task<bool> vendor(std::string_view data, event_emitter& emit) {
    co_return co_await emit(stream_events::vendor_event{
        std::string{core_.last_event_type()}, parse_json_yy(data).value_or(json(nullptr))});
  }

  task<bool> start_call(std::size_t idx, event_emitter& emit) {
    if (!started_calls_.contains(idx)) {
      started_calls_.insert(idx);
      auto const& acc = core_.state().calls_by_index.at(idx);
      if (!co_await emit(stream_events::tool_call_start{
              0U, idx, acc.call_id.empty() ? acc.item_id : acc.call_id, acc.name, {}})) {
        co_return false;
      }
    }
    co_return true;
  }

  task<bool> done_call(std::size_t idx, event_emitter& emit) {
    if (!co_await start_call(idx, emit)) {
      co_return false;
    }
    if (done_calls_.contains(idx)) {
      co_return true;
    }
    done_calls_.insert(idx);
    co_return co_await emit(
        stream_events::tool_call_done{0U, idx, make_call(core_.state().calls_by_index.at(idx))});
  }

  task<bool> on_arguments_delta(std::size_t idx, std::string delta, event_emitter& emit) {
    if (!co_await start_call(idx, emit)) {
      co_return false;
    }
    auto const& acc = core_.state().calls_by_index.at(idx);
    co_return co_await emit(stream_events::tool_call_delta{
        0U, idx, acc.call_id.empty() ? acc.item_id : acc.call_id, std::move(delta)});
  }

  // A stream may end without the per-call ".done" events: whatever was announced gets completed.
  task<bool> flush_calls(event_emitter& emit) {
    for (auto const& [idx, acc] : core_.state().calls_by_index) {
      if (started_calls_.contains(idx) && !done_calls_.contains(idx)) {
        if (!co_await done_call(idx, emit)) {
          co_return false;
        }
      }
    }
    co_return true;
  }

  task<bool> on_completed(response&& final, event_emitter& emit) {
    if (!co_await flush_calls(emit)) {
      co_return false;
    }
    auto unified = native_response_to_unified(final);
    if (unified.usage.total_tokens > 0 || unified.usage.input_tokens > 0 ||
        unified.usage.output_tokens > 0) {
      if (!co_await emit(stream_events::usage_update{unified.usage})) {
        co_return false;
      }
    }
    co_return co_await emit(
        stream_events::message_finish{0U, unified.finish_reason, unified.native_finish_reason});
  }

  static tool_call_part make_call(const responses_stream_aggregator::call_acc& acc) {
    return tool_call_part{.id = acc.call_id.empty() ? acc.item_id : acc.call_id,
                          .name = acc.name,
                          .arguments_json = acc.arguments.empty() ? "{}" : acc.arguments};
  }

  responses_stream_core core_;
  bool started_ = false;
  std::set<std::size_t> started_calls_;
  std::set<std::size_t> done_calls_;
};

class responses_adapter final : public protocol_adapter {
 public:
  protocol_kind kind() const noexcept override { return protocol_kind::openai_responses; }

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

  std::unique_ptr<stream_decoder> make_stream_decoder(endpoint const& ep,
                                                      bool capture_raw) const override {
    return std::make_unique<unified_responses_stream_decoder>(
        ep.dialect.responses_accept_done_sentinel, capture_raw);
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
      .proto = protocol_kind::openai_responses,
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

task<result<responses_stream>> client_view::create_stream(request req) const {
  auto effective = resolve_view_request(*core_, endpoint_, defaults_, req);
  auto wire = encode_native_request(effective, endpoint_, true);
  if (!wire) {
    co_return std::unexpected(wire.error());
  }
  bool accept_done = endpoint_.dialect.responses_accept_done_sentinel;
  bool capture_raw_stream = effective.capture_raw.resolve().value_or(false);
  bool capture_raw_fallback = effective.capture_raw.resolve().value_or(true);
  execution_params params{
      .ep = endpoint_,
      .proto = protocol_kind::openai_responses,
      .model = effective.model.resolve().value_or(""),
      .extra_headers = std::move(effective.extra_headers),
      .timeout = effective.timeout.resolve(),
      .retry = effective.retry.resolve(),
  };
  co_return co_await core_->execute_stream_custom<event, response>(
      std::move(params), std::move(*wire),
      [accept_done,
       capture_raw_stream]() -> std::unique_ptr<typed_stream_decoder<event, response>> {
        return std::make_unique<native_responses_stream_decoder>(accept_done, capture_raw_stream);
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

}  // namespace llm::proto::openai_responses

namespace llm::detail {
std::shared_ptr<protocol_adapter> make_openai_responses_adapter() {
  return std::make_shared<proto::openai_responses::responses_adapter>();
}
}  // namespace llm::detail
