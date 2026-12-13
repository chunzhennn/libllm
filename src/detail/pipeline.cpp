#include "detail/pipeline.hpp"

#include "detail/defaults_merge.hpp"
#include "detail/protocol_common.hpp"
#include "detail/url.hpp"

#include <boost/asio/as_tuple.hpp>
#include <boost/asio/steady_timer.hpp>
#include <boost/asio/this_coro.hpp>
#include <boost/asio/use_awaitable.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <span>

namespace llm::detail {

std::string extract_request_id(http_response_head const& head) {
  for (auto const* name : {"x-request-id", "request-id", "cf-ray"}) {
    auto v = head.header(name);
    if (!v.empty()) {
      return std::string{v};
    }
  }
  return {};
}

std::string redacted_observe_url(std::string const& url, endpoint const& ep) {
  if (auto const* q = std::get_if<auth::query_param>(&ep.auth)) {
    std::string key = q->name;
    return redact_url(url, std::span<const std::string>{&key, 1U});
  }
  return redact_url(url);
}

std::chrono::milliseconds backoff_delay(retry_policy const& rp, error const& err, int attempt) {
  if (err.retry_after.has_value() && err.retry_after->count() > 0) {
    return std::min(*err.retry_after, rp.max_retry_after);
  }
  double cur = static_cast<double>(std::max<std::int64_t>(0, rp.initial_delay.count()));
  double cap = static_cast<double>(std::max<std::int64_t>(0, rp.max_delay.count()));
  double mult = rp.backoff_multiplier > 0.0 ? rp.backoff_multiplier : 1.0;
  for (int i = 0; i < attempt && cur < cap; ++i) {
    cur = std::min(cap, cur * mult);
  }
  auto base_ms = static_cast<std::int64_t>(std::min(cur, cap));
  if (rp.jitter && base_ms > 0) {
    thread_local std::mt19937 rng{std::random_device{}()};
    std::uniform_int_distribution<std::int64_t> dist(base_ms / 2, base_ms);
    return std::chrono::milliseconds{dist(rng)};
  }
  return std::chrono::milliseconds{base_ms};
}

task<bool> wait_delay(std::chrono::milliseconds delay) {
  auto cs = co_await boost::asio::this_coro::cancellation_state;
  if (cs.cancelled() != boost::asio::cancellation_type::none) {
    co_return false;
  }

  boost::asio::steady_timer timer(co_await boost::asio::this_coro::executor);
  timer.expires_after(delay);
  auto [ec] = co_await timer.async_wait(boost::asio::as_tuple(boost::asio::use_awaitable));
  if (ec == boost::asio::error::operation_aborted ||
      cs.cancelled() != boost::asio::cancellation_type::none) {
    co_return false;
  }
  co_return true;
}

task<result<http_request>> prepare_http_request(
    endpoint const& ep, encoded_wire_request const& wire,
    std::vector<http_header> const& extra_headers,
    std::optional<timeout_policy> const& timeout_override, client_options const& opts,
    bool stream) {
  auto parsed_base = parse_url(ep.base_url);
  if (!parsed_base) {
    co_return std::unexpected(parsed_base.error());
  }

  std::vector<http_header> headers;
  if (!opts.user_agent.empty()) {
    headers.push_back({"User-Agent", opts.user_agent});
  }
  headers = merge_headers(headers, ep.default_headers);
  headers = merge_headers(headers, extra_headers);
  headers = merge_headers(headers, wire.headers);

  if (auto const* b = std::get_if<auth::bearer>(&ep.auth)) {
    if (b->token.empty()) {
      co_return std::unexpected(error{error_kind::invalid_config, "empty bearer token"});
    }
    headers =
        merge_headers(headers, std::vector<http_header>{{"Authorization", "Bearer " + b->token}});
  } else if (auto const* h = std::get_if<auth::header>(&ep.auth)) {
    if (h->name.empty() || h->value.empty()) {
      co_return std::unexpected(error{error_kind::invalid_config, "empty auth header"});
    }
    headers = merge_headers(headers, std::vector<http_header>{{h->name, h->value}});
  } else if (auto const* d = std::get_if<auth::dynamic>(&ep.auth)) {
    if (!d->provider || !*d->provider) {
      co_return std::unexpected(
          error{error_kind::invalid_config, "dynamic auth provider is empty"});
    }
    auto got = co_await (*d->provider)();
    if (!got) {
      co_return std::unexpected(got.error());
    }
    if (got->name.empty() || got->value.empty()) {
      co_return std::unexpected(
          error{error_kind::invalid_config, "dynamic auth returned empty header"});
    }
    headers = merge_headers(headers, std::vector<http_header>{{got->name, got->value}});
  }

  for (auto const& h : headers) {
    if (!is_valid_header_name(h.name) || !is_valid_header_value(h.value)) {
      co_return std::unexpected(error{error_kind::invalid_request, "invalid HTTP header"});
    }
  }

  std::vector<http_query_param> query = ep.default_query;
  query.insert(query.end(), wire.query.begin(), wire.query.end());
  if (auto const* q = std::get_if<auth::query_param>(&ep.auth)) {
    if (q->name.empty() || q->value.empty()) {
      co_return std::unexpected(error{error_kind::invalid_config, "empty query auth value"});
    }
    query.push_back({q->name, q->value});
  }

  http_request out;
  out.method = wire.method;
  out.url = build_url(*parsed_base, wire.path, query);
  out.headers = std::move(headers);
  out.body = wire.body;
  out.timeouts = timeout_override.value_or(opts.timeouts);
  out.max_response_bytes = opts.max_response_bytes;
  out.expect_stream = stream;
  out.accept_gzip = opts.accept_gzip;
  co_return out;
}

client_core::client_core(endpoint ep, client_options opts)
    : options(std::move(opts)),
      defaults(std::make_shared<const request_defaults>(options.defaults)),
      default_endpoint(std::move(ep)),
      transport(options.transport
                    ? options.transport
                    : make_beast_transport(options.pool, options.tls, options.proxy)) {
  adapters[protocol_kind::openai_chat] = make_openai_chat_adapter();
  adapters[protocol_kind::openai_responses] = make_openai_responses_adapter();
  adapters[protocol_kind::anthropic] = make_anthropic_adapter();
  adapters[protocol_kind::gemini] = make_gemini_adapter();
}

std::shared_ptr<protocol_adapter> client_core::adapter(protocol_kind kind) const {
  std::shared_lock lock(adapters_mutex);
  auto it = adapters.find(kind);
  return it == adapters.end() ? nullptr : it->second;
}

namespace {

struct prepared_unified_call {
  std::shared_ptr<protocol_adapter> ad;
  encoded_wire_request wire;
  execution_params params;
  param<bool> capture_raw;
};

result<prepared_unified_call> prepare_unified_call(client_core const& core, endpoint ep,
                                                   protocol_kind proto,
                                                   request_defaults const& client_defaults,
                                                   request_defaults const& model_defaults,
                                                   generate_request const& req, bool stream) {
  auto effective = merge_request(client_defaults, model_defaults, req);
  if (auto v = validate_req(effective, ep); !v) {
    return std::unexpected(v.error());
  }
  auto ad = core.adapter(proto);
  if (!ad) {
    return std::unexpected(
        error{error_kind::unsupported_feature, "protocol adapter not registered"});
  }
  auto wire = ad->encode_request(effective, ep, stream);
  if (!wire) {
    return std::unexpected(wire.error());
  }
  execution_params params{
      .ep = std::move(ep),
      .proto = proto,
      .model = effective.model.resolve().value_or(""),
      .extra_headers = std::move(effective.extra_headers),
      .timeout = effective.timeout.resolve(),
      .retry = effective.retry.resolve(),
  };
  return prepared_unified_call{
      .ad = std::move(ad),
      .wire = std::move(*wire),
      .params = std::move(params),
      .capture_raw = effective.options.capture_raw_response,
  };
}

}  // namespace

task<result<response>> client_core::generate(endpoint ep, protocol_kind proto,
                                             request_defaults const& client_defaults,
                                             request_defaults const& model_defaults,
                                             generate_request req) const {
  auto prep = prepare_unified_call(*this, std::move(ep), proto, client_defaults, model_defaults,
                                   req, false);
  if (!prep) {
    co_return std::unexpected(prep.error());
  }
  bool capture_raw = prep->capture_raw.resolve().value_or(true);
  auto ad = std::move(prep->ad);
  co_return co_await execute_unary_custom<response>(
      std::move(prep->params), std::move(prep->wire),
      [ad, capture_raw](std::string_view body, std::string_view rid) {
        return ad->decode_response(body, rid, capture_raw);
      });
}

task<result<response_stream>> client_core::stream(endpoint ep, protocol_kind proto,
                                                  request_defaults const& client_defaults,
                                                  request_defaults const& model_defaults,
                                                  generate_request req) const {
  auto prep = prepare_unified_call(*this, std::move(ep), proto, client_defaults, model_defaults,
                                   req, true);
  if (!prep) {
    co_return std::unexpected(prep.error());
  }
  bool capture_raw_stream = prep->capture_raw.resolve().value_or(false);
  bool capture_raw_fallback = prep->capture_raw.resolve().value_or(true);
  endpoint ep_for_decoder = prep->params.ep;
  auto ad = std::move(prep->ad);
  co_return co_await execute_stream_custom<stream_event, response>(
      std::move(prep->params), std::move(prep->wire),
      [ad, ep_for_decoder = std::move(ep_for_decoder), capture_raw_stream]() {
        return ad->make_stream_decoder(ep_for_decoder, capture_raw_stream);
      },
      [ad, capture_raw_fallback](std::string_view body, std::string_view rid) {
        return ad->decode_response(body, rid, capture_raw_fallback);
      });
}

}  // namespace llm::detail
