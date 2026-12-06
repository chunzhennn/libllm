#pragma once

#include <llm/client.hpp>

#include "detail/http_error.hpp"
#include "detail/protocol_factory.hpp"
#include "detail/sse_parser.hpp"

#include <boost/asio/bind_cancellation_slot.hpp>
#include <boost/asio/co_spawn.hpp>
#include <boost/asio/detached.hpp>
#include <boost/asio/this_coro.hpp>

#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llm::detail {

struct execution_params {
  endpoint ep;
  protocol_kind proto = protocol_kind::openai_chat;
  std::string model;
  std::vector<http_header> extra_headers;
  std::optional<timeout_policy> timeout;
  std::optional<retry_policy> retry;
};

[[nodiscard]] task<result<http_request>> prepare_http_request(
    endpoint const& ep, encoded_wire_request const& wire,
    std::vector<http_header> const& extra_headers,
    std::optional<timeout_policy> const& timeout_override, client_options const& opts, bool stream);

[[nodiscard]] std::string redacted_observe_url(std::string const& url, endpoint const& ep);
[[nodiscard]] std::string extract_request_id(http_response_head const& head);
[[nodiscard]] std::chrono::milliseconds backoff_delay(retry_policy const& rp, error const& err,
                                                      int attempt);
[[nodiscard]] task<bool> wait_delay(std::chrono::milliseconds delay);

// timeout_policy::total is the budget of the whole request: every attempt, and the backoff in
// between, draws from the same allowance.
class overall_deadline {
 public:
  explicit overall_deadline(std::optional<std::chrono::milliseconds> total) : budget_(total) {}

  // Shrinks `tp.total` to what is left. Returns false when nothing is left.
  bool clamp(timeout_policy& tp) const {
    if (!budget_.has_value()) {
      return true;
    }
    auto left = remaining();
    if (left <= std::chrono::milliseconds::zero()) {
      return false;
    }
    tp.total = tp.total.has_value() ? std::min(*tp.total, left) : left;
    return true;
  }

  [[nodiscard]] bool covers(std::chrono::milliseconds d) const {
    return !budget_.has_value() || remaining() >= d;
  }

 private:
  [[nodiscard]] std::chrono::milliseconds remaining() const {
    return *budget_ - std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - started_);
  }

  std::chrono::steady_clock::time_point started_ = std::chrono::steady_clock::now();
  std::optional<std::chrono::milliseconds> budget_;
};

struct client_core : std::enable_shared_from_this<client_core> {
  client_options options;
  mutable std::mutex defaults_mutex;
  std::atomic<std::shared_ptr<const request_defaults>> defaults;
  endpoint default_endpoint;
  std::shared_ptr<http_transport> transport;
  std::map<protocol_kind, std::shared_ptr<protocol_adapter>> adapters;
  mutable std::shared_mutex adapters_mutex;

  client_core(endpoint ep, client_options opts);
  [[nodiscard]] std::shared_ptr<protocol_adapter> adapter(protocol_kind kind) const;

  [[nodiscard]] task<result<response>> generate(endpoint ep, protocol_kind proto,
                                                request_defaults const& client_defaults,
                                                request_defaults const& model_defaults,
                                                generate_request req) const;

  [[nodiscard]] task<result<response_stream>> stream(endpoint ep, protocol_kind proto,
                                                     request_defaults const& client_defaults,
                                                     request_defaults const& model_defaults,
                                                     generate_request req) const;

  template <class FinalResponse, class DecodeFn>
  [[nodiscard]] task<result<FinalResponse>> execute_unary_custom(execution_params params,
                                                                 encoded_wire_request wire,
                                                                 DecodeFn decode_fn) const {
    auto rp = params.retry.value_or(options.retry);
    overall_deadline deadline{params.timeout.value_or(options.timeouts).total};
    auto req_started = std::chrono::steady_clock::now();

    std::string initial_url_redacted;
    if (options.hooks) {
      auto preview = co_await prepare_http_request(params.ep, wire, params.extra_headers,
                                                   params.timeout, options, false);
      if (preview) {
        initial_url_redacted = redacted_observe_url(preview->url, params.ep);
      }
      options.hooks->on_request_start(
          observe_request_info{params.proto, params.model, initial_url_redacted, false, 0});
    }

    error last{error_kind::unknown, "request not attempted"};
    int last_status = 0;
    std::string last_rid;

    for (int attempt = 0; attempt <= rp.max_retries; ++attempt) {
      auto attempt_started = std::chrono::steady_clock::now();
      auto http_req = co_await prepare_http_request(params.ep, wire, params.extra_headers,
                                                    params.timeout, options, false);
      if (!http_req) {
        last = http_req.error();
        if (options.hooks) {
          auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - req_started);
          options.hooks->on_request_end(observe_response_info{
              params.proto, params.model, 0, {}, elapsed, std::nullopt, last});
        }
        co_return std::unexpected(last);
      }
      if (!deadline.clamp(http_req->timeouts)) {
        last = error{error_kind::timeout, "request total timeout exceeded"};
        break;
      }

      if (options.hooks) {
        options.hooks->on_attempt_start(
            observe_request_info{params.proto, params.model,
                                 redacted_observe_url(http_req->url, params.ep), false, attempt});
      }

      auto http_res = co_await transport->execute(std::move(*http_req));
      auto attempt_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - attempt_started);

      if (!http_res) {
        last = http_res.error();
        last_status = 0;
        last_rid.clear();
      } else {
        last_status = http_res->status();
        last_rid = extract_request_id(http_res->head);
        if (last_status < 200 || last_status >= 300) {
          last = http_error_from_response(http_res->head, http_res->body);
        } else {
          auto decoded = decode_fn(std::string_view{http_res->body}, std::string_view{last_rid});
          if (decoded) {
            if (options.hooks) {
              auto total_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - req_started);
              options.hooks->on_attempt_end(
                  observe_response_info{params.proto, params.model, last_status, last_rid,
                                        attempt_elapsed, attempt_elapsed, std::nullopt});
              options.hooks->on_request_end(
                  observe_response_info{params.proto, params.model, last_status, last_rid,
                                        total_elapsed, attempt_elapsed, std::nullopt});
            }
            co_return decoded;
          }
          last = decoded.error();
        }
      }

      if (options.hooks) {
        options.hooks->on_attempt_end(observe_response_info{params.proto, params.model, last_status,
                                                            last_rid, attempt_elapsed, std::nullopt,
                                                            last});
      }

      if (attempt >= rp.max_retries || !last.retryable()) {
        break;
      }
      auto delay = backoff_delay(rp, last, attempt);
      if (!deadline.covers(delay)) {
        last = error{error_kind::timeout, "request total timeout exceeded"};
        break;
      }
      if (!co_await wait_delay(delay)) {
        last = error{error_kind::cancelled, "cancelled during retry backoff"};
        break;
      }
    }

    if (options.hooks) {
      auto total_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - req_started);
      options.hooks->on_request_end(observe_response_info{
          params.proto, params.model, last_status, last_rid, total_elapsed, std::nullopt, last});
    }
    co_return std::unexpected(last);
  }

  template <class Event, class FinalResponse, class MakeDecoderFn, class FallbackDecodeFn>
  [[nodiscard]] task<result<async_stream<Event, FinalResponse>>> execute_stream_custom(
      execution_params params, encoded_wire_request wire, MakeDecoderFn make_decoder,
      FallbackDecodeFn decode_fallback) const {
    // Validate auth/headers/url synchronously before spawning background producer.
    auto initial_http_req = co_await prepare_http_request(params.ep, wire, params.extra_headers,
                                                          params.timeout, options, true);
    if (!initial_http_req) {
      co_return std::unexpected(initial_http_req.error());
    }

    auto executor = co_await boost::asio::this_coro::executor;
    using stream_type = async_stream<Event, FinalResponse>;
    auto st =
        std::make_shared<typename stream_type::state>(executor, options.stream_channel_capacity);
    auto self = shared_from_this();

    if (options.hooks) {
      options.hooks->on_request_start(
          observe_request_info{params.proto, params.model,
                               redacted_observe_url(initial_http_req->url, params.ep), true, 0});
    }

    auto slot = st->cancel_signal.slot();
    boost::asio::co_spawn(
        executor,
        [self, st, params = std::move(params), wire = std::move(wire),
         first_req = std::move(*initial_http_req), make_decoder = std::move(make_decoder),
         decode_fallback = std::move(decode_fallback)]() mutable -> task<void> {
          auto rp = params.retry.value_or(self->options.retry);
          overall_deadline deadline{params.timeout.value_or(self->options.timeouts).total};
          auto req_started = std::chrono::steady_clock::now();
          error last{error_kind::unknown, "stream not attempted"};
          int last_status = 0;
          std::string last_rid;

          for (int attempt = 0; attempt <= rp.max_retries; ++attempt) {
            if (st->cancel_requested.load(std::memory_order_acquire)) {
              last = error{error_kind::cancelled, "stream cancelled"};
              break;
            }

            auto attempt_started = std::chrono::steady_clock::now();
            std::optional<http_request> http_req;
            if (attempt == 0) {
              http_req.emplace(std::move(first_req));
            } else {
              auto prepared = co_await prepare_http_request(params.ep, wire, params.extra_headers,
                                                            params.timeout, self->options, true);
              if (!prepared) {
                last = prepared.error();
                break;
              }
              http_req.emplace(std::move(*prepared));
            }
            if (!deadline.clamp(http_req->timeouts)) {
              last = error{error_kind::timeout, "request total timeout exceeded"};
              break;
            }

            if (self->options.hooks) {
              self->options.hooks->on_attempt_start(observe_request_info{
                  params.proto, params.model, redacted_observe_url(http_req->url, params.ep), true,
                  attempt});
            }

            auto decoder = make_decoder();
            std::vector<sse_event> pending;
            sse_parser sse([&pending](sse_event const& ev) { pending.push_back(ev); });

            std::size_t delivered = 0;
            std::optional<std::chrono::milliseconds> ttft;
            bool decoder_failed = false;
            error decode_err{error_kind::unknown, "stream decode error"};

            typename typed_stream_decoder<Event, FinalResponse>::event_emitter emit =
                [st, attempt_started, &delivered, &ttft](Event ev) -> task<bool> {
              if (!ttft.has_value()) {
                ttft = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - attempt_started);
              }
              ++delivered;
              co_return co_await st->send(std::move(ev));
            };

            int status = 0;
            std::string request_id;
            auto on_head = [&](http_response_head const& h) {
              status = h.status;
              request_id = extract_request_id(h);
            };

            auto sink = [&](std::string_view chunk) -> task<bool> {
              if (st->cancel_requested.load(std::memory_order_acquire)) {
                co_return false;
              }
              sse.feed(chunk);
              if (sse.failed()) {
                decoder_failed = true;
                decode_err =
                    error{error_kind::protocol, "SSE parse failure: " + sse.error_message()};
                co_return false;
              }
              std::size_t idx = 0;
              while (idx < pending.size()) {
                sse_event ev = std::move(pending[idx++]);
                auto r = co_await decoder->on_sse_event(ev.event, ev.data, emit);
                if (!r) {
                  decoder_failed = true;
                  decode_err = r.error();
                  pending.clear();
                  co_return false;
                }
                if (!*r) {
                  pending.clear();
                  co_return false;
                }
              }
              pending.clear();
              co_return true;
            };

            auto http_res = co_await self->transport->execute_stream(
                std::move(*http_req), std::move(on_head), std::move(sink));

            auto attempt_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - attempt_started);

            if (st->partial_requested.load(std::memory_order_acquire) && !decoder_failed &&
                status >= 200 && status < 300) {
              // collect(): the consumer asked to stop early. Hand it what was aggregated so far;
              // if that is not possible fall through and report the cancellation.
              auto partial = decoder->finish_partial(request_id);
              if (partial) {
                if (self->options.hooks) {
                  auto total_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - req_started);
                  self->options.hooks->on_attempt_end(
                      observe_response_info{params.proto, params.model, status, request_id,
                                            attempt_elapsed, ttft, std::nullopt});
                  self->options.hooks->on_request_end(
                      observe_response_info{params.proto, params.model, status, request_id,
                                            total_elapsed, ttft, std::nullopt});
                }
                st->complete(std::move(partial));
                co_return;
              }
            }

            if (st->cancel_requested.load(std::memory_order_acquire)) {
              last = error{error_kind::cancelled, "stream cancelled"};
              last_status = status;
              last_rid = request_id;
              if (self->options.hooks) {
                self->options.hooks->on_attempt_end(observe_response_info{
                    params.proto, params.model, status, request_id, attempt_elapsed, ttft, last});
              }
              break;
            }

            if (http_res && status == 0) {
              status = http_res->status();
              if (request_id.empty()) {
                request_id = extract_request_id(http_res->head);
              }
            }
            last_status = status;
            last_rid = request_id;

            if (!decoder_failed && http_res && !sse.failed()) {
              sse.finish();
              for (auto& ev : pending) {
                auto r = co_await decoder->on_sse_event(ev.event, ev.data, emit);
                if (!r) {
                  decoder_failed = true;
                  decode_err = r.error();
                  break;
                }
                if (!*r) {
                  break;
                }
              }
              pending.clear();
            }
            if (!decoder_failed && sse.failed()) {
              decoder_failed = true;
              decode_err = error{error_kind::protocol, "SSE parse failure: " + sse.error_message()};
            }

            if (decoder_failed) {
              last = decode_err;
            } else if (!http_res) {
              last = http_res.error();
            } else if (status < 200 || status >= 300) {
              http_response_head err_head =
                  http_res->head.status != 0 ? http_res->head : http_response_head{status, {}, {}};
              last = http_error_from_response(err_head, http_res->body);
            } else if (!http_res->body.empty() && delivered == 0U) {
              auto decoded =
                  decode_fallback(std::string_view{http_res->body}, std::string_view{request_id});
              if (decoded) {
                if (self->options.hooks) {
                  auto total_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - req_started);
                  self->options.hooks->on_attempt_end(
                      observe_response_info{params.proto, params.model, status, request_id,
                                            attempt_elapsed, attempt_elapsed, std::nullopt});
                  self->options.hooks->on_request_end(
                      observe_response_info{params.proto, params.model, status, request_id,
                                            total_elapsed, attempt_elapsed, std::nullopt});
                }
                st->complete(std::move(decoded));
                co_return;
              }
              last = decoded.error();
            } else {
              auto final_res = decoder->finish(request_id);
              if (final_res) {
                if (self->options.hooks) {
                  auto total_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - req_started);
                  self->options.hooks->on_attempt_end(
                      observe_response_info{params.proto, params.model, status, request_id,
                                            attempt_elapsed, ttft, std::nullopt});
                  self->options.hooks->on_request_end(
                      observe_response_info{params.proto, params.model, status, request_id,
                                            total_elapsed, ttft, std::nullopt});
                }
                st->complete(std::move(final_res));
                co_return;
              }
              last = final_res.error();
            }

            if (self->options.hooks) {
              self->options.hooks->on_attempt_end(observe_response_info{
                  params.proto, params.model, status, request_id, attempt_elapsed, ttft, last});
            }

            if (delivered > 0U || attempt >= rp.max_retries || !last.retryable()) {
              break;
            }
            auto delay = backoff_delay(rp, last, attempt);
            if (!deadline.covers(delay)) {
              last = error{error_kind::timeout, "request total timeout exceeded"};
              break;
            }
            if (!co_await wait_delay(delay)) {
              last = error{error_kind::cancelled, "stream cancelled during retry backoff"};
              break;
            }
          }

          if (self->options.hooks) {
            auto total_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - req_started);
            self->options.hooks->on_request_end(
                observe_response_info{params.proto, params.model, last_status, last_rid,
                                      total_elapsed, std::nullopt, last});
          }
          st->complete(std::unexpected(std::move(last)));
        },
        boost::asio::bind_cancellation_slot(slot, boost::asio::detached));

    co_return stream_type{std::move(st)};
  }
};

}  // namespace llm::detail
