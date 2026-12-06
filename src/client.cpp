#include <llm/client.hpp>

#include "detail/defaults_merge.hpp"
#include "detail/pipeline.hpp"

#include <atomic>
#include <mutex>
#include <utility>

namespace llm {

client::client(client_options opts)
    : core_(std::make_shared<detail::client_core>(endpoint{}, std::move(opts))) {}

client::client(endpoint default_ep, client_options opts)
    : core_(std::make_shared<detail::client_core>(std::move(default_ep), std::move(opts))) {}

client::~client() = default;
client::client(client&&) noexcept = default;
client& client::operator=(client&&) noexcept = default;

std::shared_ptr<const request_defaults> client::defaults() const noexcept {
  return core_->defaults.load(std::memory_order_acquire);
}

void client::set_defaults(request_defaults next) {
  std::lock_guard lock(core_->defaults_mutex);
  core_->defaults.store(std::make_shared<const request_defaults>(std::move(next)),
                        std::memory_order_release);
}

void client::update_defaults(std::move_only_function<void(request_defaults&)> mutator) {
  std::lock_guard lock(core_->defaults_mutex);
  auto current = core_->defaults.load(std::memory_order_relaxed);
  request_defaults next = current ? *current : request_defaults{};
  mutator(next);
  core_->defaults.store(std::make_shared<const request_defaults>(std::move(next)),
                        std::memory_order_release);
}

void client::clear_defaults() {
  set_defaults({});
}

endpoint const& client::target_endpoint() const noexcept {
  return core_->default_endpoint;
}

endpoint const& client::default_endpoint() const noexcept {
  return core_->default_endpoint;
}

task<result<response>> client::generate(generate_request req) const {
  auto base = defaults();
  co_return co_await core_->generate(
      core_->default_endpoint, core_->default_endpoint.default_protocol, *base, {}, std::move(req));
}

task<result<response_stream>> client::stream(generate_request req) const {
  auto base = defaults();
  co_return co_await core_->stream(
      core_->default_endpoint, core_->default_endpoint.default_protocol, *base, {}, std::move(req));
}

model_handle client::model(endpoint ep, protocol_kind proto, std::string model_id) const {
  return model_handle(core_, std::move(ep), proto, std::move(model_id));
}

model_handle client::model(endpoint ep, std::string model_id) const {
  auto proto = ep.default_protocol;
  return model(std::move(ep), proto, std::move(model_id));
}

model_handle client::model(std::string model_id) const {
  return model(core_->default_endpoint, core_->default_endpoint.default_protocol,
               std::move(model_id));
}

proto::openai_chat::client_view client::openai_chat(endpoint ep) const {
  return {core_, std::move(ep)};
}

proto::openai_responses::client_view client::openai_responses(endpoint ep) const {
  return {core_, std::move(ep)};
}

proto::anthropic::client_view client::anthropic(endpoint ep) const {
  return {core_, std::move(ep)};
}

proto::gemini::client_view client::gemini(endpoint ep) const {
  return {core_, std::move(ep)};
}

proto::openai_chat::client_view client::openai_chat() const {
  return openai_chat(core_->default_endpoint);
}

proto::openai_responses::client_view client::openai_responses() const {
  return openai_responses(core_->default_endpoint);
}

proto::anthropic::client_view client::anthropic() const {
  return anthropic(core_->default_endpoint);
}

proto::gemini::client_view client::gemini() const {
  return gemini(core_->default_endpoint);
}

void client::register_protocol(protocol_kind kind, std::shared_ptr<protocol_adapter> adapter) {
  std::unique_lock lock(core_->adapters_mutex);
  core_->adapters[kind] = std::move(adapter);
}

model_handle model_handle::with_defaults(request_defaults d) const& {
  model_handle copy = *this;
  copy.defaults_ = detail::merge_defaults(copy.defaults_, std::move(d));
  return copy;
}

model_handle model_handle::with_defaults(request_defaults d) && {
  model_handle copy = std::move(*this);
  copy.defaults_ = detail::merge_defaults(copy.defaults_, std::move(d));
  return copy;
}

task<result<response>> model_handle::generate(generate_request req) const {
  auto base = core_->defaults.load(std::memory_order_acquire);
  request_defaults model_defs = defaults_;
  if (model_defs.model.is_inherited() && !model_id_.empty()) {
    model_defs.model = model_id_;
  }
  co_return co_await core_->generate(endpoint_, protocol_, *base, model_defs, std::move(req));
}

task<result<response_stream>> model_handle::stream(generate_request req) const {
  auto base = core_->defaults.load(std::memory_order_acquire);
  request_defaults model_defs = defaults_;
  if (model_defs.model.is_inherited() && !model_id_.empty()) {
    model_defs.model = model_id_;
  }
  co_return co_await core_->stream(endpoint_, protocol_, *base, model_defs, std::move(req));
}

}  // namespace llm
