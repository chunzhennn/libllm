#include "detail/connection_pool.hpp"

#include <algorithm>
#include <functional>
#include <utility>
#include <vector>

namespace llm::detail {
namespace {

class context_pool_watcher final : public boost::asio::execution_context::service {
 public:
  using key_type = context_pool_watcher;
  static inline boost::asio::execution_context::id id;

  explicit context_pool_watcher(boost::asio::execution_context& ctx)
      : boost::asio::execution_context::service(ctx) {}

  void watch(std::shared_ptr<connection_pool> const& pool) {
    std::lock_guard lock(mu_);
    std::erase_if(pools_, [](std::weak_ptr<connection_pool> const& w) { return w.expired(); });
    for (auto const& w : pools_) {
      if (w.lock() == pool) {
        return;
      }
    }
    pools_.push_back(pool);
  }

 private:
  void shutdown() noexcept override {
    std::vector<std::weak_ptr<connection_pool>> snapshot;
    {
      std::lock_guard lock(mu_);
      snapshot.swap(pools_);
    }
    for (auto const& w : snapshot) {
      if (auto sp = w.lock()) {
        sp->evict_context(&context());
      }
    }
  }

  std::mutex mu_;
  std::vector<std::weak_ptr<connection_pool>> pools_;
};

}  // namespace

std::size_t pool_key_hash::operator()(pool_key const& k) const noexcept {
  std::size_t h = std::hash<boost::asio::execution_context*>{}(k.context);
  h ^= std::hash<bool>{}(k.tls) + 0x9e3779b9U + (h << 6U) + (h >> 2U);
  h ^= std::hash<std::string>{}(k.host) + 0x9e3779b9U + (h << 6U) + (h >> 2U);
  h ^= std::hash<std::string>{}(k.port) + 0x9e3779b9U + (h << 6U) + (h >> 2U);
  h ^= std::hash<std::string>{}(k.proxy_origin) + 0x9e3779b9U + (h << 6U) + (h >> 2U);
  return h;
}

connection_pool::connection_pool(pool_config cfg) : cfg_(cfg) {}

connection_pool::~connection_pool() {
  std::vector<std::shared_ptr<pooled_connection>> to_close;
  {
    std::lock_guard lock(mutex_);
    for (auto& [_, dq] : idle_by_host_) {
      while (!dq.empty()) {
        to_close.push_back(std::move(dq.front()));
        dq.pop_front();
      }
    }
    idle_by_host_.clear();
    total_idle_ = 0;
  }
  for (auto& c : to_close) {
    if (c) {
      c->close();
    }
  }
}

std::shared_ptr<pooled_connection> connection_pool::borrow(pool_key const& key) {
  if (!cfg_.keep_alive) {
    return nullptr;
  }
  std::shared_ptr<pooled_connection> chosen;
  std::vector<std::shared_ptr<pooled_connection>> stale;
  {
    std::lock_guard lock(mutex_);
    auto it = idle_by_host_.find(key);
    if (it != idle_by_host_.end()) {
      auto& dq = it->second;
      while (!dq.empty()) {
        auto candidate = std::move(dq.back());
        dq.pop_back();
        if (total_idle_ > 0U) {
          --total_idle_;
        }
        if (candidate && !candidate->is_expired(cfg_.idle_ttl) && candidate->is_usable()) {
          chosen = std::move(candidate);
          break;
        }
        if (candidate) {
          stale.push_back(std::move(candidate));
        }
      }
      if (dq.empty()) {
        idle_by_host_.erase(it);
      }
    }
  }
  for (auto& s : stale) {
    s->close();
  }
  return chosen;
}

void connection_pool::give_back(pool_key const& key, std::shared_ptr<pooled_connection> conn) {
  if (!conn) {
    return;
  }
  if (!cfg_.keep_alive || cfg_.max_idle_per_host == 0U || cfg_.max_total_idle == 0U ||
      !conn->is_usable()) {
    conn->close();
    return;
  }

  if (key.context != nullptr) {
    boost::asio::use_service<context_pool_watcher>(*key.context).watch(shared_from_this());
  }

  conn->mark_used();
  std::shared_ptr<pooled_connection> evicted;
  {
    std::lock_guard lock(mutex_);
    auto& dq = idle_by_host_[key];
    if (dq.size() >= cfg_.max_idle_per_host) {
      evicted = std::move(dq.front());
      dq.pop_front();
      if (total_idle_ > 0U) {
        --total_idle_;
      }
    }
    if (total_idle_ >= cfg_.max_total_idle) {
      evicted = std::move(conn);
    } else {
      dq.push_back(std::move(conn));
      ++total_idle_;
    }
  }
  if (evicted) {
    evicted->close();
  }
}

void connection_pool::evict_context(boost::asio::execution_context* ctx) noexcept {
  std::vector<std::shared_ptr<pooled_connection>> to_close;
  {
    std::lock_guard lock(mutex_);
    for (auto it = idle_by_host_.begin(); it != idle_by_host_.end();) {
      if (it->first.context == ctx) {
        while (!it->second.empty()) {
          to_close.push_back(std::move(it->second.front()));
          it->second.pop_front();
          if (total_idle_ > 0U) {
            --total_idle_;
          }
        }
        it = idle_by_host_.erase(it);
      } else {
        ++it;
      }
    }
  }
  for (auto& c : to_close) {
    if (c) {
      c->close();
    }
  }
  // Explicitly clear vector here while execution_context services are still alive.
  to_close.clear();
}

std::size_t connection_pool::idle_count() const noexcept {
  std::lock_guard lock(mutex_);
  return total_idle_;
}

}  // namespace llm::detail
