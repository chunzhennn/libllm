#pragma once

#include <llm/transport.hpp>

#include <boost/asio/execution_context.hpp>

#include <chrono>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace llm::detail {

struct pool_key {
  boost::asio::execution_context* context = nullptr;
  bool tls = true;
  std::string host;
  std::string port;
  std::string proxy_origin;

  bool operator==(pool_key const&) const = default;
};

struct pool_key_hash {
  [[nodiscard]] std::size_t operator()(pool_key const& k) const noexcept;
};

class pooled_connection {
 public:
  virtual ~pooled_connection() = default;
  [[nodiscard]] virtual bool is_usable() const noexcept = 0;
  virtual void close() noexcept = 0;

  void mark_used() noexcept { last_used_ = std::chrono::steady_clock::now(); }
  [[nodiscard]] bool is_expired(std::chrono::seconds ttl) const noexcept {
    return std::chrono::steady_clock::now() - last_used_ > ttl;
  }

 private:
  std::chrono::steady_clock::time_point last_used_ = std::chrono::steady_clock::now();
};

class connection_pool : public std::enable_shared_from_this<connection_pool> {
 public:
  explicit connection_pool(pool_config cfg);
  ~connection_pool();

  [[nodiscard]] std::shared_ptr<pooled_connection> borrow(pool_key const& key);
  void give_back(pool_key const& key, std::shared_ptr<pooled_connection> conn);
  void evict_context(boost::asio::execution_context* ctx) noexcept;
  [[nodiscard]] std::size_t idle_count() const noexcept;

 private:
  pool_config cfg_;
  mutable std::mutex mutex_;
  std::unordered_map<pool_key, std::deque<std::shared_ptr<pooled_connection>>, pool_key_hash>
      idle_by_host_;
  std::size_t total_idle_ = 0;
};

}  // namespace llm::detail
