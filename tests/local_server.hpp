#pragma once
// Minimal loopback HTTP/1.1 server on raw POSIX sockets: one accept thread and one thread per
// connection, all blocking I/O. Connections are served concurrently, so several clients can hold
// keep-alive connections at the same time. Shared by the transport and threading tests.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#if defined(__has_include)
#if __has_include(<zlib.h>)
#include <zlib.h>
#define TEST_HAS_ZLIB 1
#endif
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace test {
enum class server_mode {
  keep_alive_ok,
  large_body,
  deflate_ok,
  zip_bomb,
  close_after_first,
  slow_sse,
  http_proxy,
  sse_keep_alive,
  oversized_plain,
};

struct local_server {
  int listen_fd = -1;
  std::atomic<int> active_fd{-1};
  int port = 0;
  std::atomic<int> accepts{0};
  std::atomic<int> requests_served{0};
  std::atomic<bool> stop{false};
  // Written by connection threads, read by the test thread: guarded by records_mutex_.
  std::string last_request_line_;
  std::string last_proxy_auth_;
  std::thread thread;
  mutable std::mutex records_mutex_;
  std::mutex connections_mutex_;
  std::vector<int> connections_;
  std::vector<std::thread> workers_;

  explicit local_server(server_mode mode) {
    listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    ::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    socklen_t len = sizeof(addr);
    ::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &len);
    port = ntohs(addr.sin_port);
    ::listen(listen_fd, 128);

    thread = std::thread([this, mode]() {
      while (!stop.load()) {
        int fd = ::accept(listen_fd, nullptr, nullptr);
        if (fd < 0) {
          break;
        }
        ++accepts;
        active_fd.store(fd);
        std::lock_guard lock(connections_mutex_);
        connections_.push_back(fd);
        workers_.emplace_back([this, mode, fd]() { serve(fd, mode); });
      }
    });
  }

  ~local_server() {
    stop.store(true);
    std::vector<int> fds;
    {
      std::lock_guard lock(connections_mutex_);
      fds = connections_;
    }
    for (int fd : fds) {
      ::shutdown(fd, SHUT_RDWR);
    }
    if (listen_fd >= 0) {
      ::shutdown(listen_fd, SHUT_RDWR);
      ::close(listen_fd);
    }
    if (thread.joinable()) {
      thread.join();
    }
    std::vector<std::thread> workers;
    {
      std::lock_guard lock(connections_mutex_);
      workers.swap(workers_);
    }
    for (auto& w : workers) {
      w.join();
    }
  }

  [[nodiscard]] std::string request_line() const {
    std::lock_guard lock(records_mutex_);
    return last_request_line_;
  }

  [[nodiscard]] std::string proxy_auth() const {
    std::lock_guard lock(records_mutex_);
    return last_proxy_auth_;
  }

  void serve(int fd, server_mode mode) {
    std::string pending;
    int conn_reqs = 0;

    while (!stop.load()) {
      char buf[8192];
      ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      if (n <= 0) {
        break;
      }
      pending.append(buf, static_cast<std::size_t>(n));
      auto hdr = pending.find("\r\n\r\n");
      if (hdr == std::string::npos) {
        continue;
      }
      auto first_eol = pending.find("\r\n");
      {
        std::lock_guard lock(records_mutex_);
        last_request_line_ = pending.substr(0U, first_eol);
        auto pa = pending.find("Proxy-Authorization: ");
        if (pa != std::string::npos && pa < hdr) {
          auto pa_end = pending.find("\r\n", pa);
          last_proxy_auth_ = pending.substr(pa + 21U, pa_end - pa - 21U);
        }
      }

      std::size_t content_length = 0;
      auto cl = pending.find("Content-Length:");
      if (cl != std::string::npos && cl < hdr) {
        content_length =
            static_cast<std::size_t>(std::stoul(pending.substr(cl + 15U, hdr - cl - 15U)));
      }
      while (pending.size() < hdr + 4U + content_length) {
        n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
          break;
        }
        pending.append(buf, static_cast<std::size_t>(n));
      }
      pending.erase(0U, hdr + 4U + content_length);
      ++conn_reqs;
      ++requests_served;

      if (mode == server_mode::sse_keep_alive) {
        std::string ev =
            "data: "
            "{\"id\":\"s1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{"
            "\"role\":\"assistant\",\"content\":\"he\"}}]}\n\n"
            "data: "
            "{\"id\":\"s1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{"
            "\"content\":\"llo\"},\"finish_reason\":null}]}\n\n"
            "data: "
            "{\"id\":\"s1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},"
            "\"finish_reason\":\"stop\"}]}\n\n"
            "data: [DONE]\n\n";
        std::string resp =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: " +
            std::to_string(ev.size()) + "\r\nConnection: keep-alive\r\n\r\n" + ev;
        ::send(fd, resp.data(), resp.size(), MSG_NOSIGNAL);
        continue;
      }

      if (mode == server_mode::slow_sse) {
        std::string head =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: keep-alive\r\n\r\n";
        std::string chunk1 =
            "data: "
            "{\"id\":\"s1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":"
            "\"hi\"}}]}\n\n";
        char hex_buf[32];
        std::snprintf(hex_buf, sizeof(hex_buf), "%zx\r\n", chunk1.size());
        std::string wire = head + hex_buf + chunk1 + "\r\n";
        ::send(fd, wire.data(), wire.size(), MSG_NOSIGNAL);
        // Block until client cancels and closes socket!
        char drain[64];
        while (!stop.load()) {
          ssize_t r = ::recv(fd, drain, sizeof(drain), 0);
          if (r <= 0) {
            break;
          }
        }
        break;
      }

      std::string body = (mode == server_mode::large_body) ? std::string(100000U, 'x') : "ok";
      if (mode == server_mode::zip_bomb || mode == server_mode::oversized_plain) {
        body.assign(256U * 1024U, 'A');
      }
      std::string extra;
#ifdef TEST_HAS_ZLIB
      if (mode == server_mode::deflate_ok || mode == server_mode::zip_bomb) {
        auto out_len = static_cast<uLongf>(compressBound(static_cast<uLong>(body.size())));
        std::string compressed(out_len, '\0');
        compress2(reinterpret_cast<Bytef*>(compressed.data()), &out_len,
                  reinterpret_cast<Bytef const*>(body.data()), static_cast<uLong>(body.size()),
                  Z_BEST_SPEED);
        compressed.resize(out_len);
        body = std::move(compressed);
        extra = "Content-Encoding: deflate\r\n";
      }
#endif
      std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n" + extra +
                         "Content-Length: " + std::to_string(body.size()) +
                         "\r\nConnection: keep-alive\r\n\r\n" + body;
      ::send(fd, resp.data(), resp.size(), MSG_NOSIGNAL);

      if (mode == server_mode::close_after_first && conn_reqs == 1) {
        // Silently close idle Keep-Alive connection from server side!
        ::shutdown(fd, SHUT_RDWR);
        break;
      }
    }
    {
      std::lock_guard lock(connections_mutex_);
      std::erase(connections_, fd);
    }
    ::close(fd);
  }
};

}  // namespace test
