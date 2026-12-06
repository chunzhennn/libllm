#pragma once
#include <atomic>
#include <exception>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
namespace test {
// Atomic: a few tests assert from worker threads.
inline std::atomic<int> failures = 0;
inline std::atomic<int> checks = 0;
inline void check(bool condition, std::string_view expr, std::string_view file, int line) {
  ++checks;
  if (!condition) {
    ++failures;
    std::cerr << file << ':' << line << " CHECK failed: " << expr << '\n';
  }
}
template <class A, class B>
void check_eq(A const& a, B const& b, std::string_view expr, std::string_view file, int line) {
  ++checks;
  if (!(a == b)) {
    ++failures;
    std::cerr << file << ':' << line << " CHECK_EQ failed: " << expr << '\n';
  }
}
inline int summary() {
  std::cout << checks.load() << " checks, " << failures.load() << " failures\n";
  return failures.load() == 0 ? 0 : 1;
}
}  // namespace test
#define CHECK(x) ::test::check(static_cast<bool>(x), #x, __FILE__, __LINE__)
#define CHECK_EQ(a, b) ::test::check_eq((a), (b), #a " == " #b, __FILE__, __LINE__)
#define TEST(name) void name()
