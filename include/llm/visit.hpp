#pragma once
#include <utility>
#include <variant>
namespace llm {
template <class... Ts>
struct overloaded : Ts... {
  using Ts::operator()...;
};
template <class... Ts>
overloaded(Ts...) -> overloaded<Ts...>;
template <class Variant, class... Visitors>
decltype(auto) match(Variant&& var, Visitors&&... visitors) {
  return std::visit(overloaded{std::forward<Visitors>(visitors)...}, std::forward<Variant>(var));
}
}  // namespace llm
