#pragma once
#include <initializer_list>
#include <llm/json.hpp>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
namespace llm::schema {
class builder {
 public:
  [[nodiscard]] static builder object();
  [[nodiscard]] static builder string();
  [[nodiscard]] static builder integer();
  [[nodiscard]] static builder number();
  [[nodiscard]] static builder boolean();
  [[nodiscard]] static builder array(builder item_schema);
  [[nodiscard]] static builder any_of(std::initializer_list<builder> variants);
  [[nodiscard]] static builder nullable(builder inner);
  template <class Self>
  auto&& description(this Self&& self, std::string text) {
    self.node_["description"] = std::move(text);
    return std::forward<Self>(self);
  }
  template <class Self>
  auto&& enum_values(this Self&& self, std::initializer_list<std::string_view> vals) {
    json arr = json::array();
    for (auto v : vals)
      arr.push_back(std::string{v});
    self.node_["enum"] = std::move(arr);
    return std::forward<Self>(self);
  }
  template <class Self>
  auto&& prop(this Self&& self, std::string name, builder prop_schema, bool required = true) {
    self.add_property(std::move(name), std::move(prop_schema), required);
    return std::forward<Self>(self);
  }
  template <class Self>
  auto&& additional_properties(this Self&& self, bool allow) {
    self.node_["additionalProperties"] = allow;
    return std::forward<Self>(self);
  }
  template <class Self>
  auto&& min_items(this Self&& self, std::size_t n) {
    self.node_["minItems"] = n;
    return std::forward<Self>(self);
  }
  template <class Self>
  auto&& max_items(this Self&& self, std::size_t n) {
    self.node_["maxItems"] = n;
    return std::forward<Self>(self);
  }
  [[nodiscard]] json build() const { return node_; }
  operator json() const { return build(); }

 private:
  explicit builder(json node) : node_(std::move(node)) {}
  void add_property(std::string name, builder prop_schema, bool required);
  json node_;
};
}  // namespace llm::schema
