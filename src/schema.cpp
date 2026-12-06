#include <llm/schema.hpp>

#include <utility>

namespace llm::schema {

builder builder::object() {
  return builder(
      json{{"type", "object"}, {"properties", json::object()}, {"required", json::array()}});
}

builder builder::string() {
  return builder(json{{"type", "string"}});
}

builder builder::integer() {
  return builder(json{{"type", "integer"}});
}

builder builder::number() {
  return builder(json{{"type", "number"}});
}

builder builder::boolean() {
  return builder(json{{"type", "boolean"}});
}

builder builder::array(builder item_schema) {
  return builder(json{{"type", "array"}, {"items", item_schema.build()}});
}

builder builder::any_of(std::initializer_list<builder> variants) {
  json arr = json::array();
  for (auto const& v : variants) {
    arr.push_back(v.build());
  }
  return builder(json{{"anyOf", std::move(arr)}});
}

builder builder::nullable(builder inner) {
  return builder(json{{"anyOf", json::array({inner.build(), {{"type", "null"}}})}});
}

void builder::add_property(std::string name, builder prop_schema, bool required) {
  node_["properties"][name] = prop_schema.build();
  if (required) {
    node_["required"].push_back(std::move(name));
  }
}

}  // namespace llm::schema
