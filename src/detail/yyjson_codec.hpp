#pragma once

#include <llm/json.hpp>

#include <yyjson.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace llm::detail {

struct yy_doc {
  std::unique_ptr<yyjson_doc, void (*)(yyjson_doc*)> ptr{nullptr, yyjson_doc_free};
  yyjson_val* root = nullptr;
};

[[nodiscard]] result<yy_doc> read_yyjson(std::string_view text);
[[nodiscard]] result<json> parse_json_yy(std::string_view text);
[[nodiscard]] std::string dump_json_yy(json const& value, bool pretty = false);

[[nodiscard]] json yyjson_to_nlohmann(yyjson_val* value);
[[nodiscard]] yyjson_mut_val* nlohmann_to_yyjson(yyjson_mut_doc* doc, json const& value);

[[nodiscard]] std::string_view yy_str(yyjson_val* object, char const* key,
                                      std::string_view fallback = {}) noexcept;
[[nodiscard]] std::string yy_string(yyjson_val* object, char const* key, std::string fallback = {});
[[nodiscard]] std::optional<std::string> yy_opt_str(yyjson_val* object, char const* key);
[[nodiscard]] std::int64_t yy_int(yyjson_val* object, char const* key,
                                  std::int64_t fallback = 0) noexcept;
[[nodiscard]] double yy_num(yyjson_val* object, char const* key, double fallback = 0.0) noexcept;
[[nodiscard]] std::optional<double> yy_opt_num(yyjson_val* object, char const* key) noexcept;
[[nodiscard]] bool yy_bool(yyjson_val* object, char const* key, bool fallback = false) noexcept;
[[nodiscard]] yyjson_val* yy_obj(yyjson_val* object, char const* key) noexcept;
[[nodiscard]] yyjson_val* yy_arr(yyjson_val* object, char const* key) noexcept;

class yy_mut_doc {
 public:
  yy_mut_doc();

  [[nodiscard]] yyjson_mut_doc* raw() const noexcept { return doc_.get(); }
  [[nodiscard]] yyjson_mut_val* obj() const noexcept { return yyjson_mut_obj(doc_.get()); }
  [[nodiscard]] yyjson_mut_val* arr() const noexcept { return yyjson_mut_arr(doc_.get()); }
  [[nodiscard]] yyjson_mut_val* str(std::string_view sv) const noexcept {
    return yyjson_mut_strncpy(doc_.get(), sv.data(), sv.size());
  }
  [[nodiscard]] yyjson_mut_val* from_json(json const& j) const {
    return nlohmann_to_yyjson(doc_.get(), j);
  }

  void add_str(yyjson_mut_val* target, char const* key, std::string_view sv) const noexcept;
  void add_int(yyjson_mut_val* target, char const* key, std::int64_t v) const noexcept;
  void add_real(yyjson_mut_val* target, char const* key, double v) const noexcept;
  void add_bool(yyjson_mut_val* target, char const* key, bool v) const noexcept;
  void add_null(yyjson_mut_val* target, char const* key) const noexcept;
  void add_val(yyjson_mut_val* target, char const* key, yyjson_mut_val* val) const noexcept;
  void add_json(yyjson_mut_val* target, char const* key, json const& j) const;

  void arr_add_str(yyjson_mut_val* target_arr, std::string_view sv) const noexcept;
  void arr_add_val(yyjson_mut_val* target_arr, yyjson_mut_val* val) const noexcept;
  void arr_add_json(yyjson_mut_val* target_arr, json const& j) const;

  void merge_object(yyjson_mut_val* target_obj, json const& extra) const;

  /// Serialises `root`. A missing value means yyjson ran out of memory; callers must not send a
  /// placeholder instead.
  [[nodiscard]] std::optional<std::string> dump(yyjson_mut_val* root, bool pretty = false) const;

 private:
  std::unique_ptr<yyjson_mut_doc, void (*)(yyjson_mut_doc*)> doc_;
};

}  // namespace llm::detail
