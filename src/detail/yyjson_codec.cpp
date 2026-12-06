#include "detail/yyjson_codec.hpp"

#include <cstdlib>
#include <string>

namespace llm::detail {
namespace {

json convert_to_nlohmann(yyjson_val* v) {
  if (v == nullptr || yyjson_is_null(v)) {
    return nullptr;
  }
  if (yyjson_is_bool(v)) {
    return yyjson_get_bool(v);
  }
  if (yyjson_is_uint(v)) {
    return yyjson_get_uint(v);
  }
  if (yyjson_is_sint(v)) {
    return yyjson_get_sint(v);
  }
  if (yyjson_is_real(v)) {
    return yyjson_get_real(v);
  }
  if (yyjson_is_str(v)) {
    return std::string{yyjson_get_str(v), yyjson_get_len(v)};
  }
  if (yyjson_is_arr(v)) {
    json out = json::array();
    yyjson_val* item = nullptr;
    yyjson_arr_iter iter = yyjson_arr_iter_with(v);
    while ((item = yyjson_arr_iter_next(&iter)) != nullptr) {
      out.push_back(convert_to_nlohmann(item));
    }
    return out;
  }
  if (yyjson_is_obj(v)) {
    json out = json::object();
    yyjson_val* key = nullptr;
    yyjson_obj_iter iter = yyjson_obj_iter_with(v);
    while ((key = yyjson_obj_iter_next(&iter)) != nullptr) {
      yyjson_val* val = yyjson_obj_iter_get_val(key);
      out[std::string{yyjson_get_str(key), yyjson_get_len(key)}] = convert_to_nlohmann(val);
    }
    return out;
  }
  return nullptr;
}

yyjson_mut_val* convert_from_nlohmann(yyjson_mut_doc* doc, json const& v) {
  if (v.is_null()) {
    return yyjson_mut_null(doc);
  }
  if (v.is_boolean()) {
    return yyjson_mut_bool(doc, v.get<bool>());
  }
  if (v.is_number_unsigned()) {
    return yyjson_mut_uint(doc, v.get<std::uint64_t>());
  }
  if (v.is_number_integer()) {
    return yyjson_mut_sint(doc, v.get<std::int64_t>());
  }
  if (v.is_number_float()) {
    return yyjson_mut_real(doc, v.get<double>());
  }
  if (v.is_string()) {
    auto const& s = v.get_ref<std::string const&>();
    return yyjson_mut_strncpy(doc, s.data(), s.size());
  }
  if (v.is_array()) {
    auto* arr = yyjson_mut_arr(doc);
    for (auto const& elem : v) {
      yyjson_mut_arr_append(arr, convert_from_nlohmann(doc, elem));
    }
    return arr;
  }
  if (v.is_object()) {
    auto* obj = yyjson_mut_obj(doc);
    for (auto it = v.begin(); it != v.end(); ++it) {
      auto* k = yyjson_mut_strncpy(doc, it.key().data(), it.key().size());
      yyjson_mut_obj_add(obj, k, convert_from_nlohmann(doc, it.value()));
    }
    return obj;
  }
  return yyjson_mut_null(doc);
}

}  // namespace

result<yy_doc> read_yyjson(std::string_view text) {
  if (text.empty()) {
    return std::unexpected(error{error_kind::decode, "empty JSON document"});
  }
  yyjson_read_err err{};
  // yyjson_read_opts expects a non-const buffer only when INSITU is set; safe with NOFLAG.
  yyjson_doc* raw = yyjson_read_opts(const_cast<char*>(text.data()), text.size(),
                                     YYJSON_READ_NOFLAG, nullptr, &err);
  if (raw == nullptr) {
    std::string msg = "invalid JSON document";
    if (err.msg != nullptr) {
      msg += ": ";
      msg += err.msg;
      msg += " at byte ";
      msg += std::to_string(err.pos);
    }
    return std::unexpected(error{error_kind::decode, std::move(msg)});
  }
  yy_doc out;
  out.ptr.reset(raw);
  out.root = yyjson_doc_get_root(raw);
  return out;
}

result<json> parse_json_yy(std::string_view text) {
  auto doc = read_yyjson(text);
  if (!doc) {
    return std::unexpected(doc.error());
  }
  try {
    return convert_to_nlohmann(doc->root);
  } catch (std::exception const& ex) {
    return std::unexpected(error{error_kind::decode, ex.what()});
  }
}

std::string dump_json_yy(json const& value, bool pretty) {
  yy_mut_doc doc;
  // llm::dump_json() returns a plain string; the only failure here is allocation failure.
  return doc.dump(doc.from_json(value), pretty).value_or("{}");
}

json yyjson_to_nlohmann(yyjson_val* value) {
  return convert_to_nlohmann(value);
}

yyjson_mut_val* nlohmann_to_yyjson(yyjson_mut_doc* doc, json const& value) {
  return convert_from_nlohmann(doc, value);
}

std::string_view yy_str(yyjson_val* object, char const* key, std::string_view fallback) noexcept {
  if (object == nullptr || !yyjson_is_obj(object)) {
    return fallback;
  }
  yyjson_val* v = yyjson_obj_get(object, key);
  if (v == nullptr || !yyjson_is_str(v)) {
    return fallback;
  }
  return std::string_view{yyjson_get_str(v), yyjson_get_len(v)};
}

std::string yy_string(yyjson_val* object, char const* key, std::string fallback) {
  if (object == nullptr || !yyjson_is_obj(object)) {
    return fallback;
  }
  yyjson_val* v = yyjson_obj_get(object, key);
  if (v == nullptr || !yyjson_is_str(v)) {
    return fallback;
  }
  return std::string{yyjson_get_str(v), yyjson_get_len(v)};
}

std::optional<std::string> yy_opt_str(yyjson_val* object, char const* key) {
  if (object == nullptr || !yyjson_is_obj(object)) {
    return std::nullopt;
  }
  yyjson_val* v = yyjson_obj_get(object, key);
  if (v == nullptr || !yyjson_is_str(v)) {
    return std::nullopt;
  }
  return std::string{yyjson_get_str(v), yyjson_get_len(v)};
}

std::int64_t yy_int(yyjson_val* object, char const* key, std::int64_t fallback) noexcept {
  if (object == nullptr || !yyjson_is_obj(object)) {
    return fallback;
  }
  yyjson_val* v = yyjson_obj_get(object, key);
  if (v == nullptr) {
    return fallback;
  }
  if (yyjson_is_sint(v)) {
    return yyjson_get_sint(v);
  }
  if (yyjson_is_uint(v)) {
    return static_cast<std::int64_t>(yyjson_get_uint(v));
  }
  if (yyjson_is_real(v)) {
    return static_cast<std::int64_t>(yyjson_get_real(v));
  }
  return fallback;
}

double yy_num(yyjson_val* object, char const* key, double fallback) noexcept {
  if (object == nullptr || !yyjson_is_obj(object)) {
    return fallback;
  }
  yyjson_val* v = yyjson_obj_get(object, key);
  if (v == nullptr || !yyjson_is_num(v)) {
    return fallback;
  }
  return yyjson_get_num(v);
}

std::optional<double> yy_opt_num(yyjson_val* object, char const* key) noexcept {
  if (object == nullptr || !yyjson_is_obj(object)) {
    return std::nullopt;
  }
  yyjson_val* v = yyjson_obj_get(object, key);
  if (v == nullptr || !yyjson_is_num(v)) {
    return std::nullopt;
  }
  return yyjson_get_num(v);
}

bool yy_bool(yyjson_val* object, char const* key, bool fallback) noexcept {
  if (object == nullptr || !yyjson_is_obj(object)) {
    return fallback;
  }
  yyjson_val* v = yyjson_obj_get(object, key);
  if (v == nullptr || !yyjson_is_bool(v)) {
    return fallback;
  }
  return yyjson_get_bool(v);
}

yyjson_val* yy_obj(yyjson_val* object, char const* key) noexcept {
  if (object == nullptr || !yyjson_is_obj(object)) {
    return nullptr;
  }
  yyjson_val* v = yyjson_obj_get(object, key);
  return (v != nullptr && yyjson_is_obj(v)) ? v : nullptr;
}

yyjson_val* yy_arr(yyjson_val* object, char const* key) noexcept {
  if (object == nullptr || !yyjson_is_obj(object)) {
    return nullptr;
  }
  yyjson_val* v = yyjson_obj_get(object, key);
  return (v != nullptr && yyjson_is_arr(v)) ? v : nullptr;
}

yy_mut_doc::yy_mut_doc() : doc_(yyjson_mut_doc_new(nullptr), yyjson_mut_doc_free) {}

void yy_mut_doc::add_str(yyjson_mut_val* target, char const* key,
                         std::string_view sv) const noexcept {
  yyjson_mut_obj_put(target, yyjson_mut_str(doc_.get(), key), str(sv));
}

void yy_mut_doc::add_int(yyjson_mut_val* target, char const* key, std::int64_t v) const noexcept {
  yyjson_mut_obj_put(target, yyjson_mut_str(doc_.get(), key), yyjson_mut_sint(doc_.get(), v));
}

void yy_mut_doc::add_real(yyjson_mut_val* target, char const* key, double v) const noexcept {
  yyjson_mut_obj_put(target, yyjson_mut_str(doc_.get(), key), yyjson_mut_real(doc_.get(), v));
}

void yy_mut_doc::add_bool(yyjson_mut_val* target, char const* key, bool v) const noexcept {
  yyjson_mut_obj_put(target, yyjson_mut_str(doc_.get(), key), yyjson_mut_bool(doc_.get(), v));
}

void yy_mut_doc::add_null(yyjson_mut_val* target, char const* key) const noexcept {
  yyjson_mut_obj_put(target, yyjson_mut_str(doc_.get(), key), yyjson_mut_null(doc_.get()));
}

void yy_mut_doc::add_val(yyjson_mut_val* target, char const* key,
                         yyjson_mut_val* val) const noexcept {
  yyjson_mut_obj_put(target, yyjson_mut_str(doc_.get(), key), val);
}

void yy_mut_doc::add_json(yyjson_mut_val* target, char const* key, json const& j) const {
  yyjson_mut_obj_put(target, yyjson_mut_str(doc_.get(), key), from_json(j));
}

void yy_mut_doc::arr_add_str(yyjson_mut_val* target_arr, std::string_view sv) const noexcept {
  yyjson_mut_arr_append(target_arr, str(sv));
}

void yy_mut_doc::arr_add_val(yyjson_mut_val* target_arr, yyjson_mut_val* val) const noexcept {
  yyjson_mut_arr_append(target_arr, val);
}

void yy_mut_doc::arr_add_json(yyjson_mut_val* target_arr, json const& j) const {
  yyjson_mut_arr_append(target_arr, from_json(j));
}

void yy_mut_doc::merge_object(yyjson_mut_val* target_obj, json const& extra) const {
  if (target_obj == nullptr || !yyjson_mut_is_obj(target_obj) || !extra.is_object()) {
    return;
  }
  for (auto it = extra.begin(); it != extra.end(); ++it) {
    auto const& k = it.key();
    if (it.value().is_object()) {
      yyjson_mut_val* existing = yyjson_mut_obj_getn(target_obj, k.data(), k.size());
      if (existing != nullptr && yyjson_mut_is_obj(existing)) {
        merge_object(existing, it.value());
        continue;
      }
    }
    yyjson_mut_obj_put(target_obj, str(k), from_json(it.value()));
  }
}

std::optional<std::string> yy_mut_doc::dump(yyjson_mut_val* root, bool pretty) const {
  yyjson_mut_doc_set_root(doc_.get(), root);
  yyjson_write_flag flags = pretty ? YYJSON_WRITE_PRETTY : YYJSON_WRITE_NOFLAG;
  std::size_t len = 0;
  char* text = yyjson_mut_write(doc_.get(), flags, &len);
  if (text == nullptr) {
    return std::nullopt;
  }
  std::string out{text, len};
  std::free(text);
  return out;
}

}  // namespace llm::detail
