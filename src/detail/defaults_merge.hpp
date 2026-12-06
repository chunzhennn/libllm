#pragma once

#include <llm/types.hpp>

#include <vector>

namespace llm::detail {

/// param::merge with the arguments an implementation always uses: `over` wins over `base`.
template <class T>
param<T> mp(param<T> const& base, param<T> const& over) {
  return param<T>::merge(base, over);
}

[[nodiscard]] request_defaults merge_defaults(request_defaults const& base,
                                              request_defaults const& over);

[[nodiscard]] generate_request merge_request(request_defaults const& client_defaults,
                                             request_defaults const& model_defaults,
                                             generate_request const& call);

[[nodiscard]] std::vector<http_header> merge_headers(std::vector<http_header> const& base,
                                                     std::vector<http_header> const& over);

[[nodiscard]] json deep_merge_json(json base, json const& over);

}  // namespace llm::detail
