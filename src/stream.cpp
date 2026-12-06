#include <llm/stream.hpp>

namespace llm {
// Explicit instantiation verification for response_stream.
template class async_stream<stream_event, response>;
}  // namespace llm
