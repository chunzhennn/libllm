#include "test_framework.hpp"

void core_json_schema_url_sse();
void core_defaults_merge_unset_and_threads();
void core_retry_observer_and_tools();
void core_total_timeout_and_embedded_status();
void core_client_defaults_reach_the_wire_identically_on_both_layers();

void openai_chat_unified();
void openai_chat_sse_multicandidate_tool();
void openai_chat_native_and_edge_cases();
void openai_chat_stream_truncated_tool_call();
void openai_chat_reasoning_history_and_handle_defaults();

void openai_responses_unified();
void openai_responses_data_only_stream();
void openai_responses_native_and_ordering();

void anthropic_validation_and_auth();
void anthropic_signature_stream();
void anthropic_wire_image_tool_and_cache();
void anthropic_native_and_alternation();

void gemini_validation_and_path();
void gemini_sse_function_and_usage();
void gemini_wire_tool_result_and_auth();
void gemini_native_and_filter();

void transport_keep_alive_and_large_body();
void transport_dirty_reconnect_cancel_zipbomb_proxy();

void threading_dispatch_all_on_multi_thread_io_context();
void threading_dispatch_all_propagates_cancellation();
void threading_streams_on_multi_thread_io_context();

void stream_anthropic_unified_matches_native();
void stream_responses_indexes_vendor_events_and_tool_done_fallback();
void stream_gemini_parts_vendor_events_and_usage();
void unified_finish_reason_of_truncated_tool_calls();
void stream_collect_stop_returns_partial_response();

int main() {
  core_json_schema_url_sse();
  core_defaults_merge_unset_and_threads();
  core_retry_observer_and_tools();
  core_total_timeout_and_embedded_status();
  core_client_defaults_reach_the_wire_identically_on_both_layers();

  openai_chat_unified();
  openai_chat_sse_multicandidate_tool();
  openai_chat_native_and_edge_cases();
  openai_chat_stream_truncated_tool_call();
  openai_chat_reasoning_history_and_handle_defaults();

  openai_responses_unified();
  openai_responses_data_only_stream();
  openai_responses_native_and_ordering();

  anthropic_validation_and_auth();
  anthropic_signature_stream();
  anthropic_wire_image_tool_and_cache();
  anthropic_native_and_alternation();

  gemini_validation_and_path();
  gemini_sse_function_and_usage();
  gemini_wire_tool_result_and_auth();
  gemini_native_and_filter();

  transport_keep_alive_and_large_body();
  transport_dirty_reconnect_cancel_zipbomb_proxy();

  threading_dispatch_all_on_multi_thread_io_context();
  threading_dispatch_all_propagates_cancellation();
  threading_streams_on_multi_thread_io_context();

  stream_anthropic_unified_matches_native();
  stream_responses_indexes_vendor_events_and_tool_done_fallback();
  stream_gemini_parts_vendor_events_and_usage();
  unified_finish_reason_of_truncated_tool_calls();
  stream_collect_stop_returns_partial_response();

  return test::summary();
}
