# libllm

`libllm` 是一个 C++26 异步 LLM 客户端库，提供两层接口：

- **Unified Layer**：`llm::client` + `llm::model_handle`，统一处理内容块、工具、推理状态、持久化默认参数和流式事件。
- **Native Protocol Layer**：四个 protocol namespace 的类型化原生接口，直接映射官方 REST/SSE 字段。

支持的协议：

| 协议 | 原生入口 | Unified 协议值 |
|---|---|---|
| OpenAI Chat Completions | `client.openai_chat(ep)` | `protocol_kind::openai_chat` |
| OpenAI Responses | `client.openai_responses(ep)` | `protocol_kind::openai_responses` |
| Anthropic Messages | `client.anthropic(ep)` | `protocol_kind::anthropic` |
| Google Gemini | `client.gemini(ep)` | `protocol_kind::gemini` |

## 特性

- C++26 / GCC 16+，`std::expected` 错误处理
- Boost.Asio `awaitable` 全异步，带 cancellation signal
- Pull-based `response_stream` / `async_stream`，有界 channel 背压
- Push-based `stream(request, handler)` 便捷重载
- 四种协议的文本、多模态、工具调用、结构化输出、推理/思考状态
- 三层参数继承：`client defaults -> model_handle defaults -> per-call request`
- `llm::unset` 显式清除继承值
- HTTP/1.1 Keep-Alive 连接池、TLS 主机名校验、gzip 解压
- 可注入 `http_transport`、`observer`
- 公共 API 使用 `llm::json`（nlohmann/json）；网络报文与 SSE 热路径内部使用 yyjson 编解码

## 依赖

- Linux
- CMake >= 4.1、Ninja
- GCC 16+（本机验证 `g++-16 16.0.1`）
- Boost 1.92.0（Asio 公共、Beast 私有）
- OpenSSL 3.x
- nlohmann/json 3.12.0
- yyjson 0.12.0
- ZLIB（可选，用于 gzip/deflate）

Boost、nlohmann/json、yyjson 默认由 CMake FetchContent 获取并固定版本。

## 构建

```bash
cmake --preset gcc16
cmake --build --preset gcc16
ctest --preset gcc16
```

若本地已有 Boost 源码：

```bash
cmake -S . -B build/gcc16 -G Ninja \
  -DCMAKE_C_COMPILER=gcc-16 -DCMAKE_CXX_COMPILER=g++-16 \
  -DCMAKE_BUILD_TYPE=Debug \
  -DFETCHCONTENT_SOURCE_DIR_BOOST=/path/to/boost-1.92.0
cmake --build build/gcc16 -j
```

## Unified Layer 示例

```cpp
#include <llm/llm.hpp>

llm::task<void> run(llm::client& client, llm::endpoint const& ep) {
  auto model = client.model(ep, llm::protocol_kind::openai_responses,
                            "google/gemma-3-12b-it");

  llm::generate_request req;
  req.messages = {
      llm::msg::system("You are a concise assistant."),
      llm::msg::user("Say pong in one word."),
  };
  req.options.max_tokens = 64;
  req.options.temperature = 0.1;

  auto result = co_await model.generate(std::move(req));
  if (!result) {
    std::cerr << llm::to_string(result.error().kind)
              << ": " << result.error().message << '\n';
    co_return;
  }
  std::cout << result->text() << '\n';
}
```

调用端：

```cpp
llm::client_options opts;
opts.retry.max_retries = 2;
llm::client client(llm::endpoint::openrouter(std::getenv("OPENROUTER_API_KEY")), opts);
llm::sync_wait(run(client, client.target_endpoint()));
```

`sync_wait` 用于 CLI/测试；服务端程序应直接在现有 Asio executor 上 `co_await`。

单参数的 `sync_wait(task)` 每次都会新建一个 `io_context`，而 Keep-Alive 连接池是按 `io_context` 归属的，所以连续调用不会复用连接。需要同步调用又要复用连接时，传入调用方自己持有的 `io_context`：

```cpp
boost::asio::io_context sync_ctx;
for (int i = 0; i < 5; ++i)
  llm::sync_wait(sync_ctx, client.generate(req));  // 只建立 1 条 TCP 连接
```

## 持久化与单次参数

```cpp
client.update_defaults([](llm::request_defaults& d) {
  d.options.max_tokens = 2048;
  d.options.temperature = 0.7;
  d.options.reasoning.effort = llm::reasoning_effort::medium;
});

auto writer = client.model(ep, llm::protocol_kind::openai_chat, "model-id")
                  .with_system("You are a technical writer.")
                  .with_max_tokens(4096);

llm::generate_request call;
call.messages = {llm::msg::user("Summarize C++26.")};
call.options.temperature = llm::unset; // 清除继承值

auto result = co_await writer.generate(std::move(call));
```

合并顺序：

```text
client defaults -> model_handle defaults -> per-call request
```

单次 `llm::unset` 会显式清除上层字段；`inherit_defaults = false` 会跳过 client/model 的全部请求默认值。

`model_handle::with_defaults(d)` 与 `client_view::with_defaults(d)` 一样是**逐字段合并**；要换掉全部默认值，从 `client.model(...)` 取一个新句柄。client 级默认值由统一层和原生 `client_view` 共用，两层按同一份规则把它们映射到线格式。

统一层只映射各协议支持的字段，其余的**静默丢弃**而不报错（例如 Responses 上的 `stop` / `seed` / `frequency_penalty`，Anthropic 上的 `seed` / `frequency_penalty` / `presence_penalty`）；遇到不支持的内容块才会返回 `unsupported_feature`。

## 流式 API

Pull-based：

```cpp
auto stream_result = co_await client.stream(std::move(req));
if (!stream_result) co_return;

while (auto event = co_await stream_result->next()) {
  if (auto const* delta = std::get_if<llm::stream_events::text_delta>(&*event)) {
    std::cout << delta->delta;
  }
}
auto final = co_await stream_result->finish();
```

Push-based：

```cpp
auto final = co_await client.stream(std::move(req),
    [](llm::stream_event const& event) {
      if (auto const* delta = std::get_if<llm::stream_events::text_delta>(&event)) {
        std::cout << delta->delta;
      }
    });
```

流已经向调用方交付至少一个事件后，库不会再自动重试，避免重复输出。

统一事件字段的含义：

- `choice_index` 是候选序号（Chat 的 `choice.index`、Gemini 的 `candidate.index`；Anthropic 与 Responses 恒为 0）。
- `text_delta` / `reasoning_delta` / `refusal_delta` 的 `part_index` 是该内容块在候选内的序号：Anthropic 为 block 序号，Responses 为 `output_index`（因此与工具调用共用一个序号空间），Chat 与 Gemini 为 0。
- `tool_call_*` 的 `part_index` 是该工具调用在候选内的序号。
- `vendor_event` 承载没有统一对应物的协议事件（`type` 为协议事件名，`payload` 为原始 JSON），例如 Anthropic 的 `content_block_stop`、Responses 的 `response.output_item.done`、Gemini 的 `inlineData` part。Anthropic 的 `ping` 只是保活，不产生事件。

Push-based 处理器返回 `stream_control::stop_stream` 时流被取消，`collect()` 返回截至停止时刻已聚合的响应（`finish_reason` 通常为 `stop_reason::none`），而不是错误；在停止生效前已经解析到的帧可能包含在内。显式调用 `stream.cancel()` 后 `finish()` 仍返回 `error_kind::cancelled`。

## 线程模型与超时

- `llm::client` 可在多线程 `io_context` 上使用：并发的 `generate()` / `stream()`、`tool_registry::dispatch_all()` 以及在流读取期间调用 `stream.cancel()` 都是线程安全的，不需要 strand。同一个流对象同一时刻只应由一个协程操作。
- `tool_registry::dispatch_all()` 在调用方协程被取消时让取消继续传播（抛出 `boost::system::system_error`，`operation_aborted`），不会把取消变成工具错误结果。
- `timeout_policy::total` 是整个请求的预算：重试与退避都从同一份额度中扣除，耗尽后返回 `error_kind::timeout`。其余三项（`connect` / `first_byte` / `stream_idle`）按单次 HTTP 尝试计算。

## 多模态

```cpp
llm::generate_request req;
req.messages = {llm::msg::user({
    llm::part::text("Describe this image."),
    llm::part::image_url("https://example.com/image.png"),
    llm::part::image_base64("image/png", png_base64),
})};
```

各协议自动转换为：

- Chat: `image_url`
- Responses: `input_image`
- Anthropic: `image/source`
- Gemini: `inlineData` / `fileData`

## 工具调用

```cpp
req.tools = {
    llm::tool{
        .name = "get_weather",
        .description = "Get weather for a city",
        .parameters = llm::schema::builder::object()
            .prop("city", llm::schema::builder::string())
            .build(),
    },
};
req.choice = llm::tool_choice::required_mode();

auto first = co_await handle.generate(std::move(req));
if (first && first->has_tool_calls()) {
  auto call = *first->tool_calls().front();
  llm::generate_request next;
  next.messages.push_back(first->message);
  next.messages.push_back(llm::msg::tool_result(call.id, call.name,
                                                llm::json{{"temp_c", 18}}));
  auto second = co_await handle.generate(std::move(next));
}
```

## Native Protocol Layer

```cpp
auto view = client.openai_chat(ep);

llm::proto::openai_chat::request req;
req.model = "model-id";
llm::proto::openai_chat::chat_message msg;
msg.role = llm::role::user;
msg.content = std::string{"hello"};
req.messages.push_back(std::move(msg));
req.max_completion_tokens = 128;

auto result = co_await view.create(std::move(req));
```

Responses、Anthropic、Gemini 分别使用：

```cpp
client.openai_responses(ep).create(req);
client.anthropic(ep).create(req);
client.gemini(ep).generate_content(req);
```

原生流式解码器以 `llm::typed_stream_decoder<Event, Response>` 为接口（统一层使用别名 `llm::stream_decoder`）；自定义协议可用 `llm::custom_protocol(id)` 取得 `protocol_kind`，再通过 `client.register_protocol()` 注册适配器。

Chat Completions 没有在历史消息中回传推理内容的标准字段：

- 原生 `chat_message::reasoning` 非空时会发送（OpenRouter 方言下字段名为 `reasoning`，否则为 `reasoning_content`）。
- 统一层默认丢弃历史中的 `reasoning_part`；设置 `endpoint.dialect.chat_replay_reasoning = true`（DeepSeek、Qwen 等要求回传的后端）后才会发送。
- `generate_options::top_k` 在 Chat 上以非标准字段 `top_k` 发送，官方 OpenAI 端点不支持该字段。
- 统一层的 `max_tokens` 在 Chat 上默认发送为 `max_completion_tokens`（`dialect.chat_prefer_max_completion_tokens`）；只认 `max_tokens` 的兼容后端需要把该方言开关设为 `false`。

## 测试

```bash
ctest --test-dir build/gcc16 --output-on-failure
```

离线测试覆盖：

- yyjson/nlohmann JSON 互转、Schema、URL、SSE 边界
- 三层默认参数合并与 `unset`
- 四协议请求编码、响应解码、SSE 状态机
- Chat 多候选/tool delta、Responses data-only SSE、Anthropic signature、Gemini functionCall
- Keep-Alive 连接复用、>64 KiB `buffer_body`、gzip、GET/POST 基础传输
- 多线程 `io_context` 上的并发流、并发工具分发与取消传播
- 统一层与原生层的流式一致性：事件序列、`vendor_event`、被截断工具调用的 `finish_reason`

真实 E2E：

```bash
export OPENROUTER_API_KEY=...
./build/gcc16/e2e_openrouter
```

E2E 覆盖 OpenRouter 上的 Chat/Responses/Anthropic，包括文本、Base64 图像、工具调用、持久化与 Pull/Push 流式。设置 `GEMINI_API_KEY` 后会额外执行 Gemini 原生/Unified 文本测试。

默认 OpenRouter 测试模型为低成本 `google/gemma-3-12b-it`，可用 `OPENROUTER_E2E_MODEL` / `OPENROUTER_E2E_IMAGE_MODEL` 覆盖。

## 已知边界

- 传输层为 HTTP/1.1（支持 Keep-Alive 连接池与 HTTP/HTTPS `CONNECT` 代理），不含 HTTP/2/HTTP/3。
- 未实现 Embeddings、Batch、Files、Realtime、TTS/STT。
- 流取消（`stream.cancel()` 或销毁未完成流对象）通过绑定的 Asio cancellation slot 立即中断底层网络读取，并直接关闭连接而不放回连接池。
