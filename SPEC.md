# `libllm` 架构与接口设计规范（SPEC.md）

- **版本**：0.2.0-spec
- **目标语言与工具链**：C++26 / GCC 16+（本机实测 `g++-16 16.0.1`）、CMake 4.1+、Ninja
- **参照项目**：`~/workspace/libqqbot`（协程模型、构建组织与工程风格）
- **定位**：生产可用、高性能、严格遵循协议标准的 Modern C++26 异步 LLM 调用库，同时提供**统一跨协议层（Unified Layer）**与**四大原生协议层（Native Protocol Layer）**。

> **给实现 Agent 的说明**：本文档是 `libllm` 重构与实现的唯一权威规范（Single Source of Truth）。请严格遵循本文档的目录布局、依赖边界、接口签名、线协议映射规则、线程安全不变量与测试验收标准，不要随意省略字段、合并分层或引入未声明的第三方依赖。

---

## 0. 实现修订（2026-11-24，相对 0.2.0-spec）

以下条目是对照第 2 节诊断与评审结论落地时，对本文后续章节所做的契约调整；与本节冲突之处以本节为准。

1. **流式状态机单份**（落实第 3 节原则 2）：每个协议只有一个 `*_stream_core`，原生与统一解码器分别是对它的原样转发与投影。统一流的最终响应因此与同一字节流的原生结果完全一致（含 Anthropic `message_delta.usage` 中的缓存 token）。
2. **解码器接口**：`typed_stream_decoder<Event, FinalResponse>` 模板公开于 `include/llm/protocol/adapter.hpp`，`stream_decoder` 是它在统一层上的别名；新增虚函数 `finish_partial(request_id)`。
3. **统一流事件语义**：`choice_index` 恒为候选序号（Responses 恒为 0）；`part_index` 对文本/推理/拒绝是内容块序号（Anthropic 为 block 序号，Responses 为 `output_index`，Chat 与 Gemini 为 0），对 `tool_call_*` 是工具调用序号。没有统一对应物的事件以 `vendor_event{type, payload}` 原样转发（Anthropic 的 `ping` 除外）。
4. **`stop_stream`**：处理器返回 `stream_control::stop_stream` 后，`collect()` 返回已聚合的部分响应而非 `cancelled` 错误；显式 `cancel()` 之后的 `finish()` 仍返回 `cancelled`。
5. **`stop_reason` 归一化**：仅当原因为普通结束（`stop` / `none`）且存在工具调用时归一化为 `tool_calls`（`with_tool_calls`）；被 token 上限截断的工具调用保持 `length`。四个协议一致。
6. **`timeout_policy::total`** 覆盖整个请求（含重试与退避）。
7. **线程安全**：流使用 `concurrent_channel`，可在多线程 `io_context` 上使用；`dispatch_all()` 以原子计数汇合，取消向上传播。
8. **`sync_wait(io_context&, task)`** 重载允许复用调用方的 `io_context`，从而复用连接池。
9. **`model_handle::with_defaults`** 改为逐字段合并，与 `client_view::with_defaults` 一致。
10. **`proto::openai_chat::choice_delta::tool_calls`** 的元素类型为 `tool_call_delta{index, id, name, arguments_delta}`，以保留线格式中的 `index`。
11. **参数映射单一来源**：`defaults_to_native(request_defaults, endpoint)` 同时服务原生视图与统一层；`top_k`、OpenRouter 路由扩展、`reasoning.effort = none`（Anthropic 发送 `thinking: {type: disabled}`）在两层上行为一致。
12. **Chat 推理回传**：新增 `protocol_dialect::chat_replay_reasoning`（默认 false）；原生 `chat_message::reasoning` 非空时总是发送。
13. **错误分类**：HTTP 2xx 响应体内的错误按其中的数字 `code` 分类；超过 `max_response_bytes` 统一为 `error_kind::protocol`。
14. **其他**：`protocol_kind` 可通过 `llm::custom_protocol(id)` 取得用户自定义值；`client` 直接持有 `shared_ptr<detail::client_core>`（取消 `client::impl`）；`parse_stop_reason` 去掉未使用的 protocol 形参。

---

## 1. 目标与范围

### 1.1 支持的协议与能力

完整支持以下四个主流 LLM 协议，且每个协议同时提供**原生协议 API（100% 协议保真）**与**统一抽象 API（跨协议无缝切换）**：

1. **OpenAI Chat Completions API**（`POST {base}/chat/completions`）
2. **OpenAI Responses API**（`POST {base}/responses`）
3. **Anthropic Messages API**（`POST {base}/messages`）
4. **Google Gemini API**（`POST {base}/models/{model}:generateContent` 与 `:streamGenerateContent?alt=sse`）

每个协议必须完整支持：
- 文本对话、系统指令、多轮历史（含思考链签名/加密态无损回传）
- 多模态输入（图像 URL / Base64 / 本地文件 / File ID、音频、文档/PDF）
- 工具调用（Function Calling 定义、强类型 JSON Schema、Tool Choice、并行调用、多轮工具结果回传，含错误标记与多模态工具结果）
- 结构化输出（`json_object` / `json_schema` / Gemini `responseMimeType` + `responseJsonSchema`）
- 推理/思考模式（OpenAI `reasoning_effort` / `reasoning`、Anthropic `thinking` + `signature` / `redacted_thinking`、Gemini `thinkingConfig` + `thoughtSignature`）
- 异步非流式调用与异步流式调用（Pull-based 带背压可取消流 + Push-based 便捷重载）
- 持久化默认参数与非持久化单次参数的清晰分层继承与覆盖
- OpenRouter 网关全兼容（支持通过同一 `OPENROUTER_API_KEY` 实测 `/chat/completions`、`/responses`、`/messages` 及路由/插件特性）

### 1.2 明确非目标（Out of Scope）

以下接口不在本版本范围内，不要过度设计：
- OpenAI Realtime WebSocket API、Audio TTS/Transcription、Embeddings、Images Generation、Batch、Files 上传管理
- 内置 Agent 规划循环框架（本库可提供可选的轻量 `conversation` 与 `tool_registry` 助手，但不强制接管用户的执行循环）
- HTTP/2 与 HTTP/3（传输层基于 Boost.Beast HTTP/1.1 + Keep-Alive 连接池，通过 `http_transport` 抽象保留替换能力）

---

## 2. 现有实现问题诊断

当前工作区代码（`include/llm/*`、`src/*`）仅能完成最小可用 demo，存在以下十项必须彻底重构的结构性问题：

| 编号 | 所在位置 | 问题描述 | 重构方向 |
| :--- | :--- | :--- | :--- |
| **D1** | `include/llm/types.hpp` | **「伪统一」不对称抽象**：输入硬塞进单一 `completion_request`（`generation_options` 同时存在 `max_tokens`/`max_completion_tokens`/`max_output_tokens` 三个含义重叠字段，顶层混杂 Responses 专属的 `previous_response_id`/`store`），输出却拆成互不兼容的 `chat_response`/`responses_response`/`messages_response`，导致既不能跨协议复用业务代码，又无法无损使用各协议原生特性。 | 建立**统一层（Unified）+ 原生层（Native）**双层完整接口；统一层输入输出均统一，原生层 100% 忠实于各官方协议。 |
| **D2** | `include/llm/types.hpp` | **Fat Struct 反模式**：`response_output_item`、`message_block`、`stream_event`、`image_part` 把互斥字段全堆在一个结构体里，靠 `kind`/`type` 枚举区分有效字段，非法状态完全可表示，调用方被迫写脆弱的 `switch` 与字段猜测。 | 所有多态内容块、图片来源、鉴权方案、流式事件、原生协议项全部用 `std::variant`（ADT）建模，提供 `llm::match`。 |
| **D3** | `include/llm/config.hpp`, `client.hpp`, `src/client.cpp` | **Provider 与 Protocol 强耦合**：`enum class provider` 硬编码认证头和方言逻辑；`client` 为每个协议复制两份几乎完全相同的协程方法（`chat`/`responses`/`messages`），包含大量复制粘贴的重试循环与 SSE 装配代码（`post_once` 甚至存在两个完全相同的 `if/else` 分支）；不支持动态路径模板（Gemini 的 `/models/{model}:generateContent`）与自定义鉴权。 | 将 **Endpoint/Auth**、**Wire Protocol**、**Transport/Policy**、**Model Handle** 四维正交解耦；统一执行管线只写一份。 |
| **D4** | `include/llm/client.hpp`, `types.hpp` | **缺少 Google Gemini 协议支持**：当前完全未实现 Gemini `generateContent` / `streamGenerateContent` 协议。 | 完整实现 Gemini 原生协议层与统一层适配器（含 `x-goog-api-key`、`thoughtSignature`、`functionResponse.name` 等规范细节）。 |
| **D5** | `include/llm/client.hpp`, `types.hpp` | **流式接口简陋**：仅提供同步 `void(stream_event const&)` 回调，无法在消费事件时 `co_await` 异步 I/O，无背压控制，无法优雅提前停止或取消；`chat_stream_parser` 忽略 `choice.index`，多候选流式会串台。 | 以 **Pull-based `response_stream`**（基于有界 Asio channel，支持 `co_await next()`、`cancel()`、`co_await finish()`）为主接口，保留 Push-based（支持同步/协程与 `stream_control::stop_stream`）便捷重载；完整隔离多候选状态。 |
| **D6** | `include/llm/types.hpp`, `src/protocol.cpp` | **多轮推理状态与工具语义丢失**：`message` 仅有 `std::string reasoning`，丢弃 Anthropic `thinking.signature` / `redacted_thinking`、OpenAI Responses `reasoning.encrypted_content` / `id`、Gemini `thoughtSignature`；`tool_result` 丢弃 `tool_name`（Gemini 必填）、`is_error` 和多模态工具输出；无法直接把响应消息原样追加进多轮历史。 | `content_part` 统一用于输入与输出，`reasoning_part` / `tool_call_part` / `tool_result_part` 完整承载上述字段，`history.push_back(resp.message)` 实现无损回放。 |
| **D7** | `include/llm/client.hpp`, `config.hpp` | **缺少持久化与非持久化参数分层**：所有生成参数每次必须重填，无法在 `client` 或 `model_handle` 上持久化默认参数（如 `max_tokens`、`temperature`、`system`、`reasoning`、协议扩展选项），也无法在单次调用时临时覆盖或显式清除继承的默认值。 | 设计三层参数继承与覆盖机制：`Client Persistent Defaults` -> `ModelHandle/View Persistent Defaults` -> `Per-Call Ephemeral Request`，支持字段级合并与显式 `unset` 清除。 |
| **D8** | `include/llm/types.hpp` | **裸字符串 JSON 难以使用且双重编解码**：公共头充斥 `parameters_json`、`schema_json`、`extra_body_json`、`raw_json`，调用方难以构建和读取结构化 JSON。 | 公共层直接采用 `nlohmann::json`（`llm::json`）并配套强类型 `llm::schema::builder`；内部热路径全部采用 `yyjson` 解析与序列化。 |
| **D9** | `src/http.cpp` | **传输层隐患与性能瓶颈**：(1) 硬编码 `Connection: close`，无 Keep-Alive 连接池，多轮调用每次重新 TCP+TLS 握手；(2) `beast::http::buffer_body` 在响应体超过 16 KiB 时 `async_read_some` 会返回 `http::error::need_buffer`，当前直接用 `use_awaitable` 会被当异常抛出导致长响应/长流中断；(3) `async_resolve` 无超时控制；(4) 不支持代理与 gzip 解压；(5) `make_http_request` 抛 `std::invalid_argument` 被误归类为 `error_kind::transport`。 | 重写 `beast_transport`：引入线程安全的 HTTP/1.1 Keep-Alive 连接池与脏连接透明重连、正确处理 `http::error::need_buffer`、DNS/连接/首字节/流空闲/总超时全覆盖、支持 HTTP CONNECT 代理与 gzip 解压、原生传递 Asio cancellation slot。 |
| **D10** | `src/sse.cpp`, `src/client.cpp` | **SSE 解析不合规且错误被吞掉**：`client.cpp` 从未检查 `sse.failed()`；`sse_parser` 未处理独立 `\r` 换行与 UTF-8 BOM，未解析 `retry:` 字段，存在死代码 `event_ = "message"; event_.clear();`。 | 按 WHATWG EventSource 规范重写增量 `sse_parser`，错误显式向上传播，统一处理 OpenRouter 注释帧与 data-only 事件。 |

---

## 3. 核心设计原则

1. **四维正交解耦**：`endpoint`（去哪、怎么鉴权、方言微调）、`protocol`（怎么编解码 JSON 与 SSE）、`transport/policy`（怎么走网络、连接池、超时、重试、钩子）、`request/response`（业务数据）彼此独立组合，杜绝 `if (provider == ...)` 散布在协议实现中。
2. **双层完整调用面，单份协议真相**：
   - **Native Protocol Layer**：四个独立命名空间（`llm::proto::openai_chat`、`llm::proto::openai_responses`、`llm::proto::anthropic`、`llm::proto::gemini`），数据结构 100% 映射官方 REST / SSE 规范，无损暴露全部协议特性。
   - **Unified Layer**：提供跨四协议一致的 `generate_request` / `response` / `response_stream` / `model_handle`。Unified Layer 在内部直接转换并复用 Native Protocol Layer 的线编码器、解码器与 SSE 状态机，保证**同一协议逻辑只维护一份**。
3. **非法状态不可表示（ADT 优先）**：凡是互斥状态（图片来源、鉴权方式、内容块类型、流事件类型、Responses Input/Output Item、Anthropic Content Block、Gemini Part）必须使用 `std::variant`，禁止用「大结构体 + kind 枚举」。
4. **错误是值，异常仅用于不可恢复错误**：所有可预期失败（配置错误、校验错误、网络/TLS/超时、HTTP 4xx/5xx、JSON 解码失败、流中断、取消）均通过 `llm::result<T> = std::expected<T, llm::error>` 返回。
5. **零隐式魔法，严格忠实协议**：不默默替用户猜测或伪造关键协议必填字段（例如 Anthropic Messages 缺失 `max_tokens` 时，必须**在发包前直接返回 `error_kind::invalid_request` 校验错误**，除非用户显式在客户端持久化默认值或单次请求中传入）。
6. **公共易用性与内部高性能兼顾**：公共 API 使用 `nlohmann::json`（`using json = nlohmann::json;`）降低接入心智成本并无缝对接 `libqqbot`；所有内部 HTTP 报文的序列化与反序列化、SSE 增量块解析均使用 **`yyjson`**，避免 `nlohmann::json` 解析慢及 `localeconv()` 线程安全隐患。
7. **Modern C++26 惯用法**：善用 `std::expected`、`std::variant`、`std::move_only_function`、C++23/26 deducing `this`（消除 `&`/`&&` 重复重载）、designated initializers、C++20 concepts 与 `boost::asio::awaitable` 协程。

---

## 4. 依赖与构建系统规范

### 4.1 依赖清单与可见性

| 依赖 | 版本 | CMake 链接可见性 | 获取方式 | 用途 |
| :--- | :--- | :--- | :--- | :--- |
| **Boost (`asio`)** | `1.92.0` | `PUBLIC` | `FetchContent`（与 `libqqbot` 保持相同版本与 SHA256） | 公共协程 `llm::task<T>`、取消槽、executor、有界异步 channel |
| **Boost (`beast`)** | `1.92.0` | `PRIVATE` | 同上 | HTTP/1.1 客户端、TLS 流、Keep-Alive 连接池、`buffer_body` 流式读取 |
| **OpenSSL** | 系统安装 | `PRIVATE` | `find_package(OpenSSL REQUIRED)` | TLS 1.2/1.3、SNI、主机名证书校验 |
| **Threads** | 系统安装 | `PRIVATE` | `find_package(Threads REQUIRED)` | 线程原语 |
| **nlohmann/json** | `3.12.0` | `PUBLIC` | `find_package(nlohmann_json QUIET)`，缺失时 `FetchContent` | 公共 API 的 `llm::json` 值类型（Schema、工具参数、扩展体、原始 payload） |
| **yyjson** | `0.12.0` | `PRIVATE` | `find_package(yyjson QUIET)`，缺失时 `FetchContent` (`https://github.com/ibireme/yyjson/archive/refs/tags/0.12.0.tar.gz`) | **内部热路径 JSON 解析与序列化**（所有 HTTP body 与 SSE chunk） |
| **ZLIB** | 系统安装（可选） | `PRIVATE` | `find_package(ZLIB QUIET)` | 非流式响应的 `gzip`/`deflate` 自动解压；缺失时定义 `LLM_HAS_ZLIB=0` 降级 |

> **关键约束（`nlohmann::json` 与 `yyjson` 分工规范）**：
> 1. 公共头文件仅通过 `<llm/json.hpp>` 暴露 `namespace llm { using json = nlohmann::json; }`。
> 2. 在 `src/` 中，**禁止**使用 `nlohmann::json::parse()` 或 `nlohmann::json::dump()` 处理网络报文与 SSE 分片。必须统一经由 `src/detail/yyjson_codec.hpp`：
>    - 解析网络响应 / SSE `data:` 行：调用 `yyjson_read_opts(...)`（线程安全、无 `localeconv()` 依赖、零拷贝字符串视图读取）直接提取字段填充 C++ struct；仅当字段类型为 `llm::json`（如 `raw_response`、`raw_part.payload`、`tool_use.input`、`functionCall.args`）时，才通过 `detail::yyjson_to_nlohmann(yyjson_val*)` 转换该子树。
>    - 序列化请求报文：使用 `yyjson_mut_doc` 构造完整请求 JSON，遇到用户传入的 `llm::json` 字段（如 `tool.parameters`、`extra_body`）时通过 `detail::nlohmann_to_yyjson(yyjson_mut_doc*, llm::json const&)` 写入，最后用 `yyjson_mut_write_opts(...)` 一次性输出紧凑 UTF-8 `std::string`。
>    - 流式 SSE 场景中，除非用户开启 `capture_raw_events = true`，否则**不**构造 `raw_json` / `nlohmann::json` 副本，确保高频 token 到达时零不必要分配。

### 4.2 推荐目录结构

```text
libllm/
├── CMakeLists.txt
├── CMakePresets.json
├── SPEC.md
├── README.md
├── include/llm/
│   ├── llm.hpp                      # 聚合入口头文件
│   ├── async.hpp                    # task<T>, sync_wait, 取消辅助
│   ├── error.hpp                    # error_kind, error, result<T>
│   ├── json.hpp                     # using json = nlohmann::json; + 便捷辅助
│   ├── schema.hpp                   # llm::schema::builder 强类型 Schema 构造器
│   ├── visit.hpp                    # overloaded, llm::match
│   ├── transport.hpp                # http_request/response, pool/tls/proxy_config, http_transport
│   ├── policy.hpp                   # timeout_policy, retry_policy, observer
│   ├── endpoint.hpp                 # protocol_kind, auth_scheme, protocol_dialect, endpoint
│   ├── types.hpp                    # 统一内容块 ADT, message, tool, defaults, request, response
│   ├── stream.hpp                   # stream_event ADT, stream_control, response_stream
│   ├── client.hpp                   # client_options, client, model_handle
│   ├── conversation.hpp             # 可选轻量多轮对话值类型助手
│   ├── tools.hpp                    # 可选工具注册与并行分发助手
│   └── protocol/
│       ├── adapter.hpp              # protocol_adapter, stream_decoder 扩展点
│       ├── openai_chat.hpp          # Native OpenAI Chat Completions API
│       ├── openai_responses.hpp     # Native OpenAI Responses API
│       ├── anthropic.hpp            # Native Anthropic Messages API
│       └── gemini.hpp               # Native Google Gemini API
├── src/
│   ├── detail/
│   │   ├── yyjson_codec.hpp/.cpp    # yyjson RAII 封装 + nlohmann 双向转换 + 安全提取器
│   │   ├── url.hpp/.cpp             # RFC 3986 URL 解析、query 合并与百分号编码
│   │   ├── base64.hpp/.cpp          # Base64 编解码与 MIME 推断
│   │   ├── zlib_codec.hpp/.cpp      # gzip/deflate 流式解压（受 LLM_HAS_ZLIB 保护）
│   │   ├── sse_parser.hpp/.cpp      # WHATWG EventSource 增量解析器
│   │   ├── connection_pool.hpp/.cpp # HTTP/1.1 Keep-Alive TLS/TCP 连接池
│   │   ├── http_error.hpp/.cpp      # HTTP 状态码、供应商错误体、Retry-After 解析
│   │   ├── pipeline.hpp/.cpp        # 统一请求执行、鉴权注入、重试、背压流驱动引擎
│   │   └── defaults_merge.hpp/.cpp  # 三层持久化/非持久化参数合并引擎
│   ├── transport_beast.cpp          # Beast + OpenSSL + Proxy + Pool + Cancellation 实现
│   ├── error.cpp
│   ├── schema.cpp
│   ├── endpoint.cpp
│   ├── types.cpp
│   ├── stream.cpp
│   ├── client.cpp
│   ├── conversation.cpp
│   ├── tools.cpp
│   └── protocol/
│       ├── openai_chat.cpp          # Native 编解码 + SSE 状态机 + Unified Adapter
│       ├── openai_responses.cpp     # Native 编解码 + SSE 状态机 + Unified Adapter
│       ├── anthropic.cpp            # Native 编解码 + SSE 状态机 + Unified Adapter
│       └── gemini.cpp               # Native 编解码 + SSE 状态机 + Unified Adapter
├── examples/
│   ├── unified_basic.cpp            # 统一层多协议、流式、图片、工具调用示例
│   └── native_protocols.cpp         # 四大原生协议直接调用示例
└── tests/
    ├── test_framework.hpp           # 轻量零依赖测试断言宏（兼容 CTest）
    ├── fake_transport.hpp/.cpp      # 可脚本化分块传输模拟（支持超时/错误/分片 SSE）
    ├── test_core.cpp                # yyjson、URL、SSE、参数继承与 unset 合并、错误/重试测试
    ├── test_openai_chat.cpp         # Chat Completions Native + Unified 契约测试
    ├── test_openai_responses.cpp    # Responses Native + Unified 契约测试
    ├── test_anthropic.cpp           # Anthropic Messages Native + Unified 契约测试
    ├── test_gemini.cpp              # Gemini Native + Unified 契约测试
    ├── test_transport_pool.cpp      # 本地 loopback TCP 测试 Keep-Alive 复用、脏连接重连、取消、>16KiB body
    └── e2e_openrouter.cpp           # OpenRouter 真实 E2E（+ 可选 GEMINI_API_KEY 原生 E2E）
```

### 4.3 编译选项与 CMake 约束

- `CMAKE_CXX_STANDARD 26`、`CMAKE_CXX_STANDARD_REQUIRED ON`、`CMAKE_CXX_EXTENSIONS OFF`
- 库目标编译警告：`-Wall -Wextra -Wpedantic -Wconversion -Wshadow -Wno-missing-field-initializers -Wno-deprecated-declarations`（所有 `src/` 与 `include/` 在 GCC 16 Debug 与 Release Preset 下必须 **0 warning**）。
- CMake Target 命名：库目标 `llm`，别名 `llm::llm`；提供完整的 `install()` 与 `llmConfig.cmake` 导出支持。
- `yyjson` 为 C 代码，`project(libllm VERSION 0.2.0 LANGUAGES C CXX)` 必须启用 `C` 语言，并在 CMake 中设置 `YYJSON_BUILD_TESTS OFF`、`YYJSON_INSTALL OFF`。

---

## 5. 总体架构与运行时模型

### 5.1 三层架构图

```mermaid
flowchart TB
    subgraph L3["Layer 3: Unified Surface"]
        Client["llm::client"]
        Handle["llm::model_handle"]
        Conv["llm::conversation"]
        Tools["llm::tool_registry"]
        UStream["llm::response_stream"]
    end

    subgraph L2["Layer 2: Native Protocols"]
        Chat["proto::openai_chat"]
        Resp["proto::openai_responses"]
        Anth["proto::anthropic"]
        Gem["proto::gemini"]
    end

    subgraph L1["Layer 1: Core Pipeline & Infra"]
        Merge["defaults_merge"]
        Pipe["detail::pipeline"]
        SSE["detail::sse_parser"]
        YY["detail::yyjson_codec"]
        Pool["beast_transport + pool"]
    end

    Client --> Handle
    Handle --> Merge
    Merge --> Chat & Resp & Anth & Gem
    Client -.->|native view| Chat & Resp & Anth & Gem
    Chat & Resp & Anth & Gem --> Pipe
    Pipe --> SSE & YY
    Pipe --> Pool
    Pipe --> UStream
```

### 5.2 请求执行与流式背压数据流

```mermaid
sequenceDiagram
    participant App as Caller Coroutine
    participant Pipe as detail::pipeline
    participant Pool as beast_transport
    participant SSE as sse_parser + decoder
    participant Chan as bounded channel

    App->>Pipe: co_await model.stream(req)
    Pipe->>Pipe: merge(client, model, req) + validate
    Pipe->>Pipe: encode request via yyjson
    Pipe->>App: return response_stream (producer spawned on same executor)
    Note over Pipe,Pool: Producer runs lazily/concurrently with backpressure
    Pipe->>Pool: execute(http_req, async_on_chunk)
    Pool-->>SSE: chunk bytes (16 KiB buffer)
    SSE-->>Chan: co_await chan.async_send(event)
    App->>Chan: co_await stream.next()
    Chan-->>App: stream_event
    Note over App,Pool: If channel full (default cap=64), socket read pauses (backpressure)
    App->>Pipe: co_await stream.finish()
    Pipe-->>App: result<response> (full aggregated message + usage)
```

> **重要设计点（流式背压与连接池归还）**：
> - `http_transport::execute_stream` 接收**协程分块消费者**（或由 `beast_transport` 内部通过异步拉取驱动），使当 `response_stream` 的有界 `asio::experimental::channel`（默认容量 64）满时，底层 `http::async_read_some` 自然暂停，不会无限缓冲到内存。
> - 一旦用户在流未读完时调用 `stream.cancel()` 或直接销毁 `response_stream`，`response_stream` 的析构函数立即向生产协程发射 `asio::cancellation_type::terminal`，关闭该连接（**不**放回连接池，防止半截响应污染后续请求）并回收协程帧。
> - 只有完整读完响应体且服务端未返回 `Connection: close` 的健康连接，才会被放回 Keep-Alive 连接池。

### 5.3 线程安全与生命周期不变量

1. **`llm::client` 完全线程安全**：
   - 可被多个协程与多个工作线程并发调用 `generate()`、`stream()`、`model()` 以及原生视图方法。
   - 持久化默认参数通过 `std::atomic<std::shared_ptr<const request_defaults>>`（或 `std::shared_mutex` 保护的 `std::shared_ptr<const request_defaults>` 快照）存储：读路径仅获取一次不可变 `shared_ptr` 快照，几乎无锁竞争；写路径（`set_defaults` / `update_defaults`）采用 Copy-On-Write 替换快照，**不影响已经发出或正在流式读取的在途请求**。
   - `client` 内部通过 `std::shared_ptr<impl>` 持有共享状态（`http_transport`、连接池、`ssl::context`、协议注册表、持久化默认配置快照）。`model_handle` 和原生 `client_view` 均持有该 `std::shared_ptr<impl>`，因此即使外层 `client` 对象被移动或提前销毁，已派生的 `model_handle` 与在途 `response_stream` 仍保持内存安全、绝无悬空指针。
2. **`model_handle` 与原生 `client_view` 为不可变值语义句柄**：
   - 调用 `.with_max_tokens(...)` / `.with_defaults(...)` 返回新的（或右值移动后的）句柄，不修改其他副本，可跨协程自由按值拷贝传递。
3. **Executor 亲和性**：
   - `client` 不私自创建后台线程，所有异步操作均在调用方协程当前的 `boost::asio::this_coro::executor` 上执行（与 `libqqbot` 保持一致）。
   - 若用户需要同步阻塞调用，使用 `<llm/async.hpp>` 提供的 `llm::sync_wait(task)`。

---

## 6. 持久化参数与非持久化参数分层系统

### 6.1 需求语义

实际业务中，调用方经常需要：
- **持久化参数（Persistent）**：
  - **Client 级**：全局默认配置（例如所有请求默认 `max_tokens = 2048`、`timeout.first_byte = 30s`、`openrouter.provider_routing`、`extra_headers`）。支持在构造时传入，也支持运行期通过 `client.set_defaults(...)` / `client.update_defaults(...)` 动态热更新。
  - **ModelHandle / Native View 级**：绑定到某个具体模型或角色预设的持久化参数（例如「代码助手模型」默认 `system = "..."`, `temperature = 0.1`, `max_tokens = 4096`, `tools = {...}`），可反复复用数十上百次调用而无需每次重复填写。
- **非持久化参数（Ephemeral / Per-Call）**：
  - 每次调用 `generate(req)` / `stream(req)` 时在 `req` 中显式传入的参数，**仅对当前这一次调用生效**，绝不污染 `client` 或 `model_handle` 的持久化配置。
- **显式清除继承（Explicit Unset）**：
  - 当持久化默认配置设置了某个参数（例如 `temperature = 0.7`），但某一次非持久化调用指向了一个禁止 `temperature` 的推理模型（如 GPT-5 系列或 Claude Thinking），单次调用必须能够显式清除继承的该字段，而不是被迫关闭全部继承！

### 6.2 `param<T>`（三态参数包装器）或 `clear_fields` 设计

为了同时保证**designated initializers 的极简写法**与**显式清除继承的能力**，采用轻量 `llm::param<T>` 模板（可隐式从 `T`、`std::nullopt_t`、`llm::unset_t` 构造）：

```cpp
namespace llm {

struct unset_t {
  explicit constexpr unset_t() = default;
};
inline constexpr unset_t unset{};

/// 三态参数：
/// - inherited : 未指定，继承上一层持久化配置（默认态）
/// - value     : 显式指定值，覆盖上一层
/// - cleared   : 显式清除（llm::unset），即使上一层设置了值，最终请求中也不发送该字段
template <class T>
class param {
 public:
  enum class state : std::uint8_t { inherited, value, cleared };

  constexpr param() noexcept = default;
  constexpr param(std::nullopt_t) noexcept : state_(state::inherited) {}
  constexpr param(unset_t) noexcept : state_(state::cleared) {}

  template <class U = T>
    requires (!std::same_as<std::remove_cvref_t<U>, param> &&
              !std::same_as<std::remove_cvref_t<U>, unset_t> &&
              !std::same_as<std::remove_cvref_t<U>, std::nullopt_t> &&
              std::constructible_from<T, U>)
  constexpr param(U&& v) : state_(state::value), value_(std::forward<U>(v)) {}

  [[nodiscard]] constexpr bool is_inherited() const noexcept { return state_ == state::inherited; }
  [[nodiscard]] constexpr bool is_cleared() const noexcept { return state_ == state::cleared; }
  [[nodiscard]] constexpr bool has_value() const noexcept { return state_ == state::value; }
  [[nodiscard]] constexpr T const& value() const& { return *value_; }
  [[nodiscard]] constexpr T& value() & { return *value_; }
  [[nodiscard]] constexpr T&& value() && { return std::move(*value_); }
  [[nodiscard]] constexpr std::optional<T> const& as_optional() const noexcept { return value_; }

  /// 合并：rhs 优先级高于 lhs
  [[nodiscard]] static param merge(param const& base, param const& over) {
    if (over.is_inherited()) return base;
    if (over.is_cleared()) return param{unset};
    return over;
  }

  /// 落盘为最终可选值（cleared 与 inherited 均变为 std::nullopt）
  [[nodiscard]] std::optional<T> resolve() const {
    return has_value() ? value_ : std::nullopt;
  }

 private:
  state state_ = state::inherited;
  std::optional<T> value_;
};

} // namespace llm
```

**看看使用体验有多优雅**：
```cpp
// 1. Client 持久化默认参数
client.update_defaults([](llm::request_defaults& d) {
  d.options.max_tokens = 2048;
  d.options.temperature = 0.7;
});

// 2. ModelHandle 持久化参数（覆盖 max_tokens，继承 temperature）
auto writer = client.model(or_ep, llm::protocol_kind::openai_responses, "openai/gpt-5-mini")
                  .with_max_tokens(4096)
                  .with_system("You are a technical writer.");

// 3. 单次非持久化调用：覆盖 max_tokens=512，且显式清除 temperature（不发送给推理模型）
auto resp = co_await writer.generate({
    .messages = { llm::msg::user("Summarize C++26.") },
    .options = {
        .max_tokens = 512,
        .temperature = llm::unset, // 显式清除从 client 继承的 0.7！
    },
});
// 本次生效：max_tokens=512, temperature=<未发送>, system="You are a technical writer."
// 下一次调用 writer.generate({.messages = ...}) 依然生效 max_tokens=4096, temperature=0.7！
```

### 6.3 确定性合并规则表（`Client -> ModelHandle -> Per-Call`）

若单次请求设置了 `req.inherit_defaults = false`，则跳过 `Client` 与 `ModelHandle` 的全部持久化默认参数（仅保留 `endpoint` 自身的基础 URL、鉴权与 `default_headers`）。否则严格按以下规则从低到高合并：

| 字段类别 | 涉及字段 | 合并规则 |
| :--- | :--- | :--- |
| **三态标量 `param<T>`** | `model`, `system`, `max_tokens`, `temperature`, `top_p`, `top_k`, `frequency_penalty`, `presence_penalty`, `seed`, `parallel_tool_calls`, `user`, `format`, `choice`, `timeout`, `retry` | `param::merge(base, over)`：`over` 为 `value` 则覆盖，`over` 为 `unset` 则清除，`over` 为 `inherited` 则保留 `base`。 |
| **嵌套选项结构体** | `reasoning`, `openai_chat`, `openai_responses`, `anthropic`, `gemini`, `openrouter` | **逐字段递归合并**（内部每个字段也是 `param<T>`），不会整块覆盖！例如 Client 设置 `openrouter.provider_routing`，单次请求设置 `openrouter.plugins`，最终两者同时生效。 |
| **列表替换型** | `stop`, `tools`, `openai_responses.include`, `anthropic.beta_headers`, `gemini.safety_settings`, `openrouter.fallback_models`, `openrouter.plugins` | 用 `param<std::vector<...>>` 表示：未设置则继承，设置了（含空 vector 或 `llm::unset`）则**整体替换/清除**，绝不静默拼接以免意外累积。 |
| **HTTP Header** | `endpoint.default_headers` -> `client.defaults.extra_headers` -> `model.defaults.extra_headers` -> `req.extra_headers` | 按顺序合并，**大小写不敏感按 Header 名覆盖**（后层同名 Header 替换前层）；若值为空且前层同名存在，可选择删除或由 `unset_headers` 指定。 |
| **JSON 扩展体 `extra_body`** | `param<json>`（必须是 JSON object） | 若下层是 `unset` 则清除；若均为 JSON object 则做**浅层键合并（顶层 key 覆盖，若单次请求某 key 设为 `nullptr` 则视协议需要或支持深度合并——规范规定：按顶层 key 合并，嵌套 object 递归合并，数组与标量直接覆盖）**。 |
| **对话消息 `messages`** | `req.messages` | **始终为非持久化**，仅来自单次请求（需要持久化历史请使用 `llm::conversation`）。 |

### 6.4 Native Protocol 视图的持久化/非持久化参数支持

每个原生协议的 `client_view`（例如 `proto::openai_responses::client_view`）同样支持绑定持久化默认值：
- `view.with_default_headers(...)`、`view.with_timeout(...)`、`view.with_retry(...)`
- `view.with_default_request(native_request_defaults)`（例如给 `openai_responses::client_view` 持久化 `model`、`max_output_tokens`、`instructions`、`store`、`reasoning`；给 `anthropic::client_view` 持久化 `model`、`max_tokens`、`system`；给 `gemini::client_view` 持久化 `system_instruction`、`generation_config`、`safety_settings`）。
- 每次调用 `view.create(req)` 时，将持久化默认值与单次 `req` 按同样的 `param<T>` 规则合并后编码发送。

---

## 7. 完整公共接口规范（C++26 Headers）

> 以下给出全部公共头文件的精确定义。实现时必须保持命名空间、类型名、枚举值、成员名与方法签名完全一致。

### 7.1 `include/llm/async.hpp`

```cpp
#pragma once

#include <boost/asio/awaitable.hpp>
#include <boost/asio/cancellation_signal.hpp>
#include <boost/asio/co_spawn.hpp>
#include <boost/asio/detached.hpp>
#include <boost/asio/io_context.hpp>

#include <exception>
#include <optional>
#include <utility>

namespace llm {

template <class T = void>
using task = boost::asio::awaitable<T>;

/// 在独立 io_context 上同步运行协程（用于 CLI、单元测试、同步程序）。
/// 服务端程序应在自身 io_context/executor 上直接 co_await。
template <class T>
[[nodiscard]] T sync_wait(task<T> work);

void sync_wait(task<void> work);

} // namespace llm
```

### 7.2 `include/llm/error.hpp`

```cpp
#pragma once

#include <chrono>
#include <expected>
#include <optional>
#include <string>
#include <string_view>

namespace llm {

enum class error_kind {
  // 客户端本地错误（不可重试）
  invalid_config,      // endpoint/base_url/api_key/retry 参数非法
  invalid_request,     // 必填字段缺失（如 Anthropic 缺失 max_tokens、Gemini tool_result 缺失 name、空 model 等）
  unsupported_feature, // 当前协议不支持请求中显式要求的特性
  serialization,       // JSON 编码或输入校验失败

  // 网络与传输层错误
  dns,                 // DNS 解析失败
  connect,             // TCP 连接或代理 CONNECT 失败
  tls,                 // TLS 握手或证书校验失败
  timeout,             // 连接/首字节/流空闲/总超时
  cancelled,           // 调用方主动取消（cancellation_slot 或 stream.cancel）
  transport,           // 其他底层 I/O 错（连接重置、对端早断）

  // HTTP 与供应商 API 错误
  authentication,      // 401
  permission,          // 403
  not_found,           // 404
  bad_request,         // 400 / 422
  quota_exceeded,      // 402（如 OpenRouter 余额不足）
  rate_limited,        // 429
  server,              // 500 / 502 / 503 / 504
  overloaded,          // 529（Anthropic overloaded）
  http_status,         // 其他非 2xx HTTP 状态码

  // 协议解码与内容错误
  decode,              // JSON 或 SSE 语法损坏
  protocol,            // 响应违反协议约定（如超 max_response_bytes、缺关键字段、流未完成即断开）
  content_filtered,    // Prompt/响应被安全策略拦截（如 Gemini promptFeedback.blockReason）
  unknown,
};

[[nodiscard]] std::string_view to_string(error_kind kind) noexcept;

struct error {
  error_kind kind = error_kind::unknown;
  std::string message;                         // 脱敏后的可读错误说明（严禁包含 API Key）
  int http_status = 0;                         // 0 表示未收到 HTTP 响应
  std::string vendor_code;                     // 供应商错误码/类型，如 "rate_limit_error", "overloaded_error"
  std::string vendor_param;                    // 报错涉及的参数名（如有）
  std::string request_id;                      // x-request-id / request-id / cf-ray 等排障 ID
  std::string body_snippet;                    // 截断至 8 KiB 的响应体片段
  std::optional<std::chrono::milliseconds> retry_after;

  [[nodiscard]] bool retryable() const noexcept;
};

template <class T>
using result = std::expected<T, error>;

} // namespace llm
```

**`error::retryable()` 精确定义**：当且仅当 `kind` 为 `dns`、`connect`、`timeout`、`transport`、`rate_limited`、`server`、`overloaded` 或 `http_status == 408 || http_status == 409` 时返回 `true`；`cancelled`、`authentication`、`permission`、`quota_exceeded`、`bad_request`、`invalid_request`、`invalid_config`、`unsupported_feature`、`tls` 均返回 `false`。

### 7.3 `include/llm/json.hpp`, `include/llm/schema.hpp`, `include/llm/visit.hpp`

```cpp
// include/llm/json.hpp
#pragma once

#include <llm/error.hpp>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>

namespace llm {

using json = nlohmann::json;

/// 使用内部 yyjson 解析字符串为 llm::json（线程安全、无 locale 依赖）
[[nodiscard]] result<json> parse_json(std::string_view text);

/// 使用内部 yyjson 序列化 llm::json 为紧凑 UTF-8 JSON 字符串
[[nodiscard]] std::string dump_json(json const& value, bool pretty = false);

} // namespace llm
```

```cpp
// include/llm/schema.hpp
#pragma once

#include <llm/json.hpp>
#include <initializer_list>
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
    for (auto v : vals) arr.push_back(std::string{v});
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

} // namespace llm::schema
```

```cpp
// include/llm/visit.hpp
#pragma once

#include <utility>
#include <variant>

namespace llm {

template <class... Ts>
struct overloaded : Ts... {
  using Ts::operator()...;
};

template <class Variant, class... Visitors>
decltype(auto) match(Variant&& var, Visitors&&... visitors) {
  return std::visit(overloaded{std::forward<Visitors>(visitors)...},
                    std::forward<Variant>(var));
}

} // namespace llm
```

### 7.4 `include/llm/transport.hpp` 与 `include/llm/policy.hpp`

```cpp
// include/llm/policy.hpp
#pragma once

#include <llm/error.hpp>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace llm {

enum class protocol_kind;

struct timeout_policy {
  std::chrono::milliseconds connect{15'000};
  std::chrono::milliseconds first_byte{120'000};
  std::chrono::milliseconds stream_idle{120'000};
  std::optional<std::chrono::milliseconds> total; // 可选整体硬上限
};

struct retry_policy {
  int max_retries = 2;
  std::chrono::milliseconds initial_delay{250};
  std::chrono::milliseconds max_delay{8'000};
  std::chrono::milliseconds max_retry_after{60'000};
  double backoff_multiplier = 2.0;
  bool jitter = true;
};

struct observe_request_info {
  protocol_kind protocol;
  std::string model;
  std::string url_redacted; // 必须剥离敏感 query 参数（如 ?key=）
  bool streaming = false;
  int attempt = 0;
};

struct observe_response_info {
  protocol_kind protocol;
  std::string model;
  int http_status = 0;
  std::string request_id;
  std::chrono::milliseconds elapsed{0};
  std::optional<std::chrono::milliseconds> ttft; // Time To First Token/Event
  std::optional<error> err;
};

/// 轻量可观测性钩子（不得阻塞事件循环）
class observer {
 public:
  virtual ~observer() = default;
  virtual void on_request_start(observe_request_info const&) {}
  virtual void on_attempt_start(observe_request_info const&) {}
  virtual void on_attempt_end(observe_response_info const&) {}
  virtual void on_request_end(observe_response_info const&) {}
};

} // namespace llm
```

```cpp
// include/llm/transport.hpp
#pragma once

#include <llm/async.hpp>
#include <llm/error.hpp>
#include <llm/policy.hpp>

#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace llm {

struct http_header {
  std::string name;
  std::string value;
};

struct http_query_param {
  std::string name;
  std::string value;
};

struct http_request {
  std::string method = "POST";
  std::string url; // 已包含合并后的 query 参数
  std::vector<http_header> headers;
  std::string body;
  timeout_policy timeouts;
  std::size_t max_response_bytes = 64U * 1024U * 1024U;
  bool expect_stream = false;
  bool accept_gzip = true;
};

struct http_response_head {
  int status = 0;
  std::string reason;
  std::vector<http_header> headers;

  [[nodiscard]] std::string_view header(std::string_view name) const noexcept;
};

struct http_response {
  http_response_head head;
  std::string body;

  [[nodiscard]] int status() const noexcept { return head.status; }
  [[nodiscard]] std::string_view header(std::string_view name) const noexcept {
    return head.header(name);
  }
};

/// 异步分块回调：返回 false 表示请求传输层立刻中止当前流读取（背压/早停）。
/// 注意：当回调返回 coroutine 时，传输层必须 co_await 它后再继续读下一块，从而形成真实背压。
using http_stream_sink =
    std::move_only_function<task<bool>(std::string_view chunk)>;

struct pool_config {
  bool keep_alive = true;
  std::size_t max_idle_per_host = 8;
  std::size_t max_total_idle = 64;
  std::chrono::seconds idle_ttl{60};
};

struct tls_config {
  bool verify_peer = true;
  std::string ca_cert_file;
  std::string ca_cert_dir;
};

struct proxy_config {
  bool use_environment = true; // 读取 HTTPS_PROXY / HTTP_PROXY / NO_PROXY
  std::string https_proxy;
  std::string http_proxy;
  std::string no_proxy;
};

class http_transport {
 public:
  virtual ~http_transport() = default;

  /// 非流式请求：返回完整响应头与响应体（已自动解压 gzip）
  [[nodiscard]] virtual task<result<http_response>> execute(
      http_request request) = 0;

  /// 流式请求：
  /// - 若响应为 2xx 且为事件流，调用 on_head 后逐块 co_await on_chunk；最终返回的 body 为空。
  /// - 若响应非 2xx 或非流式 JSON（如错误回包或非流式回退），读完整 body 返回在 http_response.body 中。
  [[nodiscard]] virtual task<result<http_response>> execute_stream(
      http_request request,
      std::move_only_function<void(http_response_head const&)> on_head,
      http_stream_sink on_chunk) = 0;
};

[[nodiscard]] std::shared_ptr<http_transport> make_beast_transport(
    pool_config pool = {},
    tls_config tls = {},
    proxy_config proxy = {});

} // namespace llm
```

### 7.5 `include/llm/endpoint.hpp`

```cpp
#pragma once

#include <llm/async.hpp>
#include <llm/error.hpp>
#include <llm/transport.hpp>

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace llm {

enum class protocol_kind {
  openai_chat,
  openai_responses,
  anthropic,
  gemini,
};

[[nodiscard]] std::string_view to_string(protocol_kind kind) noexcept;

namespace auth {
struct none {};
struct bearer { std::string token; };
struct header { std::string name; std::string value; };
struct query_param { std::string name; std::string value; };
struct dynamic {
  std::shared_ptr<std::move_only_function<task<result<header>>()>> provider;
};
} // namespace auth

using auth_scheme = std::variant<
    auth::none, auth::bearer, auth::header, auth::query_param, auth::dynamic>;

/// 协议方言开关（显式建模网关微差异，杜绝代码里硬编码 provider 分支）
struct protocol_dialect {
  bool responses_stateless_default = false;   // OpenRouter Responses 默认发送 store=false
  bool responses_accept_done_sentinel = true; // 接受 Responses SSE 末尾的 data: [DONE]
  bool chat_send_stream_include_usage = true; // Chat 流式发送 stream_options.include_usage=true
  bool chat_prefer_max_completion_tokens = true; // true: 发 max_completion_tokens; false: 发 legacy max_tokens
  bool gemini_use_json_schema_field = true;   // true: 发 parametersJsonSchema/responseJsonSchema; false: 发 legacy parameters/responseSchema
  bool openrouter_extensions = false;         // 允许映射 openrouter 专属字段（models/provider/plugins）
};

struct endpoint {
  std::string base_url;
  protocol_kind default_protocol = protocol_kind::openai_chat;
  auth_scheme auth = auth::none{};
  std::vector<http_header> default_headers;
  std::vector<http_query_param> default_query;
  protocol_dialect dialect;

  /// OpenRouter: https://openrouter.ai/api/v1, Bearer auth,
  /// 支持 openai_chat / openai_responses / anthropic 三种协议
  [[nodiscard]] static endpoint openrouter(std::string api_key);

  /// OpenAI 官方: https://api.openai.com/v1, Bearer auth, 默认 openai_responses
  [[nodiscard]] static endpoint openai(std::string api_key);

  /// Anthropic 官方: https://api.anthropic.com/v1, x-api-key + anthropic-version
  [[nodiscard]] static endpoint anthropic(std::string api_key,
                                          std::string version = "2023-06-01");

  /// Google AI Studio Gemini: https://generativelanguage.googleapis.com/v1beta, x-goog-api-key
  [[nodiscard]] static endpoint gemini(std::string api_key);

  /// 任意 OpenAI 兼容网关（vLLM / Ollama / DeepSeek / Groq / LiteLLM 等）
  [[nodiscard]] static endpoint openai_compatible(std::string base_url,
                                                  std::string api_key = {});

  template <class Self>
  auto&& with_protocol(this Self&& self, protocol_kind p) noexcept {
    self.default_protocol = p;
    return std::forward<Self>(self);
  }

  template <class Self>
  auto&& with_base_url(this Self&& self, std::string url) {
    self.base_url = std::move(url);
    return std::forward<Self>(self);
  }

  template <class Self>
  auto&& with_auth(this Self&& self, auth_scheme scheme) {
    self.auth = std::move(scheme);
    return std::forward<Self>(self);
  }

  template <class Self>
  auto&& with_header(this Self&& self, std::string name, std::string value) {
    self.default_headers.push_back({std::move(name), std::move(value)});
    return std::forward<Self>(self);
  }

  template <class Self>
  auto&& with_query(this Self&& self, std::string name, std::string value) {
    self.default_query.push_back({std::move(name), std::move(value)});
    return std::forward<Self>(self);
  }

  template <class Self>
  auto&& with_openrouter_app(this Self&& self,
                             std::string referer,
                             std::string title = {}) {
    if (!referer.empty()) self.default_headers.push_back({"HTTP-Referer", std::move(referer)});
    if (!title.empty()) self.default_headers.push_back({"X-OpenRouter-Title", std::move(title)});
    return std::forward<Self>(self);
  }
};

} // namespace llm
```

### 7.6 `include/llm/types.hpp`（Unified Layer 核心模型与参数分层）

```cpp
#pragma once

#include <llm/endpoint.hpp>
#include <llm/error.hpp>
#include <llm/json.hpp>
#include <llm/policy.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace llm {

// ===========================================================================
// 1. 三态参数包装器（支持持久化默认继承、单次覆盖与显式 unset 清除）
// ===========================================================================

struct unset_t { explicit constexpr unset_t() = default; };
inline constexpr unset_t unset{};

template <class T>
class param {
 public:
  enum class state : std::uint8_t { inherited, value, cleared };

  constexpr param() noexcept = default;
  constexpr param(std::nullopt_t) noexcept : state_(state::inherited) {}
  constexpr param(unset_t) noexcept : state_(state::cleared) {}

  template <class U = T>
    requires (!std::same_as<std::remove_cvref_t<U>, param> &&
              !std::same_as<std::remove_cvref_t<U>, unset_t> &&
              !std::same_as<std::remove_cvref_t<U>, std::nullopt_t> &&
              std::constructible_from<T, U>)
  constexpr param(U&& v) : state_(state::value), value_(std::forward<U>(v)) {}

  [[nodiscard]] constexpr bool is_inherited() const noexcept { return state_ == state::inherited; }
  [[nodiscard]] constexpr bool is_cleared() const noexcept { return state_ == state::cleared; }
  [[nodiscard]] constexpr bool has_value() const noexcept { return state_ == state::value; }
  [[nodiscard]] constexpr T const& value() const& { return *value_; }
  [[nodiscard]] constexpr T& value() & { return *value_; }
  [[nodiscard]] constexpr T&& value() && { return std::move(*value_); }
  [[nodiscard]] std::optional<T> resolve() const { return has_value() ? value_ : std::nullopt; }

  [[nodiscard]] static param merge(param const& base, param const& over) {
    if (over.is_inherited()) return base;
    if (over.is_cleared()) return param{unset};
    return over;
  }

 private:
  state state_ = state::inherited;
  std::optional<T> value_;
};

// ===========================================================================
// 2. 基础枚举
// ===========================================================================

enum class role { system, developer, user, assistant, tool };
[[nodiscard]] std::string_view to_string(role value) noexcept;

enum class image_detail { automatic, low, high, original };
[[nodiscard]] std::string_view to_string(image_detail value) noexcept;

enum class stop_reason {
  none,
  stop,           // Chat "stop" / Responses "completed" / Anthropic "end_turn" / Gemini "STOP"
  length,         // Chat "length" / Responses "max_output_tokens" / Anthropic "max_tokens" / Gemini "MAX_TOKENS"
  tool_calls,     // Chat "tool_calls" / Responses function_call / Anthropic "tool_use" / Gemini functionCall
  stop_sequence,  // Anthropic "stop_sequence"
  content_filter, // Chat "content_filter" / Responses "content_filter" / Gemini "SAFETY"/"PROHIBITED_CONTENT"
  refusal,        // Anthropic "refusal" / OpenAI refusal
  pause_turn,     // Anthropic "pause_turn"
  error,
  other,
};
[[nodiscard]] std::string_view to_string(stop_reason value) noexcept;

enum class reasoning_effort { none, minimal, low, medium, high, xhigh };
[[nodiscard]] std::string_view to_string(reasoning_effort value) noexcept;

// ===========================================================================
// 3. 统一内容块 ADT（输入与输出共用，支持无损多轮回放）
// ===========================================================================

struct text_part {
  std::string text;
};

struct image_part {
  struct url_source     { std::string url; };
  struct base64_source  { std::string media_type; std::string data; };
  struct file_id_source { std::string file_id; };

  std::variant<url_source, base64_source, file_id_source> source;
  image_detail detail = image_detail::automatic;
};

struct audio_part {
  struct base64_source  { std::string format; std::string data; }; // "wav", "mp3", "ogg"...
  struct file_id_source { std::string file_id; };

  std::variant<base64_source, file_id_source> source;
};

struct document_part {
  struct url_source     { std::string url; };
  struct base64_source  { std::string media_type; std::string data; };
  struct file_id_source { std::string file_id; };

  std::variant<url_source, base64_source, file_id_source> source;
  std::string filename;
};

struct reasoning_part {
  std::string text;               // 可读思考内容或摘要
  std::string signature;          // Anthropic thinking.signature 或 Gemini thoughtSignature
  std::string encrypted_content;  // OpenAI Responses reasoning.encrypted_content
  std::string id;                 // OpenAI Responses rs_... item id
  bool redacted = false;          // Anthropic redacted_thinking（此时密文存在 signature 中）
};

struct tool_call_part {
  std::string id;
  std::string name;
  std::string arguments_json;     // 合法 JSON 对象文本
  std::string thought_signature;  // Gemini 附着在 functionCall part 上的签名

  [[nodiscard]] result<json> parse_arguments() const;
};

using tool_result_item = std::variant<text_part, image_part, json>;

struct tool_result_part {
  std::string call_id;
  std::string tool_name;          // Gemini functionResponse 必填；其余协议可选透传
  std::vector<tool_result_item> content;
  bool is_error = false;
};

struct refusal_part {
  std::string refusal;
};

struct raw_part {
  protocol_kind protocol = protocol_kind::openai_chat;
  std::string type;
  json payload;
};

using content_part = std::variant<
    text_part,
    image_part,
    audio_part,
    document_part,
    reasoning_part,
    tool_call_part,
    tool_result_part,
    refusal_part,
    raw_part>;

namespace part {
  [[nodiscard]] content_part text(std::string value);
  [[nodiscard]] content_part image_url(std::string url, image_detail d = image_detail::automatic);
  [[nodiscard]] content_part image_base64(std::string media_type, std::string base64_data,
                                          image_detail d = image_detail::automatic);
  [[nodiscard]] content_part image_bytes(std::string media_type, std::span<const std::byte> bytes,
                                         image_detail d = image_detail::automatic);
  [[nodiscard]] result<content_part> image_file(std::filesystem::path const& path,
                                                std::string media_type = {});
  [[nodiscard]] content_part audio_base64(std::string format, std::string base64_data);
  [[nodiscard]] content_part document_base64(std::string media_type, std::string base64_data,
                                             std::string filename = {});
  [[nodiscard]] result<content_part> document_file(std::filesystem::path const& path,
                                                   std::string media_type = {});
  [[nodiscard]] content_part tool_call(std::string id, std::string name, json arguments);
  [[nodiscard]] content_part tool_result(std::string call_id, std::string tool_name,
                                         std::string text, bool is_error = false);
  [[nodiscard]] content_part tool_result(std::string call_id, std::string tool_name,
                                         json structured, bool is_error = false);
} // namespace part

struct message {
  llm::role role = llm::role::user;
  std::vector<content_part> parts;
  std::string name;
};

namespace msg {
  [[nodiscard]] message system(std::string text);
  [[nodiscard]] message developer(std::string text);
  [[nodiscard]] message user(std::string text);
  [[nodiscard]] message user(std::initializer_list<content_part> parts);
  [[nodiscard]] message user(std::vector<content_part> parts);
  [[nodiscard]] message assistant(std::string text);
  [[nodiscard]] message assistant(std::vector<content_part> parts);
  [[nodiscard]] message tool_result(std::string call_id, std::string tool_name,
                                    std::string output, bool is_error = false);
  [[nodiscard]] message tool_result(std::string call_id, std::string tool_name,
                                    json output, bool is_error = false);
} // namespace msg

// ===========================================================================
// 4. 工具与结构化输出定义
// ===========================================================================

struct tool {
  std::string name;
  std::string description;
  json parameters = json{{"type", "object"}, {"properties", json::object()}};
  std::optional<bool> strict;
};

struct tool_choice {
  struct automatic {};
  struct none {};
  struct required {};
  struct named { std::string name; };

  std::variant<automatic, none, required, named> value = automatic{};

  [[nodiscard]] static tool_choice auto_mode() { return {automatic{}}; }
  [[nodiscard]] static tool_choice none_mode() { return {none{}}; }
  [[nodiscard]] static tool_choice required_mode() { return {required{}}; }
  [[nodiscard]] static tool_choice function(std::string name) { return {named{std::move(name)}}; }
};

struct response_format {
  struct plain_text {};
  struct json_object {};
  struct json_schema {
    std::string name;
    json schema;
    std::string description;
    bool strict = true;
  };

  std::variant<plain_text, json_object, json_schema> value = plain_text{};

  [[nodiscard]] static response_format text() { return {plain_text{}}; }
  [[nodiscard]] static response_format json_mode() { return {json_object{}}; }
  [[nodiscard]] static response_format schema(std::string name, json s, bool strict = true) {
    return {json_schema{std::move(name), std::move(s), {}, strict}};
  }
};

// ===========================================================================
// 5. 生成参数、强类型协议扩展槽与持久化默认配置
// ===========================================================================

struct reasoning_options {
  param<reasoning_effort> effort;
  param<std::int32_t> budget_tokens;   // Anthropic budget_tokens / Gemini thinkingBudget
  param<bool> include_thoughts;        // Gemini includeThoughts / Responses reasoning.summary
};

struct openai_chat_options {
  param<std::int32_t> n;
  param<bool> logprobs;
  param<std::int32_t> top_logprobs;
  param<std::string> service_tier;
  param<bool> store;
  param<std::string> prediction_text;
};

struct openai_responses_options {
  param<std::string> previous_response_id;
  param<std::string> conversation_id;
  param<bool> store;
  param<std::string> truncation;            // "auto" | "disabled"
  param<std::vector<std::string>> include;  // e.g. {"reasoning.encrypted_content"}
  param<bool> background;
};

struct anthropic_options {
  param<bool> cache_system;                 // 为 system 块添加 cache_control: ephemeral
  param<bool> cache_tools;                  // 为最后一个 tool 添加 cache_control: ephemeral
  param<std::vector<std::string>> beta_headers;
};

struct gemini_safety_setting {
  std::string category;                     // e.g. "HARM_CATEGORY_HARASSMENT"
  std::string threshold;                    // e.g. "BLOCK_ONLY_HIGH"
};

struct gemini_options {
  param<std::string> cached_content;
  param<std::int32_t> candidate_count;
  param<std::vector<gemini_safety_setting>> safety_settings;
  param<std::vector<std::string>> response_modalities;
};

struct openrouter_options {
  param<std::vector<std::string>> fallback_models;
  param<json> provider_routing;             // OpenRouter `provider` 对象
  param<std::vector<json>> plugins;         // OpenRouter `plugins` 数组
};

struct generate_options {
  param<std::int32_t> max_tokens;           // 统一输出上限，自动映射到各协议标准字段
  param<double> temperature;
  param<double> top_p;
  param<std::int32_t> top_k;
  param<double> frequency_penalty;
  param<double> presence_penalty;
  param<std::int32_t> seed;
  param<bool> parallel_tool_calls;
  param<std::vector<std::string>> stop;
  param<std::string> user;
  param<response_format> format;

  reasoning_options reasoning;
  openai_chat_options openai_chat;
  openai_responses_options openai_responses;
  anthropic_options anthropic;
  gemini_options gemini;
  openrouter_options openrouter;

  param<json> extra_body;                   // 必须是 JSON Object
  param<bool> capture_raw_response;         // 默认 true（非流式）/ false（流式热路径省内存）
};

/// 持久化默认配置（可用于 client 或 model_handle）
struct request_defaults {
  param<std::string> model;
  param<std::string> system;
  param<std::vector<tool>> tools;
  param<tool_choice> choice;
  generate_options options;
  std::vector<http_header> extra_headers;
  param<timeout_policy> timeout;
  param<retry_policy> retry;
};

/// 单次调用请求（非持久化，默认继承 client + model_handle 的持久化配置）
struct generate_request {
  param<std::string> model;
  param<std::string> system;
  std::vector<message> messages;            // 始终为本次调用独占
  param<std::vector<tool>> tools;
  param<tool_choice> choice;
  generate_options options;
  std::vector<http_header> extra_headers;
  param<timeout_policy> timeout;
  param<retry_policy> retry;

  /// false 时忽略所有上层持久化默认值，仅使用本次请求字段
  bool inherit_defaults = true;
};

// ===========================================================================
// 6. 统一响应与用量
// ===========================================================================

struct token_usage {
  std::int64_t input_tokens = 0;
  std::int64_t output_tokens = 0;
  std::int64_t total_tokens = 0;
  std::int64_t cache_read_tokens = 0;
  std::int64_t cache_write_tokens = 0;
  std::int64_t reasoning_tokens = 0;
  std::optional<double> cost_usd;
};

struct response {
  std::string id;
  std::string model;
  protocol_kind protocol = protocol_kind::openai_chat;

  llm::message message;                     // 主回复消息，可直接 push_back 进多轮 history
  std::vector<llm::message> alternatives;   // 多候选（n > 1 / candidateCount > 1）的其余消息

  stop_reason finish_reason = stop_reason::none;
  std::string native_finish_reason;
  token_usage usage;

  std::string request_id;
  std::optional<json> raw_response;

  [[nodiscard]] std::string text() const;
  [[nodiscard]] std::string reasoning_text() const;
  [[nodiscard]] std::vector<tool_call_part const*> tool_calls() const;
  [[nodiscard]] bool has_tool_calls() const noexcept;
};

} // namespace llm
```

### 7.7 `include/llm/stream.hpp`

```cpp
#pragma once

#include <llm/async.hpp>
#include <llm/error.hpp>
#include <llm/types.hpp>

#include <concepts>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <variant>

namespace llm {

namespace stream_events {
struct message_start   { std::string response_id; std::string model; };
struct text_delta      { std::size_t choice_index = 0; std::size_t part_index = 0; std::string delta; };
struct reasoning_delta { std::size_t choice_index = 0; std::size_t part_index = 0; std::string delta; std::string signature_delta; };
struct tool_call_start { std::size_t choice_index = 0; std::size_t part_index = 0; std::string id; std::string name; std::string thought_signature; };
struct tool_call_delta { std::size_t choice_index = 0; std::size_t part_index = 0; std::string id; std::string arguments_delta; };
struct tool_call_done  { std::size_t choice_index = 0; std::size_t part_index = 0; tool_call_part call; };
struct refusal_delta   { std::size_t choice_index = 0; std::size_t part_index = 0; std::string delta; };
struct usage_update    { token_usage usage; };
struct message_finish  { std::size_t choice_index = 0; stop_reason reason = stop_reason::none; std::string native_reason; };
struct vendor_event    { std::string type; json payload; };
} // namespace stream_events

using stream_event = std::variant<
    stream_events::message_start,
    stream_events::text_delta,
    stream_events::reasoning_delta,
    stream_events::tool_call_start,
    stream_events::tool_call_delta,
    stream_events::tool_call_done,
    stream_events::refusal_delta,
    stream_events::usage_update,
    stream_events::message_finish,
    stream_events::vendor_event>;

enum class stream_control { continue_stream, stop_stream };

template <class F, class Event = stream_event>
concept stream_handler =
    requires(F& f, Event const& ev) { { f(ev) } -> std::same_as<void>; } ||
    requires(F& f, Event const& ev) { { f(ev) } -> std::same_as<stream_control>; } ||
    requires(F& f, Event const& ev) { { f(ev) } -> std::same_as<task<void>>; } ||
    requires(F& f, Event const& ev) { { f(ev) } -> std::same_as<task<stream_control>>; };

/// 通用拉取式异步流模板（同时用于 Unified response_stream 与四大 Native 协议的流式返回！）
template <class Event, class FinalResponse>
class async_stream {
 public:
  struct state;
  explicit async_stream(std::shared_ptr<state> st) noexcept;
  async_stream(async_stream&&) noexcept;
  async_stream& operator=(async_stream&&) noexcept;
  async_stream(async_stream const&) = delete;
  ~async_stream();

  /// 拉取下一个事件；流结束或发生错误返回 std::nullopt
  [[nodiscard]] task<std::optional<Event>> next();

  /// 主动取消底层 HTTP 流（线程/协程安全、幂等）
  void cancel() noexcept;

  /// 等待流完全结束并返回聚合后的完整响应（若出错返回 error）
  [[nodiscard]] task<result<FinalResponse>> finish();

  /// 消费全部剩余事件并收集最终响应
  template <stream_handler<Event> F>
  [[nodiscard]] task<result<FinalResponse>> collect(F&& handler);

 private:
  std::shared_ptr<state> state_;
};

using response_stream = async_stream<stream_event, response>;

} // namespace llm
```

> **架构亮点与链接约定**：将 `async_stream<Event, FinalResponse>` 模板化后，Unified Layer 的 `response_stream` 与四大 Native Layer 的流式接口（`chat_stream`、`responses_stream`、`messages_stream`、`gemini_stream`）共享完全一致的 Pull 背压、取消语义、资源回收与 `collect()` / `finish()` 体验。
> `async_stream<Event, FinalResponse>` 的核心状态（`boost::asio::experimental::channel<void(boost::system::error_code, std::optional<Event>)>`、`std::optional<result<FinalResponse>>`、`boost::asio::cancellation_signal`）直接以 header-only 方式实现在 `<llm/stream.hpp>` 中（仅依赖已公开的 `Boost::asio`），避免模板显式实例化遗漏导致的链接错误。

### 7.8 `include/llm/protocol/adapter.hpp`（协议扩展点）

```cpp
#pragma once

#include <llm/endpoint.hpp>
#include <llm/error.hpp>
#include <llm/stream.hpp>
#include <llm/transport.hpp>
#include <llm/types.hpp>

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace llm {

struct encoded_wire_request {
  std::string method = "POST";
  std::string path;                        // 相对 endpoint.base_url，如 "/chat/completions" 或 "/models/gemini-2.5-flash:generateContent"
  std::vector<http_query_param> query;     // 如 Gemini 流式的 {"alt", "sse"}
  std::vector<http_header> headers;        // 协议特定头（如 anthropic-beta）
  std::string body;                        // 由 yyjson 序列化后的紧凑 UTF-8 JSON
};

/// 协议流式解码器接口（每次流式尝试创建一个独立实例）
class stream_decoder {
 public:
  using event_emitter = std::move_only_function<task<bool>(stream_event)>;
  virtual ~stream_decoder() = default;

  /// 处理单条 SSE 事件；内部通过 co_await emit(...) 输出 0..N 个统一事件，返回 false 表示调用方要求早停
  [[nodiscard]] virtual task<result<bool>> on_sse_event(
      std::string_view event_name,
      std::string_view data,
      event_emitter& emit) = 0;

  /// 流结束时聚合完整 response（若期间出错或协议不完整返回 error）
  [[nodiscard]] virtual result<response> finish(std::string_view request_id) = 0;
};

/// 协议适配器抽象（Unified Layer 通过它驱动四种内置协议与自定义协议）
class protocol_adapter {
 public:
  virtual ~protocol_adapter() = default;

  [[nodiscard]] virtual protocol_kind kind() const noexcept = 0;

  /// 将已合并持久化默认值后的最终 generate_request 校验并编码为 wire 请求
  [[nodiscard]] virtual result<encoded_wire_request> encode_request(
      generate_request const& effective_req,
      endpoint const& ep,
      bool stream) const = 0;

  /// 解析非流式完整响应体（内部使用 yyjson）
  [[nodiscard]] virtual result<response> decode_response(
      std::string_view body,
      std::string_view request_id,
      bool capture_raw) const = 0;

  /// 创建本次流式尝试的 SSE 解码状态机
  [[nodiscard]] virtual std::unique_ptr<stream_decoder> make_stream_decoder(
      endpoint const& ep,
      bool capture_raw) const = 0;
};

} // namespace llm
```

### 7.9 四大 Native Protocol 原生头文件规范

> **Native `client_view` 持久化/非持久化参数统一约定**：
> 四个原生协议的 `client_view` 均持有 `client` 内部的 `std::shared_ptr<client::impl>` 与目标 `endpoint`，并可携带该视图专属的持久化默认参数（例如 `request_defaults`，类型为对应原生协议的 `request` 子集，所有可持久化字段均采用 `llm::param<T>`）：
> - `view.with_defaults(native_defaults)`：返回绑定了持久化默认参数的新视图（不可变值语义）。
> - 每次调用 `view.create(req)` / `view.create_stream(req)` 时，合并顺序为：`client` 级传输默认（`timeout`/`retry`/`extra_headers`）-> `view` 级持久化默认参数（含 `model`、`max_output_tokens`/`max_tokens`、`instructions`/`system`、`reasoning` 等）-> 单次 `req` 非持久化参数（`req.inherit_defaults == false` 时跳过前两层，支持 `llm::unset` 清除单个字段）。

#### (A) `include/llm/protocol/openai_chat.hpp`
- **命名空间**：`llm::proto::openai_chat`
- **完整原生请求 `request`**：
  - `param<std::string> model`、`std::vector<chat_message> messages`（`chat_message` 支持 `role`、`content` 变体 `std::variant<std::monostate, std::string, std::vector<content_part>>`、`name`、`tool_calls`、`tool_call_id`、`refusal`）
  - `param<std::int32_t> max_tokens`、`param<std::int32_t> max_completion_tokens`
  - `param<double> temperature`, `top_p`, `frequency_penalty`, `presence_penalty`
  - `param<std::int32_t> n`, `seed`, `top_logprobs`、`param<bool> logprobs`, `parallel_tool_calls`, `store`
  - `param<std::vector<std::string>> stop`、`param<std::string> user`, `reasoning_effort`, `service_tier`
  - `param<std::vector<tool>> tools`、`param<tool_choice> choice`、`param<response_format> format`
  - `param<json> prediction`, `logit_bias`, `metadata`, `extra_body`
  - `std::vector<http_header> extra_headers`、`param<timeout_policy> timeout`、`param<retry_policy> retry`、`bool inherit_defaults = true`
- **完整原生响应 `response`**：
  - `id`, `object`, `created`, `model`, `system_fingerprint`, `service_tier`
  - `std::vector<choice> choices`（每项含 `index`, `chat_message message`, `finish_reason`, `native_finish_reason`, `std::optional<json> logprobs`）
  - `usage`（含 `prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_tokens_details`, `completion_tokens_details`, `cost`）
  - `request_id`, `std::optional<json> raw`
- **原生流式块 `chunk`**（`chat_stream = async_stream<chunk, response>`）：
  - `id`, `model`, `created`, `system_fingerprint`, `std::vector<choice_delta> choices`, `std::optional<usage> usage`, `std::optional<json> raw`
- **`client_view`**：
  - `create(request) -> task<result<response>>`
  - `create_stream(request) -> task<result<chat_stream>>`
  - `create_stream(request, handler) -> task<result<response>>`
  - `with_defaults(request_defaults) -> client_view`（持久化原生默认参数）

#### (B) `include/llm/protocol/openai_responses.hpp`
- **命名空间**：`llm::proto::openai_responses`
- **完整原生 Input Item ADT（`input_item` `std::variant`）**：
  - `message_item`（`role`, `std::vector<input_content>` 含 `input_text`, `input_image{url|file_id, detail}`, `input_file{file_id|file_data|file_url, filename}`, `output_text`, `refusal`）
  - `function_call_item`（`id`, `call_id`, `name`, `arguments`, `status`）
  - `function_call_output_item`（`call_id`, `std::variant<std::string, std::vector<input_content>> output`, `status`）
  - `reasoning_item`（`id`, `std::vector<summary_text> summary`, `std::string encrypted_content`, `status`）
  - `item_reference_item`（`id`）
  - `raw_item`（`type`, `json payload`，支持未来新 item 类型）
- **完整原生 Tool ADT（`tool_def` `std::variant`）**：
  - `function_tool`（`name`, `description`, `parameters`, `strict`）
  - `web_search_tool`（`type` 默认 `"web_search_preview"`, `search_context_size`, `user_location`）
  - `file_search_tool`（`vector_store_ids`, `max_num_results`）
  - `code_interpreter_tool`（`container`）
  - `mcp_tool`（`server_label`, `server_url`, `headers`, `allowed_tools`, `require_approval`）
  - `raw_tool`（`json payload`）
- **完整原生请求 `request`**：
  - `param<std::string> model`, `instructions`, `previous_response_id`, `conversation`, `truncation`, `service_tier`, `user`
  - `std::variant<std::string, std::vector<input_item>> input`
  - `param<std::int32_t> max_output_tokens`, `max_tool_calls`, `top_logprobs`
  - `param<double> temperature`, `top_p`
  - `param<bool> parallel_tool_calls`, `store`, `background`
  - `param<reasoning_param> reasoning`（`effort`, `summary`）
  - `param<text_config> text`（`format`: `text` / `json_object` / `json_schema`）
  - `param<std::vector<tool_def>> tools`, `param<tool_choice> choice`, `param<std::vector<std::string>> include`, `param<json> metadata`, `extra_body`
  - `extra_headers`, `timeout`, `retry`, `inherit_defaults`
- **完整原生 Output Item ADT（`output_item` `std::variant`）**：
  - `output_message_item`（`id`, `status`, `role`, `std::vector<output_content>` 含 `output_text{text, annotations}` 与 `refusal`）
  - `reasoning_item`（`id`, `status`, `summary`, `encrypted_content`）
  - `function_call_item`（`id`, `call_id`, `name`, `arguments`, `status`）
  - `raw_item`（`type`, `id`, `status`, `json payload` — 覆盖 `web_search_call` / `file_search_call` / `mcp_call` 等）
- **原生响应 `response`**：
  - `id`, `model`, `status`, `created_at`, `incomplete_reason`, `std::optional<json> error_obj`, `std::vector<output_item> output`, `std::string output_text`（便捷聚合）, `usage`, `request_id`, `raw`
- **原生流式事件 `event`（`responses_stream = async_stream<event, response>`）**：
  - 强类型 `std::variant` 覆盖：`response_created`、`response_in_progress`、`response_completed`、`response_incomplete`、`response_failed`、`output_item_added`、`output_item_done`、`content_part_added`、`content_part_done`、`output_text_delta`、`output_text_done`、`refusal_delta`、`reasoning_summary_text_delta`、`reasoning_text_delta`、`function_call_arguments_delta`、`function_call_arguments_done`、`raw_event`
- **`client_view`**：`create` / `create_stream` / `with_defaults`

#### (C) `include/llm/protocol/anthropic.hpp`
- **命名空间**：`llm::proto::anthropic`
- **核心类型**：
  - `cache_control { std::string type = "ephemeral"; std::optional<std::string> ttl; }`
  - `system_block { std::string text; std::optional<cache_control> cache; }`
  - **Content Block ADT（`content_block` `std::variant`）**：
    - `text_block`（`text`, `std::optional<cache_control>`, `std::optional<json> citations`）
    - `image_block`（`std::variant<base64_source, url_source>`, `cache_control`）
    - `document_block`（`std::variant<base64_source, url_source, plain_text_source>`, `title`, `context`, `cache_control`）
    - `thinking_block`（`thinking`, `signature`）
    - `redacted_thinking_block`（`data`）
    - `tool_use_block`（`id`, `name`, `json input`, `cache_control`）
    - `tool_result_block`（`tool_use_id`, `std::variant<std::string, std::vector<tool_result_subblock>> content`, `bool is_error`, `cache_control`）
    - `raw_block`（`type`, `json payload` — 覆盖 `server_tool_use` / `web_search_tool_result` 等）
  - `thinking_config`：`std::variant<thinking_disabled, thinking_enabled{budget_tokens}, thinking_adaptive>`
  - `tool_def`：`name`, `description`, `json input_schema`, `std::optional<cache_control>`, `std::optional<std::string> type`（支持 server tool）
  - `tool_choice`：`auto_choice{disable_parallel}` / `any_choice{disable_parallel}` / `none_choice` / `tool_name_choice{name, disable_parallel}`
- **原生请求 `request`**：
  - `param<std::string> model`、`param<std::int32_t> max_tokens`（**合并后若仍无值，校验阶段直接返回 `error_kind::invalid_request`**）
  - `param<std::variant<std::string, std::vector<system_block>>> system`
  - `std::vector<message> messages`（`role`: `"user"` | `"assistant"`, `std::vector<content_block> content`）
  - `param<double> temperature`, `top_p`、`param<std::int32_t> top_k`、`param<std::vector<std::string>> stop_sequences`
  - `param<std::vector<tool_def>> tools`、`param<tool_choice> choice`、`param<thinking_config> thinking`
  - `param<std::string> metadata_user_id`、`param<std::vector<std::string>> beta_headers`、`param<json> extra_body`
- **原生响应 `response`**：
  - `id`, `type`, `role`, `model`, `std::vector<content_block> content`, `stop_reason`, `stop_sequence`, `usage`（`input_tokens`, `output_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`）, `request_id`, `raw`
- **原生流式事件 `event`（`messages_stream = async_stream<event, response>`）**：
  - 严格 `std::variant`：`message_start`、`content_block_start`、`content_block_delta`（`text_delta` / `input_json_delta` / `thinking_delta` / `signature_delta`）、`content_block_stop`、`message_delta`、`message_stop`、`ping`、`error_event`、`raw_event`
- **`client_view`**：`create` / `create_stream` / `with_defaults`

#### (D) `include/llm/protocol/gemini.hpp`
- **命名空间**：`llm::proto::gemini`
- **Part ADT（`part` `std::variant`）**：
  - `text_part`（`std::string text`, `bool thought = false`, `std::string thought_signature`）
  - `inline_data_part`（`std::string mime_type`, `std::string data_base64`, `std::string thought_signature`）
  - `file_data_part`（`std::string mime_type`, `std::string file_uri`, `std::string thought_signature`）
  - `function_call_part`（`std::string id`, `std::string name`, `json args`, `std::string thought_signature`）
  - `function_response_part`（`std::string id`, `std::string name`, `json response` — 必须为 JSON object, `std::vector<inline_data_part> parts` 可选多模态响应）
  - `raw_part`（`json payload` — 覆盖 `executableCode` / `codeExecutionResult` 等）
- **核心结构**：
  - `content { std::string role; std::vector<part> parts; }`（`role`: `"user"` 或 `"model"`）
  - `function_declaration { std::string name; std::string description; json parameters_json_schema; }`
  - `tool_def`：`std::variant<function_declarations_tool, google_search_tool, code_execution_tool, url_context_tool, raw_tool>`
  - `tool_config { std::string mode; /* AUTO|ANY|NONE|VALIDATED */ std::vector<std::string> allowed_function_names; }`
  - `thinking_config { param<bool> include_thoughts; param<std::int32_t> thinking_budget; param<std::string> thinking_level; }`
  - `generation_config`：`max_output_tokens`, `temperature`, `top_p`, `top_k`, `candidate_count`, `seed`, `presence_penalty`, `frequency_penalty`, `stop_sequences`, `response_mime_type`, `response_json_schema`, `response_modalities`, `thinking_config`
- **原生请求 `request`**：
  - `param<std::string> model`（用于拼接路径 `/models/{model}:generateContent`；自动规范化：若已带 `models/` 前缀不重复拼接）
  - `param<content> system_instruction`
  - `std::vector<content> contents`
  - `param<std::vector<tool_def>> tools`、`param<tool_config> tool_cfg`
  - `generation_config generation`
  - `param<std::vector<gemini_safety_setting>> safety_settings`
  - `param<std::string> cached_content`
  - `param<json> extra_body`、`extra_headers`、`timeout`、`retry`、`inherit_defaults`
- **原生响应 `response`**：
  - `response_id`, `model_version`
  - `std::vector<candidate> candidates`（`index`, `content`, `finish_reason`, `std::optional<json> safety_ratings`, `std::optional<json> grounding_metadata`, `std::optional<json> citation_metadata`）
  - `std::optional<prompt_feedback> prompt_feedback`（`block_reason`, `safety_ratings`）
  - `usage_metadata`（`prompt_token_count`, `candidates_token_count`, `total_token_count`, `cached_content_token_count`, `thoughts_token_count`）
  - `request_id`, `raw`
- **原生流式（`gemini_stream = async_stream<response, response>`）**：
  - 每个 SSE `data:` 事件解析为一个增量 `response` 块，`finish()` 返回合并全部候选项 `parts`、最终 `finish_reason` 与最新 `usage_metadata` 的完整 `response`。
- **`client_view`**：`generate_content` / `stream_generate_content` / `with_defaults`

### 7.10 `include/llm/client.hpp`

```cpp
#pragma once

#include <llm/async.hpp>
#include <llm/endpoint.hpp>
#include <llm/error.hpp>
#include <llm/policy.hpp>
#include <llm/protocol/adapter.hpp>
#include <llm/protocol/anthropic.hpp>
#include <llm/protocol/gemini.hpp>
#include <llm/protocol/openai_chat.hpp>
#include <llm/protocol/openai_responses.hpp>
#include <llm/stream.hpp>
#include <llm/transport.hpp>
#include <llm/types.hpp>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace llm {

struct client_options {
  retry_policy retry;
  timeout_policy timeouts;
  pool_config pool;
  tls_config tls;
  proxy_config proxy;
  std::string user_agent = "libllm/0.2.0";
  std::size_t max_response_bytes = 64U * 1024U * 1024U;
  std::size_t stream_channel_capacity = 64;
  bool accept_gzip = true;

  /// 客户端级持久化默认参数
  request_defaults defaults;

  /// 可选依赖注入
  std::shared_ptr<http_transport> transport;
  std::shared_ptr<observer> hooks;
};

class model_handle;

class client {
 public:
  explicit client(client_options opts = {});
  explicit client(endpoint default_ep, client_options opts = {});

  client(client&&) noexcept;
  client& operator=(client&&) noexcept;
  client(client const&) = delete;
  client& operator=(client const&) = delete;
  ~client();

  // --- 持久化默认参数管理（线程安全，Copy-On-Write 原子快照，不影响在途请求）---
  [[nodiscard]] std::shared_ptr<const request_defaults> defaults() const noexcept;
  void set_defaults(request_defaults next);
  void update_defaults(std::move_only_function<void(request_defaults&)> mutator);
  void clear_defaults();

  // --- Unified Layer（使用默认 endpoint）---
  [[nodiscard]] task<result<response>> generate(generate_request req) const;
  [[nodiscard]] task<result<response_stream>> stream(generate_request req) const;

  template <stream_handler F>
  [[nodiscard]] task<result<response>> stream(generate_request req, F&& on_event) const;

  // --- Model Handle（轻量值语义，共享连接池，可独立携带持久化默认参数）---
  [[nodiscard]] model_handle model(endpoint ep, protocol_kind proto, std::string model_id) const;
  [[nodiscard]] model_handle model(endpoint ep, std::string model_id) const;
  [[nodiscard]] model_handle model(std::string model_id) const;

  // --- Native Protocol Layer Views（共享同一连接池、重试与观测钩子）---
  [[nodiscard]] proto::openai_chat::client_view      openai_chat(endpoint ep) const;
  [[nodiscard]] proto::openai_responses::client_view openai_responses(endpoint ep) const;
  [[nodiscard]] proto::anthropic::client_view        anthropic(endpoint ep) const;
  [[nodiscard]] proto::gemini::client_view           gemini(endpoint ep) const;

  // 默认 endpoint 快捷视图
  [[nodiscard]] proto::openai_chat::client_view      openai_chat() const;
  [[nodiscard]] proto::openai_responses::client_view openai_responses() const;
  [[nodiscard]] proto::anthropic::client_view        anthropic() const;
  [[nodiscard]] proto::gemini::client_view           gemini() const;

  // --- 可扩展协议注册点 ---
  void register_protocol(protocol_kind kind, std::shared_ptr<protocol_adapter> adapter);

 private:
  struct impl;
  std::shared_ptr<impl> impl_;
  friend class model_handle;
};

/// 轻量不可变模型句柄（支持链式持久化参数配置）
class model_handle {
 public:
  [[nodiscard]] task<result<response>> generate(generate_request req) const;
  [[nodiscard]] task<result<response_stream>> stream(generate_request req) const;

  template <stream_handler F>
  [[nodiscard]] task<result<response>> stream(generate_request req, F&& on_event) const;

  // 持久化配置链式方法（C++26 deducing this，返回新状态或就地移动）
  template <class Self> auto&& with_defaults(this Self&& self, request_defaults d);
  template <class Self> auto&& with_system(this Self&& self, std::string sys);
  template <class Self> auto&& with_max_tokens(this Self&& self, std::int32_t n);
  template <class Self> auto&& with_temperature(this Self&& self, double t);
  template <class Self> auto&& with_tools(this Self&& self, std::vector<tool> ts);
  template <class Self> auto&& with_reasoning(this Self&& self, reasoning_options r);
  template <class Self> auto&& with_header(this Self&& self, std::string name, std::string value);
  template <class Self> auto&& with_timeout(this Self&& self, timeout_policy t);
  template <class Self> auto&& with_retry(this Self&& self, retry_policy r);

  [[nodiscard]] endpoint const& target_endpoint() const noexcept;
  [[nodiscard]] protocol_kind protocol() const noexcept;
  [[nodiscard]] std::string const& model_id() const noexcept;
  [[nodiscard]] request_defaults const& persistent_defaults() const noexcept;
};

} // namespace llm
```

### 7.11 可选高阶助手（`conversation.hpp` 与 `tools.hpp`）

- **`llm::conversation`**（纯值类型，无隐藏 I/O）：
  - 保存 `std::optional<std::string> system_` 与 `std::vector<message> messages_`。
  - 方法：`add_user(...)`、`add_assistant(response const&)`（无损保留 `reasoning_part` 签名与 `tool_call_part`）、`add_tool_result(call_id, tool_name, output, is_error)`、`to_request(generate_options = {}) -> generate_request`、`messages()`、`clear()`。
- **`llm::tool_registry`**（纯工具绑定与调度，不强制绑定代理循环）：
  - `register_tool(tool schema, handler)`：支持同步 `result<json>(json const&)` 或协程 `task<result<json>>(json const&)`。
  - `schemas() const -> std::vector<tool>`。
  - `dispatch(tool_call_part const&) const -> task<message>`（返回可直接追加进对话的 `tool_result` 消息，异常或错误自动设置 `is_error = true`）。
  - `dispatch_all(std::span<tool_call_part const* const>) const -> task<std::vector<message>>`（支持并发执行全部工具调用）。

---

## 8. 四大协议精确线格式与映射规范

> 实现 Agent 必须逐条对照本节编写编码器、解码器与 SSE 状态机，禁止凭记忆简化。

### 8.1 通用校验与鉴权注入规则

1. **发包前本地校验（返回 `error_kind::invalid_config` / `invalid_request`）**：
   - `endpoint.base_url` 非空且能被 `detail::parse_url` 合法解析（仅允许 `http` / `https`）。
   - `model` 在合并持久化默认参数后必须非空（除非 `endpoint.dialect.openrouter_extensions == true` 且调用方显式传了 `openrouter.fallback_models`）。
   - 若使用了 `auth::bearer` / `auth::header` / `auth::query_param`，对应 token/value 不得为空（`auth::none` 允许无密钥，如本地 Ollama）。
   - `extra_body` 存在时必须为 JSON object（`is_object()`）。
   - **Anthropic 协议**：合并后的 `max_tokens` **必须存在且 `> 0`**，否则直接返回 `error_kind::invalid_request`（错误信息明确指出 `"Anthropic Messages API requires max_tokens > 0"`）。
   - **Gemini 协议**：所有 `tool_result_part` 必须具有非空的 `tool_name`，否则返回 `error_kind::invalid_request`。
   - **Header 合法性**：构造 HTTP 请求前校验所有 header name（RFC 7230 token 字符集）与 header value（禁止 `\r` / `\n`），违规返回 `error_kind::invalid_request`（**绝不抛异常**）。
2. **鉴权注入**：
   - `auth::bearer{t}` -> `Authorization: Bearer <t>`
   - `auth::header{n, v}` -> `<n>: <v>`
   - `auth::query_param{n, v}` -> 追加到 URL query（日志与 `observer` 必须把该参数值脱敏为 `***`）
   - `auth::dynamic{fn}` -> 每次尝试前 `co_await (*fn)()` 获取 Header；若失败直接返回该错误。
   - **Anthropic 默认头**：`endpoint::anthropic(key)` 自动添加 `x-api-key: <key>` 与 `anthropic-version: 2023-06-01`；`endpoint::openrouter(key)` 使用 `Authorization: Bearer <key>`，不发送 `x-api-key`。

### 8.2 OpenAI Chat Completions 规范

- **URL**：`POST {base_url}/chat/completions`
- **Unified -> Wire 映射**：
  - `system` 非空时作为首条 `{"role":"system","content":...}` 插入（排在已有消息前）。
  - `message` 映射：
    - 仅含单个 `text_part` 且无其他 part 时，`content` 序列化为纯字符串；否则为数组：
      - `text_part` -> `{"type":"text","text":...}`
      - `image_part` -> `{"type":"image_url","image_url":{"url": <url 或 data:mime;base64,...>, "detail": ...}}`（若 `source` 为 `file_id_source` 返回 `unsupported_feature`）
      - `audio_part` -> `{"type":"input_audio","input_audio":{"data":..., "format":...}}`
      - `document_part` -> `{"type":"file","file":{"file_data":..., "filename":..., "file_id":...}}`
    - `assistant` 消息中的 `tool_call_part` 收集到顶层 `tool_calls: [{"id":..., "type":"function", "function":{"name":..., "arguments":...}}]`；若同时无文本内容，`content` 为 `null`。
    - `tool` 消息（含 `tool_result_part`）拆分为每条 `{ "role": "tool", "tool_call_id": call_id, "content": <text 或 json dump> }`（若 `is_error`，可保留原内容或透传文本）。
  - `max_tokens`：若 `dialect.chat_prefer_max_completion_tokens == true`，发送 `max_completion_tokens`；否则发送 `max_tokens`。（在 Native 层用户可分别精确控制两者。）
  - `reasoning.effort` -> 顶层 `reasoning_effort`；若 `dialect.openrouter_extensions` 且设置了 `budget_tokens` / `include_thoughts`，映射为 OpenRouter 的 `reasoning: {"effort":..., "max_tokens":..., "exclude": !include_thoughts}`。
  - `stream == true` 且 `dialect.chat_send_stream_include_usage == true` -> 发送 `"stream_options": {"include_usage": true}`。
- **Wire -> Unified 响应与流式**：
  - 必须按 `choice.index` 独立维护每个候选的文本、推理内容（兼容 `delta.reasoning`、`delta.reasoning_content`）、refusal、tool_calls（按 `tool_call.index` 拼接 `id`/`name`/`arguments`）与 `finish_reason`！
  - `index == 0` 写入 `response.message`，其余索引按序写入 `response.alternatives`。
  - 遇到 `data: [DONE]` 时，为尚未发出 `tool_call_done` 的工具调用补发 `tool_call_done`，标记流结束。
  - 遇到 HTTP 200 但 JSON 含顶层 `"error"` 对象（OpenRouter 常见行为）时，转换为对应 `llm::error`。

### 8.3 OpenAI Responses 规范

- **URL**：`POST {base_url}/responses`
- **Unified -> Wire 映射**：
  - `system` 字段（以及消息列表中前置的 `role::system`）折叠为顶层 `instructions`；`role::developer` 既可映射为 `{"type":"message","role":"developer",...}` 也可在无 `instructions` 时保留角色语义。
  - `messages` 映射为 `input` 数组：
    - `user` -> `{"type":"message","role":"user","content":[...]}`（`input_text` / `input_image{image_url|file_id, detail}` / `input_file{file_id|file_data|file_url, filename}`）
    - `assistant` -> 按 `parts` 原始顺序拆分为多项 item：
      - `reasoning_part`（只要 `id` 或 `encrypted_content` 非空）-> `{"type":"reasoning","id":...,"summary":[...],"encrypted_content":...}`
      - 连续 `text_part` / `refusal_part` -> `{"type":"message","role":"assistant","content":[{"type":"output_text","text":...} / {"type":"refusal","refusal":...}]}`
      - `tool_call_part` -> `{"type":"function_call","call_id":id,"name":name,"arguments":arguments_json}`
    - `tool` / `tool_result_part` -> `{"type":"function_call_output","call_id":call_id,"output": <string 或 input_content 数组>}`
  - `tools` -> 扁平格式 `{"type":"function","name":...,"description":...,"parameters":...,"strict":...}`。
  - `max_tokens` -> `max_output_tokens`。
  - `format` -> `text.format`（`text` / `json_object` / `json_schema`）。
  - `reasoning` -> `reasoning: {"effort":..., "summary": "auto"}`（若 `include_thoughts == true`）。
  - `store`：若用户显式设置则用用户值；否则若 `dialect.responses_stateless_default == true`（OpenRouter），发送 `"store": false`。
- **SSE 状态机**：
  - 事件类型优先取 SSE `event:` 行；若 `event:` 为空或为默认 `"message"`（OpenRouter 常只发 `data:`），则从 JSON 顶层 `"type"` 字段读取！
  - 若 `dialect.responses_accept_done_sentinel == true`，遇到 `data: [DONE]` 正常结束。
  - 完整处理：
    - `response.created` / `response.in_progress` -> `message_start`
    - `response.output_item.added`（`function_call`）-> 记录 `output_index -> (item_id, call_id, name)` 并发射 `tool_call_start`
    - `response.output_text.delta` -> `text_delta`
    - `response.refusal.delta` -> `refusal_delta`
    - `response.reasoning_summary_text.delta` / `response.reasoning_text.delta` -> `reasoning_delta`
    - `response.function_call_arguments.delta` -> `tool_call_delta`
    - `response.function_call_arguments.done` / `response.output_item.done` -> `tool_call_done`，并捕获最终 `reasoning_item` 的 `encrypted_content` 与 `id`！
    - `response.completed` / `response.incomplete` -> 用最终 `response` 对象刷新 `usage`、`status`、`incomplete_details.reason` 与 `output` 完整性，发射 `usage_update` + `message_finish`。
    - `response.failed` / `error` -> 解析错误对象并失败终止流。

### 8.4 Anthropic Messages 规范

- **URL**：`POST {base_url}/messages`
- **Unified -> Wire 映射**：
  - **强校验**：`max_tokens` 必须存在且 `> 0`，缺失返回 `error_kind::invalid_request`。
  - `system` + 前置 `role::system`/`developer` 文本合并为顶层 `system`；若 `anthropic.cache_system == true`，编码为 `[{"type":"text","text":...,"cache_control":{"type":"ephemeral"}}]`。
  - `messages` 映射：
    - Anthropic 要求仅含 `"user"` 与 `"assistant"` 角色；连续多条 `role::tool`（或 `user` + `tool_result`）自动合并为单条 `role: "user"` 消息，保证严格交替且多工具并发调用结果合法！
    - `image_part`：`base64_source` -> `{"type":"image","source":{"type":"base64","media_type":...,"data":...}}`；`url_source` -> `{"type":"image","source":{"type":"url","url":...}}`。
    - `document_part` -> `{"type":"document","source":{"type":"base64"|"url", ...}}`。
    - `reasoning_part`：`redacted == true` -> `{"type":"redacted_thinking","data":signature}`；否则 -> `{"type":"thinking","thinking":text,"signature":signature}`。
    - `tool_call_part` -> `{"type":"tool_use","id":id,"name":name,"input": <解析为 JSON object>}`（若 `arguments_json` 为空则 `{}`，解析失败返回 `serialization` 错）。
    - `tool_result_part` -> `{"type":"tool_result","tool_use_id":call_id,"is_error":is_error,"content": <string 或 text/image block 数组>}`。
  - `tools` -> `{"name":...,"description":...,"input_schema":...}`；若 `anthropic.cache_tools == true`，给最后一个 tool 附加 `cache_control: {"type":"ephemeral"}`。
  - `tool_choice`：`automatic` -> `{"type":"auto"}`、`required` -> `{"type":"any"}`、`none` -> `{"type":"none"}`、`named{n}` -> `{"type":"tool","name":n}`；若 `parallel_tool_calls == false`，在非 `none` 的 `tool_choice` 中设置 `"disable_parallel_tool_use": true`。
  - `reasoning`：若设置了 `budget_tokens > 0`，发送 `thinking: {"type":"enabled","budget_tokens":N}`；若仅设置 `effort != none`，映射为 `thinking: {"type":"adaptive"}`（或对应 `output_config.effort`）。
  - `stop` -> `stop_sequences`；`user` -> `metadata.user_id`；`anthropic.beta_headers` 合并为逗号分隔的 `anthropic-beta` 请求头。
- **SSE 状态机**：
  - `message_start` -> 记录 `id`, `model`, 初始 `usage`（含 `input_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`），发射 `message_start`。
  - `content_block_start` -> 按 `index` 初始化对应块（`text` / `thinking` / `redacted_thinking` / `tool_use`）；若为 `tool_use` 发射 `tool_call_start`。
  - `content_block_delta` ->
    - `text_delta` -> 追加 `text` 并发射 `text_delta`
    - `thinking_delta` -> 追加 `thinking` 并发射 `reasoning_delta`
    - `signature_delta` -> **追加到对应 `thinking` 块的 `signature`** 并发射 `reasoning_delta`（保留签名以支持多轮回放！）
    - `input_json_delta` -> 追加 `partial_json` 并发射 `tool_call_delta`
  - `content_block_stop` -> 若为 `tool_use`，将累积的 `partial_json`（空串按 `"{}"` 处理）封口并发射 `tool_call_done`。
  - `message_delta` -> 更新 `stop_reason`、`stop_sequence` 与最终 `output_tokens`，发射 `usage_update` + `message_finish`。
  - `message_stop` -> 正常结束流。
  - `ping` -> 忽略（但刷新 `stream_idle` 计时器）。
  - `error` -> 映射 `error.type`（如 `overloaded_error` -> `error_kind::overloaded`）并失败终止。

### 8.5 Google Gemini API 规范

- **URL**：
  - 非流式：`POST {base_url}/models/{model}:generateContent`
  - 流式：`POST {base_url}/models/{model}:streamGenerateContent?alt=sse`
  - 若 `model` 已以 `models/` 开头则不再重复拼接 `models/`；`model` 中的非法路径字符（如 `?`、`#`、空格）必须拒绝或正确转义。
- **鉴权**：`endpoint::gemini(api_key)` 默认通过 `x-goog-api-key: <api_key>` Header 发送（避免密钥进入 URL 日志）；同时允许用户通过 `.with_auth(auth::query_param{"key", api_key})` 或 OAuth `auth::bearer` / `auth::dynamic`（Vertex AI）覆盖。
- **Unified -> Wire 映射**：
  - `system` + 前置 `system`/`developer` 文本 -> `systemInstruction: {"parts":[{"text":...}]}`。
  - `messages` -> `contents[]`：
    - `user` / `tool` -> `role: "user"`（相邻 `tool` 消息自动合并进同一 `user` content 的 `parts` 中）
    - `assistant` -> `role: "model"`
    - `text_part` -> `{"text":...}`
    - `image_part`：`base64_source` -> `{"inlineData":{"mimeType":...,"data":...}}`；`file_id_source` -> `{"fileData":{"fileUri":...}}`；`url_source`：若为 `data:` URI 则拆解为 `inlineData`，若为普通 HTTP(S) URL 则映射为 `fileData.fileUri`（并在非 GCS/File API 场景由服务端决定或透传）。
    - `audio_part` / `document_part` -> `inlineData` / `fileData`。
    - `reasoning_part` -> 若有 `text` 或 `signature`，输出 `{"text": text, "thought": true, "thoughtSignature": signature}`（`signature` 非空时才写 `thoughtSignature`）。
    - `tool_call_part` -> `{"functionCall":{"id": id(非空时), "name": name, "args": <解析为 JSON object>}, "thoughtSignature": thought_signature(非空时)}`。
    - `tool_result_part` -> `{"functionResponse":{"id": call_id(非空时), "name": tool_name, "response": <若内容为单个 JSON object 则直接使用，否则包装为 {"result": ...} 或 {"error": ...}>, "parts": <若含图片等附加多模态项>}}`。
  - `tools` -> `tools: [{"functionDeclarations": [{"name":..., "description":..., "parametersJsonSchema": parameters}]}]`（若 `dialect.gemini_use_json_schema_field == false` 则使用 `parameters`）。
  - `tool_choice` -> `toolConfig.functionCallingConfig`：
    - `automatic` -> `{"mode":"AUTO"}`
    - `none` -> `{"mode":"NONE"}`
    - `required` -> `{"mode":"ANY"}`
    - `named{n}` -> `{"mode":"ANY","allowedFunctionNames":[n]}`
  - `generationConfig`：`maxOutputTokens`, `temperature`, `topP`, `topK`, `stopSequences`, `seed`, `presencePenalty`, `frequencyPenalty`, `candidateCount`, `responseModalities`；
    - `format`：`json_object` -> `responseMimeType: "application/json"`；`json_schema` -> `responseMimeType: "application/json"` + `responseJsonSchema: schema`（或 legacy `responseSchema`）。
    - `reasoning` -> `thinkingConfig`：`includeThoughts`、`thinkingBudget`（来自 `budget_tokens`）或 `thinkingLevel`（由 `effort` 映射：`"MINIMAL"`/`"LOW"`/`"MEDIUM"`/`"HIGH"`）。
- **Wire -> Unified 响应与流式（`?alt=sse`）**：
  - 检查 `promptFeedback.blockReason`：当 `candidates` 为空且存在 `blockReason` 时，返回 `error_kind::content_filtered`。
  - 逐 candidate 解析 `parts`：
    - `part.thought == true` -> `reasoning_part{ .text = ..., .signature = part.thoughtSignature }`
    - `part.text`（非 thought）-> `text_part`（若同时带 `thoughtSignature`，需额外附着或保存在相邻 `reasoning_part.signature` 以确保无损回放）
    - `part.functionCall` -> `tool_call_part`（若 Gemini 未返回 `functionCall.id`，生成确定性合成 ID 如 `"gemini_call_0"`；完整保留 `part.thoughtSignature`！）
  - 流式 SSE 每个 `data:` 帧都是完整的增量 `GenerateContentResponse`：
    - `text` / `thought` 增量分别发射 `text_delta` / `reasoning_delta` 并按 `candidate.index` 聚合。
    - `functionCall` 整块到达时，依次发射 `tool_call_start` + `tool_call_done`。
    - `usageMetadata` 为累计值，每帧覆盖更新最新 `token_usage` 并发射 `usage_update`。
    - `finishReason` 出现时发射 `message_finish`（若存在 `functionCall` 且 `finishReason == "STOP"`，统一层 `stop_reason` 规范化为 `stop_reason::tool_calls`，同时 `native_finish_reason` 保留 `"STOP"`）。

---

## 9. 传输层、连接池、SSE 与重试实现规范

### 9.1 Beast `buffer_body` 正确流式读取（修复 D9 关键 Bug）

使用 `boost::beast::http::response_parser<boost::beast::http::buffer_body>` 时，当用户提供的 16 KiB 栈缓冲区被填满而响应体尚未读完，`http::async_read_some` 会返回 `boost::beast::http::error::need_buffer`（这**不是**错误，而是要求重置 buffer 后继续读）。

**强制实现模式**：
```cpp
auto [ec, bytes_transferred] = co_await http::async_read_some(
    stream, read_buf, parser, asio::as_tuple(asio::use_awaitable));
if (ec == http::error::need_buffer) {
  ec = {}; // 正常情况：缓冲区满，消费已填充字节后继续循环
}
if (ec) {
  // 真实 I/O、超时或取消错误
  co_return std::unexpected(map_error_code(ec));
}
```
> **严禁**对 `buffer_body` 的 `async_read_some` 直接使用抛异常版的 `asio::use_awaitable`！

### 9.2 HTTP/1.1 Keep-Alive 连接池规范

- 池键：`pool_key { bool tls; std::string host; std::string port; }`。
- 存储受 `std::mutex` 保护的 `std::unordered_map<pool_key, std::deque<pooled_conn>>`（注意：锁内仅做 deque push/pop，绝不执行任何网络 I/O）。
- 借出连接时跳过超过 `idle_ttl` 的条目；归还连接前检查：
  1. `pool.keep_alive == true`
  2. 响应 `parser.keep_alive() == true` 且响应体已 100% 完整读完（`parser.is_done()`）
  3. 底层 socket 仍处于 `is_open()` 且未发生错误或取消
  4. 当前同 host 池数量 `< max_idle_per_host` 且总数 `< max_total_idle`
- **脏连接透明重连**：若借出的是复用连接（`reused == true`），在 `async_write` 或 `async_read_header` 阶段遇到 `eof` / `connection_reset` / `broken_pipe` / `http::error::end_of_stream`，立即关闭该连接并新建一次全新连接重发请求（**不计入用户的 `retry_policy.max_retries`**）。
- **DNS 超时**：为 `tcp::resolver::async_resolve` 配套 `asio::steady_timer`（使用 `connect` 超时 + `asio::experimental::awaitable_operators` `||` 或 cancel resolver），修复原实现 DNS 无超时问题。
- **共享 `ssl::context`**：在 `beast_transport` 构造时初始化一次，强制 `SSL_CTX_set_min_proto_version(ctx, TLS1_2_VERSION)`，校验 `SSL_set_tlsext_host_name` 返回值。

### 9.3 Proxy 与压缩支持

- **代理**：当 `proxy.use_environment == true` 时读取 `HTTPS_PROXY`/`https_proxy`、`HTTP_PROXY`/`http_proxy`、`NO_PROXY`/`no_proxy`。对于 HTTPS 目标走代理时，先连接代理服务器发送 `CONNECT host:port HTTP/1.1\r\nHost: host:port\r\n\r\n`（支持代理 Basic Auth），收到 `200` 后在同一 TCP 流上执行 TLS 握手。
- **Gzip 解压**：
  - 非流式请求且 `LLM_HAS_ZLIB` 开启且 `accept_gzip == true` 时，发送 `Accept-Encoding: gzip, deflate`。
  - 响应头 `Content-Encoding` 为 `gzip` 或 `deflate` 时，通过 `detail::zlib_codec` 边解压边校验解压后字节数不得超过 `max_response_bytes`（防止 Zip Bomb 攻击！）。
  - 流式 SSE 请求发送 `Accept-Encoding: identity`，避免代理缓冲导致流式延迟。

### 9.4 WHATWG SSE 增量解析器规范

- 严格支持 `\r\n`、`\n`、`\r` 三种行分隔符（含跨 TCP chunk 拆分 `\r` 与 `\n` 的边界情况！）。
- 自动剥离流首 UTF-8 BOM (`\xEF\xBB\xBF`)。
- 忽略以 `:` 开头的注释行（如 `: OPENROUTER PROCESSING`）。
- 解析 `event:`、`data:`（多行用 `\n` 拼接）、`id:`、`retry:`，仅去除冒号后的单个可选前导空格 `' '`。
- 单事件缓冲区上限 16 MiB（可配置）；超过后设置 `failed_ = true` 与错误信息，**调用方必须检查 `sse.failed()` 并返回 `error_kind::protocol`**。
- 流正常 EOF 时，若缓冲区仍有未遇到空行的残留 `data:`（部分非标准网关会在最后一块省略结尾空行），在 `finish()` 中允许安全派发最后一块数据。

### 9.5 重试策略规范

- 最大尝试次数 = `1 + retry.max_retries`。
- 重试判定条件：
  1. `attempt < retry.max_retries`
  2. `err.retryable() == true`
  3. 若为流式请求：**尚未向用户交付过任何 `stream_event`**（`delivered_events == 0`）。一旦交付了哪怕 1 个事件，立即终止并返回错误，绝不重复吐字。
- 退避时长计算：
  - 若 `err.retry_after` 存在且 `> 0`，取 `min(*err.retry_after, retry.max_retry_after)`。
  - 否则取 `base = min(initial_delay * pow(backoff_multiplier, attempt), max_delay)`；若 `retry.jitter == true`，采用 Full Jitter（在 `[base/2, base]` 均匀随机）。
- 等待退避使用 `asio::steady_timer`，响应外层 `cancellation_slot` 取消。

---

## 10. 测试与验收标准

### 10.1 离线单元测试与协议契约测试（`ctest` 必须 100% 全绿）

1. **`test_core.cpp`**：
   - `yyjson` 解析/序列化、与 `nlohmann::json` 双向无损互转（含大整数、浮点、Unicode、嵌套对象/数组、错误 JSON 诊断）。
   - `llm::schema::builder` 生成标准 JSON Schema。
   - `detail::url` 解析（IPv4/IPv6/默认端口/自定义端口/query 合并/脱敏输出）。
   - `sse_parser` 全部边界：逐字节分片、`\r\n` 跨 chunk 分裂、独立 `\r`、BOM、多行 `data:`、`:` 注释行、超限失败传播。
   - **三层参数继承与覆盖测试**：Client 持久化 -> ModelHandle 持久化 -> 单次非持久化覆盖 -> `llm::unset` 显式清除 -> `inherit_defaults = false` -> 嵌套协议 options 字段级合并 -> `extra_body` 合并 -> 并发 `update_defaults` 线程安全测试。
   - 错误分类与重试测试（429 + `Retry-After`、5xx、HTTP 200 供应商错误体、401/400 不重试、流首事件前重试、流首事件后绝不重试）。
2. **`test_openai_chat.cpp`**（Native + Unified）：
   - 文本/图像/音频/文件/多轮/工具调用/结构化输出请求 JSON 逐字段断言；
   - `max_completion_tokens` vs legacy `max_tokens` 方言切换；
   - 多候选 `n = 2` 流式分片解析互不串台；
   - OpenRouter `reasoning` 与 `usage.cost` 解析。
3. **`test_openai_responses.cpp`**（Native + Unified）：
   - `instructions` 折叠、`input` items、`reasoning.encrypted_content` 多轮无损回传、内置工具（Native `web_search`）、`previous_response_id`、`store = false`（OpenRouter 方言）；
   - 原生命名 SSE 与 OpenRouter data-only SSE + `[DONE]` 完整状态机测试；
   - `response.incomplete` 与 `response.failed` 错误处理。
4. **`test_anthropic.cpp`**（Native + Unified）：
   - **缺失 `max_tokens` 必返 `error_kind::invalid_request`**（且发包次数必须为 0！）；
   - `x-api-key` + `anthropic-version` vs OpenRouter Bearer；
   - `cache_control`、连续 `tool_result` 合并到单条 `user` 消息、多模态 `tool_result` + `is_error`；
   - `thinking` + `signature_delta` 完整拼装与多轮回传、`redacted_thinking` 回传；
   - `input_json_delta` 分片拼装与 `ping` 处理。
5. **`test_gemini.cpp`**（Native + Unified）：
   - 路径拼接 `/models/{model}:generateContent` 与 `:streamGenerateContent?alt=sse`（含 `models/` 去重）；
   - `x-goog-api-key` Header 与 query key 脱敏；
   - `tool_result` 缺失 `tool_name` 返回 `invalid_request`；
   - `functionCall` + `thoughtSignature` 与 `reasoning_part` 多轮无损回传；
   - `functionResponse` 非对象输出自动包装为 JSON object；
   - `promptFeedback.blockReason` 返回 `error_kind::content_filtered`；
   - 流式多帧 `usageMetadata` 覆盖更新与 `functionCall` 事件触发。
6. **`test_transport_pool.cpp`**（本地 Loopback Asio HTTP 服务器，无外网依赖）：
   - HTTP/1.1 Keep-Alive 连接复用计数验证（连续 3 次请求仅建立 1 条 TCP 连接）；
   - 服务端静默关闭空闲连接后，客户端透明重连成功；
   - 超过 64 KiB 响应体与超 64 KiB 流式 SSE 验证 `buffer_body` + `need_buffer` 零故障；
   - `gzip` 响应体解压与 Zip Bomb 超过 `max_response_bytes` 拦截；
   - `stream.cancel()` 与 `asio::cancellation_signal` 立即中断慢速流且连接不回池。

### 10.2 OpenRouter 真实 E2E 测试（`e2e_openrouter.cpp`）

读取 `OPENROUTER_API_KEY`（优先使用低成本/免费模型，可通过环境变量覆盖 `OPENROUTER_E2E_MODEL` / `OPENROUTER_E2E_VISION_MODEL` / `OPENROUTER_E2E_TOOL_MODEL`，默认选择稳定低价模型如 `google/gemma-3-12b-it` 或 `openai/gpt-4o-mini` / `google/gemini-2.5-flash-lite`）：

1. **OpenRouter `/chat/completions`**（Unified + Native）：非流式文本、Base64 图像理解、Tool Calling 两轮闭环、Pull-based 流式消费 + `finish()` 聚合一致性校验。
2. **OpenRouter `/responses`**（Unified + Native）：非流式文本、多轮对话、Tool Calling、Pull-based 流式消费（验证 OpenRouter data-only SSE 与 `store=false`）。
3. **OpenRouter `/messages`**（Unified + Native）：验证缺失 `max_tokens` 本地报错；验证带 `max_tokens` 的非流式、图像、Tool Calling 与 Pull-based 流式消费。
4. **持久化与非持久化参数实测**：在 `client` 设置持久化 `max_tokens`，在 `model_handle` 覆盖 `temperature`，单次调用临时覆盖并验证后续调用未被污染。
5. **可选原生 Gemini API E2E**：当环境变量 `GEMINI_API_KEY` 非空时，自动对 `https://generativelanguage.googleapis.com/v1beta` 执行原生 + Unified 文本、图像、Tool Calling 与流式实测。

### 10.3 质量与安全验收红线

- GCC 16 Debug（`gcc16`）与 Release（`gcc16-release`）双 Preset 全量编译 **0 warning**。
- 严禁在任何错误信息、`observer` 回调、日志或 `url_redacted` 中输出 API Key。
- AddressSanitizer / UndefinedBehaviorSanitizer（可选 Preset）下离线测试套件零内存泄漏、零 UB。

---

## 11. 分阶段实施路线图与 Agent 避坑指南

### 11.1 推荐实现顺序（7 个里程碑）

1. **M1 — 构建与基础设施**：更新 `CMakeLists.txt`（接入 `yyjson 0.12.0`、`nlohmann_json` PUBLIC、可选 `ZLIB`），实现 `error`、`yyjson_codec`、`json`、`schema`、`url`、`base64`、`zlib_codec`、`sse_parser` 并通过 `test_core`。
2. **M2 — 传输层与连接池**：实现 `transport.hpp`、`connection_pool`、`transport_beast.cpp`（含 `need_buffer` 处理、Keep-Alive、代理、gzip、取消），并通过 `test_transport_pool`。
3. **M3 — 类型系统与参数分层引擎**：实现 `endpoint`、`types`（`param<T>` + `content_part` ADT）、`stream`（`async_stream` 有界 channel）、`defaults_merge`、`pipeline`（重试 + 观测 + 背压流驱动）。
4. **M4 — 四大协议逐个落地**（每个协议完成后立刻跑通对应离线契约测试）：
   - `protocol/openai_chat` + `test_openai_chat`
   - `protocol/openai_responses` + `test_openai_responses`
   - `protocol/anthropic` + `test_anthropic`
   - `protocol/gemini` + `test_gemini`
5. **M5 — Client / ModelHandle / 可选助手**：实现 `client.cpp`、`conversation.cpp`、`tools.cpp` 与示例程序。
6. **M6 — OpenRouter E2E 实测与修正**：使用 `OPENROUTER_API_KEY` 跑通全量 E2E，根据真实线上返回修正任何边缘兼容细节。
7. **M7 — 清理与文档**：删除旧版遗留文件，更新 `README.md`，验证双 Preset 0 warning 与全套 `ctest` 通过。

### 11.2 给实现 Agent 的 12 条硬性红线（Guardrails）

1. **不要**在 `src/` 的请求/响应/SSE 编解码热路径中调用 `nlohmann::json::parse()` 或 `.dump()`，必须走 `detail::yyjson_codec`。
2. **不要**对 Beast `buffer_body` 的 `async_read_some` 使用抛异常的 `asio::use_awaitable`，必须用 `asio::as_tuple` 并显式忽略 `http::error::need_buffer`。
3. **不要**把未读完或出错的 HTTP 连接放回 Keep-Alive 连接池。
4. **不要**在 `client` 或协议代码里写 `if (provider == ...)`，一切差异通过 `endpoint.auth`、`endpoint.default_headers` 与 `endpoint.dialect` 表达。
5. **不要**给 Anthropic 协议悄悄填默认 `max_tokens`，缺失必须返回 `error_kind::invalid_request`。
6. **不要**在 `tool_result_part` 转换到 Gemini `functionResponse` 时丢弃 `tool_name` 或发送非 JSON object 的 `response` 字段。
7. **不要**在多轮对话序列化时丢弃 `reasoning_part.signature`、`reasoning_part.encrypted_content` 或 `tool_call_part.thought_signature`。
8. **不要**忽略 `sse_parser::failed()`，也不允许把 SSE 异常静默吞掉。
9. **不要**在流式请求已经向调用方交付至少 1 个事件后触发自动重试。
10. **不要**在 `client` 持久化参数合并时用整块覆盖代替协议扩展结构体（`reasoning`/`openai_chat`/`openai_responses`/`anthropic`/`gemini`/`openrouter`）的逐字段合并，且必须尊重 `llm::unset`。
11. **不要**在流式 `response_stream` 析构时遗留悬挂协程或访问已销毁的 `client` 成员（必须通过 `shared_ptr` 保活与 `cancellation_signal` 清理）。
12. **不要**在任何错误消息或 `observer` 字段中暴露 API Key 或 `Authorization` / `x-api-key` / `x-goog-api-key` 值。
