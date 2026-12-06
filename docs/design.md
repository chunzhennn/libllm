# libllm 设计说明

本文件说明 `libllm` 0.2 如何落实 `SPEC.md` 的分层、协议映射与可靠性要求。

## 1. 分层架构

```text
Application
  ├─ llm::client / llm::model_handle        Unified Layer
  ├─ llm::proto::{openai_chat, openai_responses, anthropic, gemini}
  │                                        Native Protocol Layer (Single Source of Truth)
  └─ detail::client_core (pipeline)
       ├─ yyjson wire encoder / decoder & SSE state machines
       ├─ Beast HTTP/1.1 + TLS + Proxy CONNECT + Keep-Alive pool
       └─ retry / timeout (connect, first_byte, stream_idle, total) / observer
```

- **Native Protocol Layer 为唯一协议真相**：四大协议各自的请求编码、响应解码与 SSE 状态机均基于 `yyjson` 原生实现，100% 保留各官方协议特有字段与事件类型。
- **Unified Layer 复用 Native 实现**：`protocol_adapter` 将统一的 `generate_request` 转换为对应原生 `request` 并复用同一份线编码器与解码器。流式同样只有一份状态机：每个协议有一个 `*_stream_core`（解析一条 SSE 事件并折叠进聚合器），原生解码器原样转发它产出的事件，统一解码器只是同一状态机上的一层投影（把事件映射为 `stream_event`，没有对应物的转成 `vendor_event`）。参数映射同理：`defaults_to_native` 是 client 级默认值与统一请求共用的唯一映射。
- **共享执行管线**：`model_handle` 与四个原生 `client_view` 共享同一份 `detail::client_core`（连接池、鉴权注入、重试退避、`observer` 可观测性与持久化默认参数快照）。
- **方言解耦**：网关差异通过 `auth_scheme`、`default_headers`、`default_query` 与 `protocol_dialect` 表达，协议实现中零 `if (provider == ...)`。

## 2. 三层参数继承

`param<T>` 表示三态（`inherited` / `value` / `cleared`）：

- 合并顺序：`client defaults -> model_handle / native_view defaults -> per-call request`
- 嵌套协议选项逐字段递归合并；列表字段整体替换；`extra_body` 做 JSON 对象深合并；HTTP Header 大小写不敏感覆盖
- `llm::unset` 显式清除上层继承的单个字段；`inherit_defaults = false` 跳过全部持久化默认参数
- `client::set_defaults` / `update_defaults` 通过互斥写锁 + Copy-On-Write 原子 `shared_ptr` 快照更新，读路径无锁且绝不污染在途请求

## 3. 传输、流背压与可靠性

- **Keep-Alive 连接池**：按 `(tls, host, port, proxy)` 池化空闲连接，精确维护每主机与全局空闲上限；借出前做套接字存活探测，遇到服务端静默关闭的脏连接自动透明重连一次（不计入 `max_retries`）。
- **全阶段超时覆盖**：DNS 解析超时（`awaitable_operators` 竞速取消）、TCP/代理连接与 TLS 握手超时、首字节超时、流式分块空闲超时，以及可选的请求整体硬上限 `timeout_policy::total`。`total` 由管线按整个请求的剩余额度逐次收紧每次尝试（`overall_deadline`），重试与退避同样占用这份额度。
- **HTTP/HTTPS 代理**：支持显式配置或环境变量 `HTTPS_PROXY` / `HTTP_PROXY` / `NO_PROXY`，HTTPS 目标通过 `HTTP CONNECT` 隧道（含 `Proxy-Authorization: Basic`）建立端到端 TLS。
- **Gzip/Deflate 安全解压**：非流式响应自动流式解压并强制校验 `max_response_bytes`，拦截 Zip Bomb。
- **真实背压与即时取消**：`async_stream` 基于有界 `asio::experimental::concurrent_channel`，生产协程绑定 `cancellation_signal` 取消槽；调用 `stream.cancel()` 或销毁未完成流对象会立即中断底层 socket I/O 并关闭连接（不归还连接池）。channel 是线程安全的，所以流可以在多线程 `io_context` 上使用而不需要 strand；处理器返回 `stop_stream` 时管线调用解码器的 `finish_partial()`，把已收到的内容聚合成响应返回。
- **其他线程安全点**：`tool_registry::dispatch_all()` 用原子计数与 `concurrent_channel` 汇合，取消会原样传播给调用方；HTTP 200 响应体内的错误按其中的数字 `code` 分类（可据此重试）；响应体超过 `max_response_bytes`（包括在解析 `Content-Length` 时即发现）统一报告为 `error_kind::protocol`。
