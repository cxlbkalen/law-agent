# mcpkit — 原子化的 MCP 客户端，任意接进 LangGraph

一个 endpoint = 一个 `MCPAtom` 实例：自带连接、自描述、可只取一个工具挂进任何图。
内核**只用 Python 标准库**，LangChain / LangGraph 是可选依赖 —— 不装也能调工具，装了就是一行 `atom.tools()`。

当前预置接入：**文书查（SinoVerdict）** — 1.6 亿条裁判文书、4 个工具，公开测试 Key 免申请可用。

---

## 目录

```
MCP/
├─ mcpkit/                    客户端内核（零第三方依赖）
│  ├─ atom.py                 MCPAtom：原子客户端，一实例一服务
│  ├─ transport.py            JSON-RPC 传输：Streamable HTTP（含 SSE）、stdio
│  ├─ client.py               配置 → 握手 → 列工具 → 调工具；MCPClient / MCPHub
│  ├─ tools.py                tools/list → ToolSpec：schema 归一化、安全函数名、提示词渲染
│  ├─ langgraph_adapter.py    MCP 工具 → LangChain StructuredTool / LangGraph 节点
│  ├─ cli.py                  通用命令行（python -m mcpkit）
│  └─ errors.py               统一异常，Agent 层只需 catch MCPError
├─ examples/
│  ├─ wenshucha.json          文书查配置（正式 Key 走环境变量）
│  ├─ multi_server.json       多服务配置模板（http + stdio 混用）
│  ├─ atom_agent.py           原子接法：直调 / 整包 / 单工具 / 并行 clone
│  ├─ quickstart.py           最小上手：握手 + 检索 + 额度（无第三方依赖）
│  ├─ local_stdio_server.py   60 行极简 MCP server（stdio），验证「接别家」用
│  ├─ inspect_langgraph_tools.py  看工具转成了什么，可 --invoke 真调一次
│  └─ langgraph_agent.py      完整 ReAct Agent（需要 LLM Key）
├─ docs/
│  └─ wenshucha-returns.md    文书查四个工具的真实返回结构、字段、额度、推荐调用链
├─ tests/test_offline.py      39 项离线自检，不联网不耗配额
├─ pyproject.toml             pip install -e . 后可全局 import mcpkit / 使用 mcpkit 命令
├─ requirements.txt
└─ README.md
```

### 在你的 Agent 项目里用它

```bash
cd MCP
pip install -e .                 # 只装内核（零依赖）
pip install -e ".[langgraph]"    # 顺便装 langchain-core + langgraph
```

装完之后在任何目录都能 `import mcpkit`、直接敲 `mcpkit ping`；不装则把 `MCP/` 目录
加进你的工程（或 `sys.path`）也能用，因为它本身就是一个标准包。

---

## 1. 「原子」具体指什么

| 性质 | 落地方式 |
|---|---|
| **不绑定服务** | 构造只吃一个 endpoint 或一条 `ServerConfig`，代码里没有任何厂商硬编码 |
| **无全局状态** | 不读环境变量、不落盘、不注册单例；`import mcpkit` 不产生任何网络行为 |
| **可拆到工具粒度** | `atom.tool("xxx")` 返回标准 `StructuredTool`，能和框架自带工具同居一个 `ToolNode` |
| **可复制可丢弃** | `clone()` 造独立会话给并发分支；`close()` 之后不留残余；`with` 自动收尾 |
| **副作用可控** | 惰性握手（第一次列工具 / 调用才连）、结果截断、错误归一 |

```python
from mcpkit import MCPAtom

atom = MCPAtom("https://mcp.wenshucha.com/mcp", headers={"x-api-key": "..."})
atom.list_tools()                                     # 只是描述，不耗业务配额
atom.call("search_judgments", {"q": "竞业限制", "pageSize": 2})

with MCPAtom.from_file("examples/wenshucha.json") as atom:   # 退出自动 close
    print(atom.prompt())                              # 工具说明，可直接当 system prompt
```

三层结构，按需选：

```
MCPAtom      一个服务，最小单元      ← 只接一家就用它
MCPHub       多个服务的路由          ← 接多家时才用
McpToolkit   工具 → LangChain 工具   ← 要挂进图时用它（atom.tools() 已经替你包好）
```

---

## 2. 接进 LangGraph（四种形状）

### ① 不用框架，直接调

```python
atom = MCPAtom.from_file("examples/wenshucha.json")
text = atom.call_text("search_judgments", {"q": "违约金酌减", "pageSize": 3})
```

### ② 整包挂到 ReAct Agent

```python
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

atom = MCPAtom.from_file("examples/wenshucha.json")
agent = create_react_agent(
    ChatOpenAI(model="gpt-4o-mini", temperature=0),
    atom.tools(),                                     # List[StructuredTool]
    prompt="你是法律检索助手。\n\n" + atom.prompt(),
)
```

### ③ 只挂一个工具，和别的工具混用

```python
from langgraph.prebuilt import ToolNode

tools = [my_local_tool, atom.tool("verify_case_number")]   # 单个 MCP 工具
builder.add_node("tools", ToolNode(tools))
```

命名空间隔离：`atom.tools(name_prefix="law_")` → `law_search_judgments`，
不和宿主已有的同名工具打架（路由仍指向服务端真名）。

### ④ 并行分支用 clone

```python
a1, a2 = atom.clone(), atom.clone()        # 各自独立 session
res = await asyncio.gather(
    a1.acall_text("search_judgments", {"q": "竞业限制", "pageSize": 2}),
    a2.acall_text("search_judgments", {"q": "违约金酌减", "pageSize": 2}),
)
```

### 另外两种写法

```python
# 手搓 StateGraph
builder.add_node("tools", ToolNode(atom.tools()))

# 完全不惊动 LLM 的 function-calling，把 MCP 当普通节点
node = atom.node()            # 输入 {"tool": ..., "arguments": {...}}
builder.add_node("mcp", node)
```

`ToolNode` 在异步图里自动走工具的 `coroutine`、同步图里走 `func`，两个入口都实现了，不用二选一。

---

## 3. 配置字段

```json
{
  "servers": [{
    "name": "wenshucha",
    "transport": "http",
    "url": "https://mcp.wenshucha.com/mcp",
    "headers": { "x-api-key": "${WSC_API_KEY:-wsc_demo_public}" },
    "timeout": 60,
    "retries": 2,
    "max_result_chars": 8000
  }]
}
```

| 字段 | 说明 |
|---|---|
| `name` | 服务名，多服务时作路由键；多服务场景会自动给工具名加 `name__` 前缀 |
| `transport` | `http` 或 `stdio`；不写则按形状推断（有 `command` 无 `url` → stdio） |
| `url` | http 必填，MCP endpoint（通常以 `/mcp` 结尾） |
| `headers` | http 请求头，鉴权一般放这里 |
| `command` / `args` / `env` | stdio 必填，如 `npx -y <server>`；`command` 与 `args` 都支持 `${VAR}` 展开 |
| `cwd` | stdio 子进程的工作目录；引用的 server 脚本是相对路径时靠它定位 |
| `timeout` | 单次请求秒数，默认 60 |
| `retries` | 500 / 502 / 503 / 504 与网络错误的重试次数，默认 2（指数退避） |
| `max_result_chars` | `call_text` 的截断长度，默认 8000，防止一次检索撑爆上下文 |
| `debug` | 打印每次请求的 HTTP 状态与耗时 |

**环境变量展开**：字符串里写 `${VAR}` 取环境变量，`${VAR:-默认值}` 取不到时用默认值。
配置文件可以进版本库，Key 只放环境变量。

**多服务配置**：`examples/multi_server.json` 是一份真能跑的样例（文书查 + 本地 stdio demo）：

```bash
python -m mcpkit --config examples/multi_server.json servers              # 列两家
python -m mcpkit --config examples/multi_server.json ping --server localdemo
python -m mcpkit --config examples/multi_server.json tools                # 合并，名字带 a__ / b__ 前缀
python -m mcpkit --config examples/multi_server.json tools --server localdemo   # 只看一家，无前缀
```

多服务时工具名自动加 `name__` 前缀避免撞名；指定 `--server` 后就按单服务处理，不加前缀。
全局参数（`--config` / `--server` / `--json` / `-v`）写在子命令前后都可以。

---

## 4. 文书查（SinoVerdict）

- Endpoint：`https://mcp.wenshucha.com/mcp`，鉴权头 `x-api-key`
- 公开测试 Key：`wsc_demo_public`，每 IP 每天 **20 次**，其中全文最多 **5 篇**
- 正式 Key：`set WSC_API_KEY=ws_xxx`（控制台免费 1,000 次/月）

| 工具 | 用途 | 计费 |
|---|---|---|
| `search_judgments` | BM25 关键词检索，可按年份 / 法院 / 省份过滤 | 1 次 |
| `get_judgment` | 按案号取判决全文，支持 `offset` + `max_chars` 分段读 | 1 次 + 占全文额度 |
| `verify_case_number` | 反幻觉：核验案号是否真实存在 | 1 次 |
| `verify_quote` | 反幻觉：核验引文能否在库内正文命中 | 1 次 |

响应里的 `_quota` 是实时额度，`_coverage` 是数据口径说明（库里是**记录数**不是案件数）。
**参数错误、未知工具不计费**，只有成功调用才扣额度 —— 调试可以放心试参数。

四个工具到底返回什么（只有 `get_judgment` 给整篇正文）、字段含义、数据质量标记、
分段读全文的写法、推荐调用链，见 **[docs/wenshucha-returns.md](docs/wenshucha-returns.md)**。

**省额度的习惯**
1. `pageSize` 给 2–3，不要 50
2. 先 `search` 拿案号，再按需 `get_judgment`
3. `python -m mcpkit ping` / `tools` 不走业务配额
4. Agent 里把 `max_result_chars` 压到 4000，需要细节让模型用 `offset` 分段读

**上下文控制**
- `atom.call_text()` 与适配层默认剔掉 `_coverage`（每次上千字符的元数据）；要保留传 `drop_keys=None`
- `atom.tools(only=["search_judgments","get_judgment"])` 只挂必要工具，工具越少模型越不容易乱调

---

## 5. 错误处理

所有异常都继承 `MCPError`，带 `code` / `detail` / `status`，`to_dict()` 可直接回给模型：

| 异常 | code | 典型原因 |
|---|---|---|
| `MCPConfigError` | `config_error` | 配置缺字段、工具名写错、缺依赖 |
| `MCPTransportError` | `transport_error` | 网络不通、超时、429 限流、5xx |
| `MCPAuthError` | `auth_error` | 401/403：Key 缺失 / 过期 / 未开通 |
| `MCPProtocolError` | `protocol_error` | 握手失败、响应不是合法 JSON-RPC |
| `MCPToolError` | `tool_error` | 工具自身报错（参数不合法、查无结果等） |

```python
from mcpkit import MCPError

try:
    atom.call("get_judgment", {"caseNo": "（2021）京0108民初50899号"})
except MCPError as e:
    print(e.code, e.status, e)
```

在 LangGraph 里默认**不抛异常**：工具失败返回 `{"error": "...", "code": "..."}` 的 JSON 文本，
让模型看到错误自己改参数重试，整张图不会因为一次工具失败而崩。
需要严格失败就 `atom.tools(raise_on_error=True)`。

---

## 6. 命令行参考

```bash
python -m mcpkit servers                     # 列出配置里的服务
python -m mcpkit ping                        # 握手 + 工具名（不耗业务配额）
python -m mcpkit tools [--only a b]          # 工具详情
python -m mcpkit schema                      # OpenAI function-calling schema
python -m mcpkit call  <tool> '<json>'       # 返回 JSON
python -m mcpkit text  <tool> '<json>' [--save out.txt]   # 返回压缩文本
python -m mcpkit --config xxx.json ...       # 换配置
python -m mcpkit -c '[{"name":"x","url":"..."}]' ping     # 内联配置
```

全局参数写在子命令前后都行（`mcpkit tools --json` 与 `mcpkit --json tools` 等价）。

---

## 7. 自检

```bash
python -m unittest discover -s tests -v      # 39 项，离线，不花配额
python examples/quickstart.py tools          # 真实握手，不耗业务额度
python examples/atom_agent.py                # 四种接法（不调模型）
python examples/inspect_langgraph_tools.py   # 看 LangChain 侧的 args_schema
```

离线用例覆盖：schema 归一化（缺 type、union type、幽灵必填项）、中文工具名转写、
必填参数校验、`isError` 抛出、结果截断与字段剔除、异步封装、环境变量展开、
字段名回填、错误转文本、可选参数剔除、`name_prefix` 命名空间、
**MCP 工具与本地工具同居一个 ToolNode 并在真图里跑通**，以及原子层的
（构造不连网 / 单工具 / clone 独立 / close 重置 / 适配器接受 atom）。

---

## 8. 接入一个新服务

1. 往配置里加一段（http 或 stdio），`python -m mcpkit ping --server 新服务名` 确认能握手
2. `python -m mcpkit tools --server 新服务名` 看参数是否合理
3. `call` 一个便宜的工具试一次
4. 接进 Agent：`atom.tools(only=[...])`，只挂需要的

判断一个地址是不是 MCP endpoint 的小技巧：GET 一个随机路径，返回 HTML 多是 SPA 兜底路由（不是 MCP）；
只有返回 JSON-RPC 格式的错误体（`{"jsonrpc":"2.0","error":{...}}`）才说明是真入口。

---

## 9. 已知边界

- 只实现 MCP 的 `tools` 能力：`initialize` / `tools/list` / `tools/call`。`resources`、`prompts`、`sampling` 未做
- Streamable HTTP 只走 POST 单请求模式，未实现服务端主动推送（`GET` 的 SSE 长连接）
- 单次响应不支持分片续传；大结果靠服务端的 `offset` 分段
- stdio 传输用串行锁保证单管道不串话，并发调用会排队（物理限制，不是 bug）
- stdio 需要本机有对应运行时（`node` / `npx` / `python`）；Windows 下路径含空格请用绝对路径，或用 `cwd` 规避

---

## 10. 依赖

```bash
# 内核：不需要任何第三方包
# LangGraph 集成：
pip install langchain-core langgraph
# 示例 agent 的 LLM 客户端（兼容 OpenAI 协议即可）：
pip install langchain-openai
```

已验证组合：Python 3.13 / langchain-core 1.8.1 / langgraph 1.2.22 / pydantic 2.14.3。
