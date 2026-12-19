# weakagent

轻量级多 Agent 运行时：支持自定义 Agent / Tool、父子 Agent 编排、SQLite 会话与定时任务调度。

## 快速开始

```bash
pip install -e .
cp config_example.toml config.toml   # 首次：复制模板
# 编辑 config.toml：至少填 [llm].api_key（及 base_url / model）
```

**配置要点**（完整字段见 `config_example.toml`、详解见下文 [§6](#6-configtoml-简要配置)）：

| 段 | 作用 |
|----|------|
| `[llm]` | 默认模型端点（`model`、`base_url`、`api_key`） |
| `[llm.fast]` 等 | 命名 profile，供 Agent / 工厂选用 |
| `[agent_defaults]` | `default_llm_profile`（如 `fast`）、`default_agent_type`（`main.py` 默认 `--agent`） |
| `[agents.<名>]` | 自定义 Agent（`base` + `llm_profile` + `tools` 等），`<名>` 可作 `--agent` |

内置 `default_agent_type` 可选：`chat`、`toolcall`、`code`、`brief`、`brief_react`、`react`、`multi_react`；自定义填 `[agents.*]` 的段名（示例 `personal`）。

**交互 CLI**（项目根目录）：

```bash
python main.py
python main.py --agent code
python main.py --agent personal --load-last-session --last-session-messages 20
python main.py --request "你好"
```

不加 `--agent` 时使用 `config.toml` 里 `[agent_defaults].default_agent_type`（未配则为 `toolcall`）。会话中输入 `exit` / `quit` / `q` 退出；日志同时写入 `run.log`。

---

## 1. 创建自定义 Agent

两种方式：**继承 Agent 类** + **向 Factory 注册类型**。

### 方式 A：简单 Agent（实现 `step`）

适合不依赖 LLM 工具链的演示或固定逻辑子任务。

```python
from weakagent.agent import AgentFactory, AgentRuntime, AgentSpec, BaseAgent
from weakagent.schemas.agent import AgentState

class EchoAgent(BaseAgent):
    async def step(self) -> str:
        # 从 messages 取最近 user 消息并返回
        self.state = AgentState.FINISHED
        return "handled"

factory = AgentFactory()
factory.register_spec(
    "echo",
    AgentSpec(
        agent_cls=EchoAgent,
        default_kwargs={"name": "echo_agent", "max_steps": 1},
        description="Echo demo agent",
    ),
)
runtime = await AgentRuntime.instance(factory=factory)
agent_id = runtime.create_agent("echo", name="my_echo")
```

完整示例：`examples/1_agent_runtime_demo.py`。

### 方式 B：ReAct / ToolCall Agent（挂载工具）

适合需要 LLM + 工具调用的对话型 Agent。

```python
from weakagent.agent import BriefAgent, AgentFactory, AgentRuntime, AgentSpec
from weakagent.tools import ToolCollection, Terminate, AskHumanTool

class ChatToolcallAgent(BriefAgent):
    name = "chat_toolcall"
    available_tools = ToolCollection(Terminate(), AskHumanTool())
    max_steps = 100

factory = AgentFactory()
factory.register_spec("chat_toolcall", AgentSpec(agent_cls=ChatToolcallAgent, ...))
```

CLI 入口 `main.py`：默认 Agent 见 `[agent_defaults].default_agent_type`；`--agent` 可覆盖，`--load-last-session` 加载该类型的上次会话。

```bash
python main.py --agent code --load-last-session --last-session-messages 20
```

内置 Factory 类型包括 `chat`、`toolcall`、`code`、`brief` / `brief_react` / `react` 和 `multi_react`。Python 子类可以通过 `register_spec` 注册。

`CodeAgent` 沿用 `ToolCallAgent` 的工具调用流程，系统提示词引导它先探索工作区，再修改代码和运行验证。可直接通过 Runtime 启动交互会话。

```python
runtime = await AgentRuntime.instance()
agent_id = runtime.create_agent("code", only_last_result=True)
await runtime.run_loop(agent_id)
```

### 在配置文件中定义 Agent

在 `config.toml` 添加 `[agents.<类型名>]`，使用 `base` 复用一个内置 Agent 的执行方式。可通过 `system_prompt` 直接写提示词，或用 `system_prompt_file` 指向相对于配置文件的 UTF-8 文本。`llm_profile` 选择 `[llm]` 里的配置，`tools` 指定内置工具名称，省略时继承基础 Agent 的工具列表。

`config_example.toml` 中的 `[agents.personal]` 用 `toolcall` 创建了个人助手「玥小呆」。把该配置段添加到你的 `config.toml`，即可用 CLI 启动，或调用 `runtime.create_agent("personal")`。

```bash
python main.py --agent personal --load-last-session
```

---

## 2. 使用 AgentRuntime

`AgentRuntime` 是**单例**，负责注册表、父子关系、同步/后台运行与清理。

```python
runtime = await AgentRuntime.instance(factory=factory)  # 或默认 AgentFactory()

# 创建并注册
agent_id = runtime.create_agent("echo", name="parent", system_prompt="...")
child_id = runtime.spawn_sub_agent(parent_id=agent_id, agent_type="echo", name="child")

# 已有实例也可 register
parent_id = runtime.register(my_agent, agent_type="multi_react")

# 运行
result = await runtime.run(agent_id, request="你好")           # 单次，阻塞到结束
await runtime.run_loop(agent_id)                               # 交互式 input 循环
task = runtime.run_in_background(agent_id, request="...")    # 后台 Task
await task

# 查询与清理
runtime.list_agents(parent_id=agent_id)
runtime.get_registered_agents()
await runtime.cleanup_all()
```

| 模式 | API | 说明 |
|------|-----|------|
| 单次 | `run(agent_id, request=...)` | 跑完一轮返回 `last_result` |
| 交互 | `run_loop(agent_id)` | 终端 `You>` 循环，退出时保存会话状态，可按配置生成摘要 |
| 后台 | `run_in_background` | `asyncio.gather` 并发多 Agent |
| 队列 | `start_queue_loop` + `put_request` / `get_result` | 见定时任务 `TaskCrudAgent` |

多 Agent 编排（`create_sub_agent` / `run_sub_agent`）：`examples/0_runtime_demo.py`、`examples/2_multi_react_create_then_run_demo.py`。

---

## 3. 新增自定义 Tool（Demo）

1. 继承 `BaseTool`，定义 `name`、`description`、`parameters`（OpenAI function schema）。
2. 实现 `async def execute(self, **kwargs) -> ToolExecutionResult`。
3. 放入 Agent 的 `ToolCollection(...)`。

```python
from weakagent.tools.base import BaseTool, ToolExecutionResult

class HelloTool(BaseTool):
    name = "hello"
    description = "Say hello to someone."
    parameters = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }

    async def execute(self, name: str) -> ToolExecutionResult:
        return self.success_response(f"Hello, {name}!")

# 在 Agent 中:
available_tools = ToolCollection(HelloTool(), Terminate())
```

参考实现：`weakagent/tools/terminate.py`。调度类工具见 `weakagent/tools/scheduler/`（需先 `set_task_store(store)` 绑定 `TaskStore`）。

---

## 4. 定时任务（Scheduler）

核心组件：

- **TaskStore**：SQLite 存任务（`config.toml` → `[scheduler].db_path`）
- **TaskRegistry + Dispatcher**：`task_type` → 执行器（如 `daily_summary`）
- **SchedulerRunner**：后台线程周期扫描 `pending` 任务并派发

```python
from weakagent.scheduler import TaskStore, TaskRegistry, Dispatcher, Scheduler, SchedulerRunner
from weakagent.scheduler.executors import DailySummaryExecutor

store = TaskStore(db_path="weakagent.sqlite3")
registry = TaskRegistry()
registry.register("daily_summary", DailySummaryExecutor)
scheduler = Scheduler(store=store, dispatcher=Dispatcher(registry=registry, store=store))

runner = SchedulerRunner(scheduler, interval=2.0)
runner.start()
# ... 稍后 runner.stop()
```

**三种使用方式**（见 `examples/5_scheduler_demo.py`）：

1. **Runner 线程**：`store.create_task("daily_summary", payload={...})` + `SchedulerRunner`
2. **CRUD 工具**：`CreateTaskTool` / `ListTasksTool` / `UpdateTaskTool` 等（Agent 或脚本直接 `execute`）
3. **TaskCrudAgent + 队列**：`runtime.start_queue_loop` + JSON `put_request`（`action`: create/list/update/delete）

自定义任务：实现 `BaseExecutor`，`registry.register("your_type", YourExecutor)`。

---

## 5. Memory 记了什么？

当前版本已移除 `RuntimeMemory`。`BaseAgent` 使用以下几类记忆，各自负责不同的数据生命周期：

| 类型 | 类 | 存什么 | 生命周期与持久化 |
|------|-----|--------|----------------|
| **短期** | `ShortMemory` | 当前 Agent 运行需要的完整消息上下文（user/assistant/tool），支持裁剪、工具输出截断、摘要和超限刷盘 | 主要驻留内存；超限或运行结束时可写入 SQLite `short_memory_snapshot`，用于单次运行内刷盘和后续诊断 |
| **会话消息** | `ConversationMemory` | 会话中的逐条消息、工具调用及工具结果，是完整对话记录的事实来源 | Agent 默认启用；逐条写入 SQLite `conversation_message` 和 `tool_call` 表（`[conversation].db_path`） |
| **会话元数据** | `SessionMemory` | `session_id`、用户/Agent 标识、标题、状态，以及可选的会话摘要 | 退出 `run_loop` 或队列循环时更新 SQLite `session` 表。开启 `summarize_on_close` 后将摘要写入 `session_memory_summary` 表（`[runtime_session].db_path`） |
| **工作** | `WorkingMemory` | 当前单次工作流程的消息，用于技能/工作流摘要等临时推理 | 主要驻留内存；启用摘要时写入 SQLite `working_memory_summary`，不会替代会话消息记录 |
| **长期** | `LongMemory` | 用户持久化的事实、偏好、项目、身份、目标等结构化知识 | 写入 SQLite `long_term_memory` 表；启用 `use_long_memory` 后可注入系统消息 |

### 记忆之间如何协作？

一次 `agent.run()` 中，`append_message()` 会把消息加入 `WorkingMemory` 和 `ShortMemory`，并在启用会话记录时逐条写入 `ConversationMemory`。`ShortMemory` 只服务于当前运行上下文，可按配置裁剪或刷盘；`WorkingMemory` 适合提取当前任务的工作流摘要。

`SessionMemory` 保存会话元数据。会话摘要默认关闭，可通过 `[runtime_session]` 的 `summarize_on_close = true` 开启。会话恢复从 `ConversationMemory` 读取原始消息，可通过 `load_last_session` 和 `last_session_messages` 控制加载范围。

启用 `use_long_memory` 时，Agent 初始化会加载该用户的长期记忆并注入 system messages；交互或队列循环结束时，再从当前会话记录中提取可复用的长期事实。长期记忆与会话摘要是两种不同的数据：前者保存跨会话用户知识，后者总结一次会话。

**长期记忆（LongMemory）** 记录用户持久化的知识（身份、偏好、项目、技术栈、目标等），通过 `LongMemory.add_entry()` 写入 SQLite `long_term_memory` 表。写入时支持 `dedupe`（按 `user_id + content` 去重）。Agent 运行时可通过 `LongMemory.to_system_context()` 将记忆格式化为 `[Long-term memory]` 前缀的系统提示注入对话。

```python
from weakagent.memory.long import LongMemory

mem = LongMemory(user_id="user_001")
mem.load_for_user("user_001")

# 手动写入
mem.add_entry(content="喜欢小猫咪", memory_type="preference", importance=0.9)

# LLM 提取写入（从用户消息中自动抽取记忆）
await mem.extract_and_save("我家养了三只猫", llm=llm)

# 格式化为系统上下文
print(mem.to_system_context(max_items=20))
# [Long-term memory]
# - (preference, 0.90) 喜欢小猫咪
```

**SaveLongMemoryTool**（`weakagent/tools/memory/long.py`）提供了 Agent 可调用的长期记忆工具。参数：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `memory` | string | **必填** | 简洁的结构化事实 |
| `memory_type` | string | `"general"` | 分类：general / preference / project / identity / goal / habit |
| `importance` | number | `0.75` | 重要性 0.0 ~ 1.0 |

两种使用方式：

- **独立调用**（无 Agent 上下文）：`await tool.execute(memory="...", memory_type="preference", importance=0.9)`
- **Agent 工具循环**（自动绑定 user_id、source_message）：Agent 在工具调用中直接使用 `save_long_memory(memory="...")`

**清理策略**（`ShortMemory.cleanup_if_needed`）：按轮次保留最近 N 轮、截断过长 tool 输出、超 token 窗口时丢弃旧轮或 LLM 摘要。配置项见 `keep_last_n`、`max_context_turns`、`cleanup_strategy` 等。

消息进入 `working_memory` 和 `short_memory`，并由 `conversation` 逐条落库。会话结束时，`session` 保存会话状态，并按需生成摘要。启用 `use_long_memory` 的 Agent 会把长期记忆注入系统消息，并可在循环结束时从会话中提取新事实。

---

## 6. `config.toml` 简要配置

路径相对于**项目根**（`config.toml` 所在目录）。

```toml
[llm]
model = "deepseek-chat"
base_url = "https://api.deepseek.com/v1"
api_key = "YOUR_API_KEY"
max_tokens = 8192
temperature = 0.0

[llm.fast]
# 与 [llm] 同结构；Agent 通过 llm_profile = "fast" 或工厂默认选用

[agent_defaults]
default_llm_profile = "fast"
default_agent_type = "personal"   # main.py 默认 --agent

# 定时任务库
[scheduler]
db_path = "weakagent.sqlite3"

# 长会话库（可与 scheduler 共用同一文件）
[conversation]
db_path = "weakagent.sqlite3"

# 会话元数据与会话摘要库（可与 conversation 共用同一文件）
[runtime_session]
db_path = "weakagent.sqlite3"
summarize_on_close = false

# 联网搜索（web_search 等）
[search]
engine = "bing"          # Google | Baidu | DuckDuckGo | Bing
fallback_engines = []
retry_delay = 15
max_retries = 2
lang = "zh"
country = "cn"
```

**说明：**

- 多模型：增加 `[llm.xxx]`，代码里 `LLM(config_name="xxx")` 或配置里 `llm_profile = "xxx"`。
- Ollama：使用 `[llm.ollama]`（见 `config_example.toml`），`base_url` 一般为 `http://localhost:11434/v1`。
- 覆盖内置 Agent 默认项：`[agents.toolcall]` 且 `base = "toolcall"`（与段名一致）。
- 勿将真实 `api_key` 提交到 Git。

---

## Examples 索引

| 文件 | 内容 |
|------|------|
| `examples/0_runtime_demo.py` | `multi_react` + `run_sub_agent` |
| `examples/1_agent_runtime_demo.py` | 自定义 `EchoAgent` + 父子并发 |
| `examples/2_multi_react_create_then_run_demo.py` | create → run 子 Agent |
| `examples/5_scheduler_demo.py` | 定时任务三种用法 |
| `examples/7_long_memory_demo.py` | 长期记忆提取与 SQLite 持久化 |
| `examples/8_skills_demo.py` | Skills 目录加载、系统提示注入、`read` 读 SKILL.md |
| `examples/9_mcp_demo.py` | 连接外部 MCP、列出/直调工具 |
| `examples/10_mcp_agent_demo.py` | `run_loop` + Skills + MCP 交互演示 |
| `main.py` | 可运行聊天 Agent（`run_loop`） |

---

## 手动打包

在**项目根目录**（含 `pyproject.toml` 的目录）执行以下步骤。

### 1. 环境

- Python **3.10+**（`pyproject.toml` 要求）
- 建议使用虚拟环境，避免污染系统 Python

```bash
python -m venv .venv
# Windows (cmd):
# .venv\Scripts\activate
# Windows (Git Bash) / Linux / macOS:
source .venv/Scripts/activate   # Git Bash on Windows
# 或: source .venv/bin/activate
```

### 2. 安装打包工具

任选其一：

**方式 A：`build`（官方推荐，生成 sdist + wheel）**

```bash
pip install build
```

**方式 B：`uv`（若已安装 uv）**

```bash
# 无需单独装 build，直接构建
uv build
```

### 3. 执行构建

**使用 `build`：**

```bash
python -m build
```

默认会生成：

- `dist/<项目名>-<版本>.tar.gz`：源码包（sdist）
- `dist/<项目名>-<版本>-py3-none-any.whl`：内置发行包（wheel）

**仅打 wheel 或仅打 sdist（可选）：**

```bash
python -m build --wheel      # 只要 wheel
python -m build --sdist      # 只要 sdist
```

**使用 `uv`：**

```bash
uv build
```

产物同样在 `dist/` 目录下。

### 4. 清理后重新打包（可选）

若曾构建过，可先删除再打包，避免混用旧文件：

```bash
rm -rf build dist *.egg-info
# Windows PowerShell: Remove-Item -Recurse -Force build,dist,*egg-info -ErrorAction SilentlyContinue
```

然后重复第 3 步。

### 5. 本地验证安装

从 wheel 安装到当前环境：

```bash
pip install dist/weakagent-0.2.5-py3-none-any.whl
```

版本号以 `pyproject.toml` 里 `[project]` 的 `version` 为准，请替换为实际生成的 wheel 文件名。

或从源码包安装：

```bash
pip install dist/weakagent-0.2.5.tar.gz
```

开发阶段也可**可编辑安装**（不生成 `dist`，直接链到源码）：

```bash
pip install -e .
```

---

**说明：** 发布到 PyPI 时，除上述构建外，还需配置 PyPI 账号与 `twine upload dist/*` 等步骤；仅本地或内网分发时，分发 `dist/` 下的文件即可。
