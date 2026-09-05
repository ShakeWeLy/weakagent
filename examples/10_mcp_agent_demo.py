"""
Runtime loop + Skills + MCP combined demo.

Flow:
  skills/ + workspace/skills/  -> <available_skills> in act system prompt
  config.toml [mcp]            -> MCP tools merged into agent
  AgentRuntime.run_loop()      -> interactive You> loop, session transcript persists

Prerequisites:
  - config.toml: [llm.fast], [skills], [mcp] (Record App on :3001 if using MCP)
  - Optional: skills/demo-skill/SKILL.md

Run from project root:

    python examples/10_mcp_agent_demo.py
    python examples/10_mcp_agent_demo.py --request "列出待办"
    python examples/10_mcp_agent_demo.py --load-last-session
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pydantic import ConfigDict, Field

from weakagent.agent import AgentFactory, AgentRuntime, AgentSpec, BriefReActAgent
from weakagent.llm.llm import LLM
from weakagent.mcp import load_mcp_settings
from weakagent.prompt.brief_react import ACT_SYSTEM_PROMPT, THINK_SYSTEM_PROMPT
from weakagent.schemas.tool import TOOL_CHOICE_TYPE, ToolChoice
from weakagent.skills.manager import SkillManager
from weakagent.tools import ToolCollection, Terminate
from weakagent.tools.files import ReadFileTool
from weakagent.tools.mcp import create_mcp_management_tools
from weakagent.utils.logger import logger
SYSTEM_PROMPT = """## Skills
When the user task matches an entry in <available_skills>, use the `read` tool to load
the skill file at <location> (usually SKILL.md), then follow its instructions.

## MCP (Record App)
Use the local `list_mcp_tools` tool to discover MCP servers and remote tools.
Then use `run_mcp_tool` with `server_id`, `tool_name`, and `arguments`.
Read current state with list_* before mutating. Do not invent data.
"""

COMBINED_ACT_PROMPT = f"""{ACT_SYSTEM_PROMPT.rstrip()}

{SYSTEM_PROMPT.strip()}
"""


def _build_demo_tools() -> ToolCollection:
    """Mount local tools and MCP management tools when MCP is enabled."""
    tools = [Terminate(), ReadFileTool()]
    if load_mcp_settings().enabled:
        tools.extend(create_mcp_management_tools())
    return ToolCollection(*tools)


class RuntimeSkillsMCPAgent(BriefReActAgent):
    """Brief ReAct agent: runtime loop + skills catalog + MCP tools."""

    name: str = "runtime_skills_mcp"
    description: str = "Interactive agent with skills and external MCP"
    think_system_prompt: str = THINK_SYSTEM_PROMPT
    act_system_prompt: str = COMBINED_ACT_PROMPT
    available_tools: ToolCollection = _build_demo_tools()
    tool_choices: TOOL_CHOICE_TYPE = ToolChoice.AUTO  # type: ignore
    special_tool_names: List[str] = Field(default_factory=lambda: [Terminate().name])
    skills_enabled: bool = True
    max_steps: int = 12
    verbose: bool = True
    only_last_result: bool = True
    # AgentRuntime and long-memory tools attach their internal context lazily.
    model_config = ConfigDict(extra="allow")


def _print_skills_catalog() -> None:
    """List enabled skills from builtin + workspace directories."""
    mgr = SkillManager()
    entries = mgr.filter_skills()
    print("=== Skills (enabled) ===")
    if not entries:
        print("  (none — add skills under skills/ or workspace/skills/)")
        return
    for e in entries:
        desc = (e.skill.description or "")[:70]
        print(f"  - {e.skill.name}: {desc}")
        print(f"    file: {e.skill.file_path}")


def _print_mcp_tools(agent: RuntimeSkillsMCPAgent) -> None:
    """Show the local MCP management tools available to the Agent."""
    print("=== MCP tools ===")
    names = ("list_mcp_tools", "run_mcp_tool")
    mounted = [name for name in names if name in agent.available_tools.tool_map]
    if mounted:
        for name in mounted:
            print(f"  - {name}")
    else:
        print("  (none — set [mcp].enabled = true in config.toml)")


async def run_interactive_loop(
    *,
    first_request: Optional[str] = None,
    load_last_session: bool = False,
    last_session_messages: int = 10,
    use_long_memory: bool = False,
    user_id: Optional[str] = "demo_user",
) -> None:
    """Create agent with MCP management tools, then run the CLI loop.

    Args:
        first_request: Optional first user message (skips first You> prompt).
        load_last_session: Hydrate short/session memory from the prior sqlite session.
        last_session_messages: How many prior messages to load (-1 = all).
        use_long_memory: Enable long memory on agent init; extract on loop exit.
        user_id: agent.user_id for session, conversation, and long_term_memory rows.
    """
    mcp_settings = load_mcp_settings()
    print(f"MCP enabled: {mcp_settings.enabled}")

    factory = AgentFactory()
    factory.register_spec(
        "runtime_skills_mcp",
        AgentSpec(
            agent_cls=RuntimeSkillsMCPAgent,
            default_kwargs={"name": "runtime_skills_mcp_agent"},
            description="Runtime loop with skills + MCP",
        ),
    )

    runtime = await AgentRuntime.instance(factory=factory)
    # Stable agent_id so --load-last-session can find prior loop sessions in sqlite.
    stable_agent_id = "runtime_skills_mcp_demo"
    agent_id = runtime.create_agent(
        "runtime_skills_mcp",
        agent_id=stable_agent_id,
        name="runtime_skills_mcp_agent",
        llm=LLM(config_name="fast"),
        user_id=user_id,
        use_long_memory=use_long_memory,
    )
    agent = runtime.get(agent_id)
    assert isinstance(agent, RuntimeSkillsMCPAgent)

    _print_skills_catalog()
    _print_mcp_tools(agent)

    print("\n=== Runtime loop (type exit / quit / q to end) ===")
    print("Layers: session transcript (跨轮) | skills | MCP tools\n")

    try:
        await runtime.run_loop(
            agent_id,
            request=first_request,
            load_last_session=load_last_session,
            last_session_messages=last_session_messages,
        )
    except Exception:
        logger.exception("Failed to run interactive loop")
    finally:
        # run_loop already cleanup(agent_id); reset singleton for clean re-run in tests
        AgentRuntime._instance = None


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="AgentRuntime.run_loop + skills + MCP",
    )
    parser.add_argument(
        "--request",
        default=None,
        help="Optional first user message before interactive prompts",
    )
    parser.add_argument(
        "--load-last-session",
        action="store_true",
        help="Load raw messages from the previous runtime session (default: last 10)",
    )
    parser.add_argument(
        "--last-session-messages",
        type=int,
        default=10,
        help="How many raw messages to load (-1 = all). Used with --load-last-session",
    )
    parser.add_argument(
        "--use-long-memory",
        action="store_true",
        help="Enable long memory on agent init; extract from session on loop exit",
    )
    parser.add_argument(
        "--user-id",
        default="demo_user",
        help="agent.user_id for session / conversation / long memory",
    )
    args = parser.parse_args()

    try:
        await run_interactive_loop(
            first_request=args.request,
            load_last_session=args.load_last_session,
            last_session_messages=args.last_session_messages,
            use_long_memory=args.use_long_memory,
            user_id=args.user_id or None,
        )
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
