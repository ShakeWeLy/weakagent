"""
Runtime loop + Skills + MCP combined demo.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pydantic import ConfigDict, Field

from weakagent.agent import AgentFactory, AgentRuntime, AgentSpec, ToolCallAgent
from weakagent.llm.llm import LLM
from weakagent.mcp import load_available_mcp_services, load_mcp_settings
from weakagent.prompt.brief_react import ACT_SYSTEM_PROMPT, THINK_SYSTEM_PROMPT
from weakagent.schemas.tool import TOOL_CHOICE_TYPE, ToolChoice
from weakagent.skills.manager import SkillManager
from weakagent.tools import ToolCollection, Terminate
from weakagent.tools.files import ReadFileTool
from weakagent.tools.mcp import create_mcp_tools
from weakagent.utils.logger import logger



def _demo_mcp_services():
    """Load available demo services from config.toml without connecting."""
    settings = load_mcp_settings()
    if not settings.enabled:
        return []
    return load_available_mcp_services(settings.servers)


def _build_demo_tools() -> ToolCollection:
    """Mount local tools and the three MCP tools when MCP is enabled."""
    tools = [Terminate(), ReadFileTool()]
    services = _demo_mcp_services()
    if services:
        tools.extend(create_mcp_tools(services))
    return ToolCollection(*tools)


class RuntimeSkillsMCPAgent(ToolCallAgent):
    """runtime loop + skills catalog + MCP tools."""
    name: str = "runtime_skills_mcp"
    description: str = "Interactive agent with skills and external MCP"
    available_tools: ToolCollection = _build_demo_tools()

    skills_enabled: bool = True
    max_steps: int = 12
    verbose: bool = True
    only_last_result: bool = True
    # AgentRuntime and long-memory tools attach their internal context lazily.
    model_config = ConfigDict(extra="allow")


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
    print(f"MCP enabled: {bool(_demo_mcp_services())}")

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
    # Keep the demo deterministic: the Agent receives this prompt on startup.
    first_request = "测试mcp, 列出2026年9月5日的todo列表"
    print(f"Input: {first_request}")
    try:
        await run_interactive_loop(
            first_request=first_request,
        )
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
