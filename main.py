"""
Interactive CLI for agents registered in AgentFactory.

Run from project root:

    python main.py
    python main.py --agent code --load-last-session --last-session-messages 20
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weakagent.adapters.output import CLIOutput
from weakagent.agent import AgentFactory, AgentRuntime
from weakagent.config.settings import config
from weakagent.utils.logger import logger


def _default_agent_type() -> str:
    """CLI default agent key from config.toml [agent_defaults].default_agent_type."""
    return config.agent_defaults.default_agent_type or "toolcall"


def _cli_factory() -> AgentFactory:
    return AgentFactory(
        default_llm_profile=config.agent_defaults.default_llm_profile or "fast",
        default_kwargs={"mcp_enabled": False, "skills_enabled": False, "use_long_memory": False},
    )


async def run_interactive_loop(
    *,
    agent_type: Optional[str] = None,
    factory: Optional[AgentFactory] = None,
    first_request: Optional[str] = None,
    load_last_session: bool = False,
    last_session_messages: int = 10,
) -> None:
    """Create the selected agent and run the CLI adapter loop until exit/quit/q."""
    agent_type = agent_type or _default_agent_type()
    runtime = await AgentRuntime.instance(factory=factory or _cli_factory())
    agent_id = runtime.create_agent(
        agent_type,
        agent_id=agent_type,
        name="toolcall_agent" if agent_type == "toolcall" else None,
    )

    agent = runtime.get(agent_id)
    print(f"=== {agent.name} ({type(agent).__name__}) ===")
    print("  exit / quit / q  — leave")
    print("  Ctrl+C           — cancel current request (twice at prompt to exit)\n")
    try:
        # CLIInput is created inside run_loop with interrupt wiring when omitted.
        await runtime.run_loop(
            agent_id,
            request=first_request,
            output_source=CLIOutput(),
            load_last_session=load_last_session,
            last_session_messages=last_session_messages,
        )
    except Exception:
        logger.exception("Failed to run interactive loop")
    finally:
        AgentRuntime._instance = None


async def main() -> None:
    parser = argparse.ArgumentParser(description="WeakAgent interactive CLI")
    try:
        factory = _cli_factory()
    except ValueError as exc:
        parser.error(str(exc))
    parser.add_argument(
        "--agent",
        choices=factory.supported_types,
        default=_default_agent_type(),
        help="Agent type to run (default: %(default)s)",
    )
    parser.add_argument(
        "--request",
        default=None,
        help="Optional first user message before interactive prompts",
    )
    parser.add_argument(
        "--load-last-session",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Load messages from the previous session of the selected agent type",
    )
    parser.add_argument(
        "--last-session-messages",
        type=int,
        default=10,
        help="How many raw messages to load (-1 = all)",
    )
    args = parser.parse_args()

    try:
        await run_interactive_loop(
            agent_type=args.agent,
            factory=factory,
            first_request=args.request,
            load_last_session=args.load_last_session,
            last_session_messages=args.last_session_messages,
        )
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
