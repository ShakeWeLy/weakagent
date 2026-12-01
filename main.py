"""
Minimal ToolCallAgent entry: interactive CLI loop.

Uses the stock ToolCallAgent (web_search / bash / ask_human / terminate).
No MCP attach, scheduler, or skills wiring.

Run from project root:

    python main.py
    python main.py --request "用 bash 打印当前目录"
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
from weakagent.agent import AgentRuntime
from weakagent.llm.llm import LLM
from weakagent.utils.logger import logger

STABLE_AGENT_ID = "toolcall"


async def run_interactive_loop(
    *,
    first_request: Optional[str] = None,
    load_last_session: bool = False,
    last_session_messages: int = 10,
) -> None:
    """Create a plain ToolCallAgent and run the CLI adapter loop until exit/quit/q."""
    runtime = await AgentRuntime.instance()
    agent_id = runtime.create_agent(
        "toolcall",
        agent_id=STABLE_AGENT_ID,
        name="toolcall_agent",
        llm=LLM(config_name="fast"),
        mcp_enabled=False,
        skills_enabled=False,
        use_long_memory=False,
    )

    print("=== ToolCallAgent ===")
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
    parser = argparse.ArgumentParser(description="Plain ToolCallAgent CLI")
    parser.add_argument(
        "--request",
        default=None,
        help="Optional first user message before interactive prompts",
    )
    parser.add_argument(
        "--load-last-session",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Load messages from the previous runtime session",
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
