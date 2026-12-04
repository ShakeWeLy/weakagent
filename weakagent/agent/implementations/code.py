from weakagent.prompt.code import SYSTEM_PROMPT

from .toolcall import ToolCallAgent


class CodeAgent(ToolCallAgent):
    """Tool-calling agent for software development in a workspace."""

    name: str = "code"
    description: str = "Explores a workspace, makes code changes, and verifies them."
    system_prompt: str = SYSTEM_PROMPT
