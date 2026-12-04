from pydantic import Field

from weakagent.prompt.code import SYSTEM_PROMPT
from weakagent.tools import ToolCollection
from weakagent.tools.files import (
    GrepTool,
    ListFilesTool,
    PatchFileTool,
    ReadFileTool,
    WriteFileTool,
)

from .toolcall import ToolCallAgent, _default_tool_collection


class CodeAgent(ToolCallAgent):
    """Tool-calling agent for software development in a workspace."""

    name: str = "code"
    description: str = "Explores a workspace, makes code changes, and verifies them."
    system_prompt: str = SYSTEM_PROMPT
    available_tools: ToolCollection = Field(
        default_factory=lambda: _default_tool_collection(
            ListFilesTool(), GrepTool(), ReadFileTool(), PatchFileTool(), WriteFileTool()
        )
    )
