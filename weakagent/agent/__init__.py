"""Agent module for WeakAgent."""
from .base import BaseAgent
from .brief import BriefAgent
from .brief_react import BriefReActAgent
from .factory import AgentFactory, AgentSpec
from .multi_react import BriefReActMultiAgent
from .runtime import AgentRuntime
from .toolcall import ToolCallAgent
from .research_agent import ResearchAgent
from .chat import ChatAgent
from .task_crud import TaskCrudAgent

__all__ = [
    "BaseAgent",
    "BriefAgent",
    "BriefReActAgent",
    "BriefReActMultiAgent",
    "ToolCallAgent",
    "AgentFactory",
    "AgentSpec",
    "AgentRuntime",
    "ResearchAgent",
    "ChatAgent",
    "TaskCrudAgent",
]
