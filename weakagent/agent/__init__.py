"""Agent module for WeakAgent."""

import sys as _sys

from .base import BaseAgent
from .implementations import brief, chat, echo, multi_react, research_agent, task_crud, toolcall
from .implementations.brief import BriefAgent, BriefReActAgent
from .factory import AgentFactory, AgentSpec
from .implementations.multi_react import BriefReActMultiAgent
from .runtime import AgentRuntime
from .implementations.toolcall import ToolCallAgent
from .implementations.research_agent import ResearchAgent
from .implementations.chat import ChatAgent
from .implementations.code import CodeAgent
from .implementations.task_crud import TaskCrudAgent

# Preserve imports from before the concrete agents moved into implementations.
brief_react = brief
for _name, _module in (
    ("brief", brief),
    ("brief_react", brief_react),
    ("chat", chat),
    ("echo", echo),
    ("multi_react", multi_react),
    ("research_agent", research_agent),
    ("task_crud", task_crud),
    ("toolcall", toolcall),
):
    _sys.modules[f"{__name__}.{_name}"] = _module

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
    "CodeAgent",
    "TaskCrudAgent",
]
