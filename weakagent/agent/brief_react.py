"""Compatibility imports for the former BriefReActAgent module."""

from .brief import BriefAgent as BriefReActAgent
from .brief import TOOL_CALL_REQUIRED

__all__ = ["BriefReActAgent", "TOOL_CALL_REQUIRED"]
