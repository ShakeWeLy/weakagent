"""MCP tools bridge — use weakagent.mcp for client; this re-exports for convenience."""

from weakagent.mcp import MCPClients, create_mcp_clients_from_config, load_mcp_settings
from weakagent.tools.mcp.management import (
    ListMCPToolsTool,
    RunMCPTool,
    create_mcp_management_tools,
)

__all__ = [
    "MCPClients",
    "create_mcp_clients_from_config",
    "load_mcp_settings",
    "ListMCPToolsTool",
    "RunMCPTool",
    "create_mcp_management_tools",
]
