"""Agent-facing tools for discovering and invoking configured MCP tools."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from weakagent.mcp.client import MCPClients, create_mcp_clients_from_config
from weakagent.mcp.config import load_mcp_settings
from weakagent.tools.base import BaseTool, ToolExecutionResult


class MCPToolContext:
    """Lazily manage one MCP connection shared by the management tools."""

    def __init__(self) -> None:
        self.clients: Optional[MCPClients] = None

    async def get_clients(self) -> MCPClients:
        """Connect configured MCP servers once and return their client collection."""
        if self.clients is None:
            self.clients = await create_mcp_clients_from_config()
        return self.clients

    async def close(self) -> None:
        """Close all MCP sessions owned by this context."""
        if self.clients is not None:
            await self.clients.disconnect()
            self.clients = None


class ListMCPToolsTool(BaseTool):
    """List configured MCP servers and their remotely available tools."""

    name = "list_mcp_tools"
    description = (
        "List enabled MCP servers, descriptions, and all tools available on each server."
    )
    parameters = {"type": "object", "properties": {}}

    def __init__(self, context: Optional[MCPToolContext] = None) -> None:
        self.context = context or MCPToolContext()

    async def execute(self, **kwargs: Any) -> ToolExecutionResult:
        try:
            settings = load_mcp_settings()
            clients = await self.context.get_clients()
            tools_by_server: Dict[str, list[dict[str, str]]] = {}
            for tool in clients.tools:
                tools_by_server.setdefault(tool.server_id, []).append(
                    {
                        "name": tool.original_name,
                        "description": tool.description or "",
                    }
                )

            servers = []
            for server in settings.servers:
                servers.append(
                    {
                        "id": server.id,
                        "description": server.description,
                        "transport": server.transport,
                        "url": server.url or "",
                        "tools": tools_by_server.get(server.id, []),
                    }
                )
            return self.success_response(
                json.dumps(
                    {"enabled": settings.enabled, "servers": servers},
                    ensure_ascii=False,
                    indent=2,
                )
            )
        except Exception as exc:
            return self.fail_response(f"Failed to list MCP tools: {exc}")

    async def cleanup(self) -> None:
        """Release the shared MCP sessions when the Agent is cleaned up."""
        await self.context.close()


class RunMCPTool(BaseTool):
    """Invoke one named tool on a configured MCP server."""

    name = "run_mcp_tool"
    description = (
        "Run a specific MCP tool. Use list_mcp_tools first to inspect server and tool names."
    )
    parameters = {
        "type": "object",
        "properties": {
            "server_id": {
                "type": "string",
                "description": "Configured MCP server id.",
            },
            "tool_name": {
                "type": "string",
                "description": "Original MCP tool name, without the mcp_ prefix.",
            },
            "arguments": {
                "type": "object",
                "description": "Arguments required by the selected MCP tool.",
            },
        },
        "required": ["server_id", "tool_name"],
    }

    def __init__(self, context: Optional[MCPToolContext] = None) -> None:
        self.context = context or MCPToolContext()

    async def execute(
        self,
        server_id: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> ToolExecutionResult:
        try:
            clients = await self.context.get_clients()
            target = next(
                (
                    tool
                    for tool in clients.tools
                    if tool.server_id == server_id
                    and tool.original_name == tool_name
                ),
                None,
            )
            if target is None:
                return self.fail_response(
                    f"MCP tool not found: server_id={server_id}, tool_name={tool_name}"
                )
            return await target.execute(**(arguments or {}))
        except Exception as exc:
            return self.fail_response(f"Failed to run MCP tool: {exc}")

    async def cleanup(self) -> None:
        """Release the shared MCP sessions when the Agent is cleaned up."""
        await self.context.close()


def create_mcp_management_tools() -> list[BaseTool]:
    """Create the two MCP tools with one shared connection context."""
    context = MCPToolContext()
    return [ListMCPToolsTool(context), RunMCPTool(context)]
