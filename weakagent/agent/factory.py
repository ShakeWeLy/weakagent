from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Type

from weakagent.agent.base import BaseAgent
from weakagent.agent.implementations.brief import BriefAgent
from weakagent.agent.implementations.chat import ChatAgent
from weakagent.agent.implementations.code import CodeAgent
from weakagent.agent.implementations.multi_react import BriefReActMultiAgent
from weakagent.agent.implementations.toolcall import ToolCallAgent
from weakagent.config.settings import AgentProfile, config, resolve_llm_config_name
from weakagent.llm import LLM
from weakagent.tools.tool_collection import ToolCollection, get_builtin_tool_registry

@dataclass
class AgentSpec:
    """Specification of one agent type in the factory registry."""

    agent_cls: Type[BaseAgent]
    default_kwargs: Dict[str, Any] = field(default_factory=dict)
    description: Optional[str] = None
    llm_profile: Optional[str] = None
    tools: Optional[tuple[str, ...]] = None

    def build_payload(self, overrides: Dict[str, Any]) -> Dict[str, Any]:
        """Merge default kwargs and call-time kwargs (call-time wins)."""
        merged = dict(self.default_kwargs)
        merged.update(overrides)
        return merged


class AgentFactory:
    """Factory for creating agents with unified dependency injection."""

    def __init__(
        self, *, default_llm_profile: Optional[str] = None,
        default_kwargs: Optional[Dict[str, Any]] = None,
    ):
        self._default_llm_profile = default_llm_profile
        self._default_kwargs = dict(default_kwargs or {})
        self._registry: Dict[str, AgentSpec] = {
            "chat": AgentSpec(agent_cls=ChatAgent),
            "toolcall": AgentSpec(agent_cls=ToolCallAgent),
            "code": AgentSpec(agent_cls=CodeAgent),
            "brief": AgentSpec(agent_cls=BriefAgent),
            "brief_react": AgentSpec(agent_cls=BriefAgent),
            "react": AgentSpec(agent_cls=BriefAgent),
            "multi_react": AgentSpec(agent_cls=BriefReActMultiAgent),
        }

        custom_agents: Dict[str, AgentProfile] = {}
        for key, profile in config.agents.items():
            if key in self._registry:
                if profile.base != key:
                    raise ValueError(
                        f"[agents.{key}] conflicts with built-in type; "
                        f"set base = {key!r} to override defaults"
                    )
                self._registry[key] = self._load_configured_spec(key, profile)
            else:
                custom_agents[key] = profile
        self.register_many(
            {
                key: self._load_configured_spec(key, profile)
                for key, profile in custom_agents.items()
            }
        )

    def _load_configured_spec(self, agent_type: str, profile: AgentProfile) -> AgentSpec:
        base = self._registry.get(profile.base)
        if base is None:
            raise ValueError(f"[agents.{agent_type}] unknown built-in base {profile.base!r}")
        if profile.llm_profile and profile.llm_profile not in config.llm:
            raise ValueError(f"[agents.{agent_type}] unknown LLM profile {profile.llm_profile!r}")

        defaults = profile.model_dump(
            exclude={"base", "system_prompt_file", "llm_profile", "tools"},
            exclude_none=True,
        )
        defaults.setdefault("name", agent_type)
        if profile.system_prompt_file:
            if profile.system_prompt is not None:
                raise ValueError(f"[agents.{agent_type}] set either system_prompt or system_prompt_file")
            prompt_path = config.resolve_path(profile.system_prompt_file)
            try:
                defaults["system_prompt"] = prompt_path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise ValueError(f"[agents.{agent_type}] cannot load prompt at {prompt_path}: {exc}") from exc

        tools = None
        if profile.tools is not None:
            if "available_tools" not in base.agent_cls.model_fields:
                raise ValueError(f"[agents.{agent_type}] base {profile.base!r} does not support tools")
            tools = tuple(profile.tools)
            if tools:
                unknown = set(tools) - get_builtin_tool_registry().keys()
                if unknown:
                    raise ValueError(f"[agents.{agent_type}] unknown tools: {', '.join(sorted(unknown))}")

        unsupported = defaults.keys() - base.agent_cls.model_fields.keys()
        if unsupported:
            raise ValueError(f"[agents.{agent_type}] unsupported fields: {', '.join(sorted(unsupported))}")
        return AgentSpec(
            agent_cls=base.agent_cls,
            default_kwargs=base.build_payload(defaults),
            description=profile.description,
            llm_profile=profile.llm_profile,
            tools=tools,
        )

    @property
    def supported_types(self) -> list[str]:
        """Get all supported agent types."""
        return sorted(self._registry.keys())

    def register_spec(self, agent_type: str, spec: AgentSpec) -> None:
        """Register a full AgentSpec for a type key."""
        self._validate_spec(agent_type, spec)
        self._registry[agent_type] = spec

    def register_many(self, mapping: Dict[str, AgentSpec]) -> None:
        """Batch register multiple AgentSpec items.

        Args:
            mapping: Dict of {agent_type: AgentSpec} to register.
        """
        for agent_type, spec in mapping.items():
            self.register_spec(agent_type, spec)

    def unregister(self, agent_type: str) -> bool:
        """Unregister an agent type.

        Returns:
            True if removed, False if not found.
        """
        if agent_type in self._registry:
            del self._registry[agent_type]
            return True
        return False

    # find spec by agent_type and build payload from kwargs
    def create(
        self,
        agent_type: str,
        *,
        config_name: Optional[str] = None,
        llm: Optional[LLM] = None,
        name: Optional[str] = None,
        **kwargs: Any,
    ) -> BaseAgent:
        """Create an agent by type with optional LLM/profile injection."""
        spec = self._registry.get(agent_type)
        if spec is None:
            raise ValueError(
                f"Unsupported agent_type: {agent_type}. "
                f"Supported types: {', '.join(self.supported_types)}"
            )

        # build payload from kwargs
        payload = {**self._default_kwargs, **spec.build_payload(kwargs)}
        if spec.tools is not None and "available_tools" not in payload:
            collection = ToolCollection()
            for tool_name in spec.tools:
                if collection.add_tool_by_name(tool_name) is None:
                    raise ValueError(f"Agent {agent_type!r} could not mount tool {tool_name!r}")
            payload["available_tools"] = collection
        payload.setdefault("agent_type", agent_type)
        if name is not None:
            payload["name"] = name
        explicit_profile = config_name or spec.llm_profile
        if explicit_profile is not None and "llm_profile" not in payload:
            payload["llm_profile"] = explicit_profile
        if llm is not None:
            payload["llm"] = llm
        elif "llm" not in payload:
            resolved = resolve_llm_config_name(
                llm_profile=explicit_profile,
                agent_type=agent_type,
                agent_name=payload.get("name"),
                factory_default_llm_profile=self._default_llm_profile,
            )
            payload["llm"] = LLM(config_name=resolved)

        return spec.agent_cls(**payload)

    @staticmethod
    def _validate_spec(agent_type: str, spec: AgentSpec) -> None:
        if not agent_type:
            raise ValueError("agent_type cannot be empty")
        if not isinstance(spec, AgentSpec):
            raise TypeError("spec must be an AgentSpec")
        if not isinstance(spec.agent_cls, type) or not issubclass(
            spec.agent_cls, BaseAgent
        ):
            raise TypeError("spec.agent_cls must be a subclass of BaseAgent")

