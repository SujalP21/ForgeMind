"""
LLM Gateway package — unified multi-provider interface for LLM access.

Architecture reference: Section 2.8

Provides:
- ModelCapability, RoutingMode, ModelTier: capability/routing enums
- ModelDefinition: model metadata dataclass
- BaseProvider: abstract async interface for all LLM providers
- GeminiProvider, ClaudeProvider, OpenAICompatProvider: concrete implementations
- ModelRouter: capability-based model selection engine
- ProviderRegistry: dynamic provider management
- CostCalculator: per-model token pricing from catalog
- LLMGateway: unified facade used by agents
"""

from app.llm_gateway.capabilities import ModelCapability, ModelTier, RoutingMode
from app.llm_gateway.gateway import LLMGateway

__all__ = [
    "ModelCapability",
    "ModelTier",
    "RoutingMode",
    "LLMGateway",
]
