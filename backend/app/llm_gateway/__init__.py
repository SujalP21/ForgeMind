"""
LLM Gateway package — unified multi-provider interface for LLM access.

Architecture reference: Section 2.8

Provides:
- BaseProvider: abstract async interface for all LLM providers
- GeminiProvider, ClaudeProvider, OpenAICompatProvider: concrete implementations
- ProviderRouter: model → provider routing with fallback chains
- CostCalculator: per-model token pricing
- LLMGateway: unified facade used by agents
"""

from app.llm_gateway.gateway import LLMGateway

__all__ = ["LLMGateway"]
