"""Tests for the base agent interface."""

import pytest
from app.agents.base import BaseAgent


def test_base_agent_is_abstract():
    """BaseAgent should not be instantiatable directly."""
    with pytest.raises(TypeError):
        BaseAgent(llm=None, memory=None)  # type: ignore
