"""Tests for the pipeline guard decorator."""
import pytest
from agents.pipeline_guards import safe_agent
from langchain_core.messages import AIMessage


class TestSafeAgent:
    @pytest.mark.asyncio
    async def test_passes_through_on_success(self):
        @safe_agent()
        async def good_agent(state):
            return {"status": "done", "value": 42}

        result = await good_agent({})
        assert result["status"] == "done"
        assert result["value"] == 42

    @pytest.mark.asyncio
    async def test_catches_exception(self):
        @safe_agent(fallback_status="agent_complete")
        async def broken_agent(state):
            raise ValueError("Something went wrong")

        result = await broken_agent({"errors": []})
        assert result["status"] == "agent_complete"
        assert "messages" in result
        assert isinstance(result["messages"][0], AIMessage)
        assert "Something went wrong" in result["messages"][0].content

    @pytest.mark.asyncio
    async def test_appends_error_to_state(self):
        @safe_agent()
        async def broken(state):
            raise RuntimeError("DB connection failed")

        state = {"errors": ["prev_error"]}
        result = await broken(state)
        assert len(state["errors"]) == 2
        assert "DB connection failed" in state["errors"][1]

    @pytest.mark.asyncio
    async def test_preserves_function_name(self):
        @safe_agent()
        async def my_agent(state):
            return {}

        assert my_agent.__name__ == "my_agent"
