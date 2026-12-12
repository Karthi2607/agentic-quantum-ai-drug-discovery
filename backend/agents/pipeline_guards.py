"""
Pipeline Guards — safety wrappers so no single agent failure kills the run.
Import these decorators and apply to every agent function.
"""
from __future__ import annotations
import functools
from loguru import logger


def safe_agent(fallback_status: str = "complete"):
    """
    Decorator that wraps an async agent in try/except.
    On failure: logs the error, appends to state["errors"], returns partial state
    so the pipeline continues to the next agent rather than crashing.
    """
    def decorator(fn):
        @functools.wraps(fn)
        async def wrapper(state: dict) -> dict:
            try:
                return await fn(state)
            except Exception as exc:
                agent_name = fn.__name__.replace("_agent", "")
                err_msg = f"{agent_name}: {type(exc).__name__}: {exc}"
                logger.error(f"[AGENT GUARD] {err_msg}")
                # Safely append error without crashing
                try:
                    state.setdefault("errors", []).append(err_msg)
                except Exception:
                    pass
                from langchain_core.messages import AIMessage
                return {
                    "current_agent": f"{agent_name}_failed",
                    "status":        f"{fallback_status}",
                    "messages": [AIMessage(content=f"[{agent_name.upper()}] ⚠ Error: {exc} — pipeline continues")],
                }
        return wrapper
    return decorator
