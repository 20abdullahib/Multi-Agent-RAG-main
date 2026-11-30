"""
Public REST view of the tool registry (mounted at /v1/tools in main.py):

  GET /v1/tools           list every registered tool with its FULL docs
  GET /v1/tools/{name}    one tool's docs

This is what the LLM agent would read to learn "what tools exist, what do
they do, which parameters do they need" - straight from the Supabase
tools_registry table.
"""

import logging

from fastapi import APIRouter, HTTPException, status

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/tools", tags=["tools"])


def _registry():
    from src.tools import REGISTRY
    if REGISTRY is None:
        # Allow use before/without the startup hook (e.g. tests).
        from src.tools.registry import ToolRegistry
        return ToolRegistry()
    return REGISTRY


@router.get("", summary="List all registered tools with their full documentation")
async def list_tools():
    """Every tool in the registry: description, usage, parameters, examples."""
    try:
        return {"tools": _registry().list_tools()}
    except Exception as e:  # pragma: no cover - defensive
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=f"Tool registry unavailable: {e}")


@router.get("/{name}", summary="Get the full documentation of one tool")
async def get_tool(name: str):
    tool = _registry().get_tool(name)
    if not tool:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"Tool '{name}' is not registered.")
    return tool
