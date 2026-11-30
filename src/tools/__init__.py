"""
Tools package - every assistant tool lives in its own subfolder:

    src/tools/ats/     ATS Resume Analyzer (first tool)
    src/tools/ocr/     NVIDIA vision OCR shared by file-processing tools

Public entry point (called once from main.py at startup, Step 2.9):

    from src.tools import register_builtin_tools
    register_builtin_tools()

It:
1. Ensures the Supabase `tools_registry` table exists and seeds it with the
   FULL description of every built-in tool (what it does, how to use it,
   which parameters it needs, examples) so the LLM agent can always read
   its own documentation from the database.
2. Registers each enabled tool with the Router Agent (register_tool), so
   prompts can be routed to  intent="tools"  with  tool="<name>".
3. Publishes the compact tool list into the router system prompt
   (router_agent.set_tools_prompt) built from the registry table.

REST helpers for the registry live in src/tools/registry.py; the registry
is also exposed over HTTP via GET /v1/tools (src/tools/api.py).
"""

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Shared registry instance (set by register_builtin_tools, used by the API).
REGISTRY: Optional[Any] = None


def _builtin_fn(name: str):
    """Map a registry tool name to its implementation (or None)."""
    if name == "ats":
        from src.tools.ats.ats_tool import run_ats_tool
        return run_ats_tool
    return None


def register_builtin_tools(url: Optional[str] = None,
                           api_key: Optional[str] = None,
                           db_url: Optional[str] = None) -> Dict[str, Any]:
    """
    Ensure the tools_registry table, seed built-in tools, register the
    enabled ones with the Router Agent. Never raises - failures degrade to
    warnings (the assistant keeps working without tools).
    """
    global REGISTRY
    from src.tools.registry import ToolRegistry

    registry = ToolRegistry(url=url, api_key=api_key, db_url=db_url)
    REGISTRY = registry

    status: Dict[str, Any] = {
        "registry": False,      # tools_registry table ready in Supabase
        "seeded": False,        # built-in tool docs upserted
        "registered": [],       # tool names registered with the router
        "prompt_set": False,    # router system prompt updated from the table
    }

    if registry.ensure_table():
        status["registry"] = True
        status["seeded"] = registry.seed_defaults()
    else:
        logger.warning("Tools: tools_registry table unavailable - "
                       "falling back to in-code tool docs.")

    from src.agents.router_agent import register_tool, set_tools_prompt

    registered: List[str] = []
    for tool in registry.iter_tools(enabled_only=True):
        name = str(tool.get("name") or "").strip()
        if not name:
            continue
        fn = _builtin_fn(name)
        if fn is None:
            logger.warning("Tools: registry row %r has no built-in "
                           "implementation - skipped.", name)
            continue
        register_tool(name, tool.get("title") or name, fn)
        registered.append(name)
    status["registered"] = registered

    # Compact per-tool docs for the Router Agent system prompt (built from
    # the registry table so the LLM agent knows how to use each tool).
    set_tools_prompt(registry.tools_prompt_text())
    status["prompt_set"] = True

    logger.info("Tools: %s registry table, seeded=%s, registered tool(s): %s",
                "ready" if status["registry"] else "UNAVAILABLE",
                status["seeded"], registered)
    return status
