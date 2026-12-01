"""Workshop Concierge agent package.

ADK convention: the package exposes `agent.root_agent`. The tools (tools_v1,
tools_v2, retrieval, _data) do not depend on ADK, so they can be imported and
tested even where ADK is not installed.
"""

try:
    from . import agent  # noqa: F401
except ModuleNotFoundError as exc:  # ADK not installed: keep the tools importable
    if not (exc.name or "").startswith("google"):
        raise
