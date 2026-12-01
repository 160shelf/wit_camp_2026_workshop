"""Helpers for chatting with the agent from a notebook and seeing its trajectory."""

from __future__ import annotations

import json
import uuid

from google.adk.runners import InMemoryRunner
from google.genai import types

from .agent import build_agent

APP_NAME = "workshop_concierge"


async def ask(question: str, version: str = "v1", model: str | None = None, show: bool = True) -> dict:
    """Send one question to a fresh agent session.

    Returns {"question", "answer", "tool_calls": [{"name", "args"}], "tool_results": [...]}.
    In Jupyter, call it with `await ask("...")`.
    """
    runner = InMemoryRunner(agent=build_agent(version, model), app_name=APP_NAME)
    session = await runner.session_service.create_session(app_name=APP_NAME, user_id="notebook")
    calls, results, answer = [], [], ""
    async for event in runner.run_async(
        user_id="notebook", session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text=question)]),
    ):
        for fc in event.get_function_calls():
            calls.append({"name": fc.name, "args": dict(fc.args or {})})
        for fr in event.get_function_responses():
            results.append({"name": fr.name, "response": fr.response})
        if event.is_final_response() and event.content and event.content.parts:
            answer = "".join(p.text or "" for p in event.content.parts)
    answer = answer.strip()
    out = {"question": question, "answer": answer, "tool_calls": calls, "tool_results": results,
           "run_id": uuid.uuid4().hex[:8]}
    if show:
        print(f"Q: {question}")
        for c in calls:
            print(f"   -> {c['name']}({json.dumps(c['args'], ensure_ascii=False)})")
        print(f"A: {answer}\n")
    return out
