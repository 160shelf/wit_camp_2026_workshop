"""Build and load ADK eval cases without hand-writing their JSON."""

from pathlib import Path

import pandas as pd
from google.adk.evaluation.eval_case import EvalCase, IntermediateData, Invocation, SessionInput
from google.adk.evaluation.eval_rubrics import Rubric, RubricContent
from google.adk.evaluation.eval_set import EvalSet
from google.genai import types

EVALS_DIR = Path(__file__).resolve().parents[1] / "eval_data"
CORE_EVALSET = EVALS_DIR / "core.evalset.json"
TAKE_HOME_EVALSET = EVALS_DIR / "take_home.evalset.json"
APP_NAME = "workshop_concierge"
FINAL_RESPONSE_RUBRIC = "FINAL_RESPONSE_QUALITY"


def rubric(rubric_id: str, text: str) -> Rubric:
    """Build one final-response rubric: a single statement the judge checks as true or false.

    :param rubric_id: short unique id, e.g. ``"admits_missing"``.
    :param text: the statement, e.g. ``"The answer says the information is not available."``.
    :return: the rubric.
    """
    return Rubric(
        rubric_id=rubric_id,
        rubric_content=RubricContent(text_property=text),
        type=FINAL_RESPONSE_RUBRIC,
    )


def make_case(
    eval_id: str,
    query: str,
    expected_tools: list[str],
    reference: str,
    rubrics: list[Rubric] | None = None,
) -> EvalCase:
    """Build a single-turn eval case.

    :param eval_id: unique case id.
    :param query: what the user asks.
    :param expected_tools: tool names the agent should call; ``[]`` when it should call none.
    :param reference: a good answer, written from the data files.
    :param rubrics: optional case-specific rubrics for the LLM judge.
    :return: the eval case.
    """
    invocation = Invocation(
        invocation_id=f"{eval_id}-1",
        user_content=types.Content(role="user", parts=[types.Part(text=query)]),
        final_response=types.Content(role="model", parts=[types.Part(text=reference)]),
        intermediate_data=IntermediateData(
            tool_uses=[types.FunctionCall(name=name, args={}) for name in expected_tools]
        ),
    )
    return EvalCase(
        eval_id=eval_id,
        conversation=[invocation],
        session_input=SessionInput(app_name=APP_NAME, user_id="student", state={}),
        rubrics=rubrics,
    )


def load_eval_set(path: Path = CORE_EVALSET) -> EvalSet:
    """Load an evalset file.

    :param path: the ``.evalset.json`` file.
    :return: the parsed eval set.
    """
    return EvalSet.model_validate_json(path.read_text(encoding="utf-8"))


def save_eval_set(eval_set: EvalSet, path: Path) -> None:
    """Write an evalset file.

    :param eval_set: the eval set.
    :param path: destination ``.evalset.json`` file.
    """
    path.write_text(eval_set.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")


def cases_table(eval_set: EvalSet) -> pd.DataFrame:
    """Show an eval set as a readable table.

    :param eval_set: the eval set.
    :return: one row per case with query, expected tools, reference and rubrics.
    """
    rows = []
    for case in eval_set.eval_cases:
        turn = case.conversation[0]
        rows.append({
            "eval_id": case.eval_id,
            "query": turn.user_content.parts[0].text,
            "expected_tools": [t.name for t in turn.intermediate_data.tool_uses] or "none",
            "reference": turn.final_response.parts[0].text,
            "rubrics": [r.rubric_id for r in case.rubrics or []],
        })
    return pd.DataFrame(rows)


def with_cases(eval_set: EvalSet, cases: list[EvalCase], only: list[str] | None = None) -> EvalSet:
    """Return a copy of an eval set with extra cases, optionally narrowed to some ids.

    :param eval_set: the base eval set.
    :param cases: cases to append.
    :param only: keep only these eval ids, in this order; None keeps everything.
    :return: a new eval set.
    """
    all_cases = {c.eval_id: c for c in [*eval_set.eval_cases, *cases]}
    chosen = [all_cases[i] for i in only] if only else list(all_cases.values())
    return eval_set.model_copy(update={"eval_cases": chosen})
