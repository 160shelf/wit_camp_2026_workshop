"""The regression gate: the shipped Concierge must pass the core suite on a real model.

Runs in CI. Needs a model backend (see ``concierge_agent.backend``); ``CONCIERGE_VERSION``
selects the release under test and ``EVAL_NUM_RUNS`` the repetitions per case.

ADK's own report prints six tables per case and does not say which case failed, so it is
switched off. Instead, on failure the test prints a short list of the cases that missed a
threshold and why. On GitHub Actions it also writes a table of every score to the run's summary
page and marks each miss as an error on the pull request.
"""

import os
import sys

import pandas as pd
import pytest
from google.adk.evaluation.agent_evaluator import AgentEvaluator

from workshop_eval.cases import load_eval_set
from workshop_eval.criteria import build_eval_config
from workshop_eval.run import AGENT_MODULE, gate_annotations, gate_report, gate_summary_markdown

NUM_RUNS = int(os.environ.get("EVAL_NUM_RUNS", "3"))


def _publish_on_github(rows: pd.DataFrame, passed: bool) -> None:
    """Summary page and pull-request annotations, when running on GitHub Actions."""
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as page:
            page.write(gate_summary_markdown(rows, passed, NUM_RUNS))
    if os.environ.get("GITHUB_ACTIONS") == "true":
        # Written past pytest's capture so GitHub reads them from the log.
        for line in gate_annotations(rows):
            print(line, file=sys.__stdout__, flush=True)


@pytest.mark.model
async def test_core_suite_passes_the_gate(tmp_path):
    results = tmp_path / "results.csv"
    failure = None
    try:
        await AgentEvaluator.evaluate_eval_set(
            agent_module=AGENT_MODULE,
            eval_set=load_eval_set(),
            eval_config=build_eval_config("gate"),
            num_runs=NUM_RUNS,
            print_detailed_results=False,
            output_file=str(results),
        )
    except AssertionError as error:
        failure = error
    rows = pd.read_csv(results) if results.exists() else pd.DataFrame(columns=["threshold"])
    _publish_on_github(rows, passed=failure is None)
    if failure is not None:
        pytest.fail(gate_report(rows, str(failure), NUM_RUNS), pytrace=False)
