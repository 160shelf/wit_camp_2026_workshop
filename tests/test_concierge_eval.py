"""The regression gate: the shipped Concierge must pass the core suite on a real model.

Runs in CI and in the notebook's last hands-on step. Needs a model backend (see
``concierge_agent.backend``); ``CONCIERGE_VERSION`` selects the release under test and
``EVAL_NUM_RUNS`` the repetitions per case.

ADK's own report prints six tables per case and does not say which case failed, so it is
switched off; on failure the test prints one short table of the cases that missed a threshold.
"""

import os

import pandas as pd
import pytest
from google.adk.evaluation.agent_evaluator import AgentEvaluator

from workshop_eval.cases import load_eval_set
from workshop_eval.criteria import build_eval_config
from workshop_eval.run import AGENT_MODULE, gate_report

NUM_RUNS = int(os.environ.get("EVAL_NUM_RUNS", "3"))


@pytest.mark.model
async def test_core_suite_passes_the_gate(tmp_path):
    results = tmp_path / "results.csv"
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
        rows = pd.read_csv(results) if results.exists() else pd.DataFrame(columns=["threshold"])
        pytest.fail(gate_report(rows, str(error)), pytrace=False)
