"""Run an eval and get the results back as a table.

``AgentEvaluator`` asserts when a threshold is missed, which is what a pytest gate wants. In the
notebook we want to look at the scores either way, so this wraps it, keeps its per-invocation CSV,
and turns the assertion into a ``passed`` flag.
"""

import asyncio
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from google.adk.evaluation.agent_evaluator import AgentEvaluator
from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_set import EvalSet

import concierge_agent.agent
from workshop_eval.criteria import GRADER_NAMES

AGENT_MODULE = "concierge_agent.agent"
ANSWER_PREVIEW_CHARS = 70


def gate_failures(rows: pd.DataFrame) -> pd.DataFrame:
    """The (case, grader) pairs that missed their threshold, from ``AgentEvaluator``'s CSV.

    Scores are averaged over the runs before the comparison, as ``AgentEvaluator`` does. Cost
    metrics have no threshold and are left out.

    :param rows: the per-invocation CSV written with ``output_file``.
    :return: one row per failure: case, grader, average score, threshold and the first answer,
        shortened.
    """
    graded = rows[rows["threshold"].notna()]
    if graded.empty:
        return pd.DataFrame(columns=["case", "grader", "score", "threshold", "answer"])
    per_case = graded.groupby(["eval_id", "metric_name"], sort=False).agg(
        score=("score", "mean"), threshold=("threshold", "first"),
        answer=("actual_response", "first"))
    failed = per_case[per_case["score"].isna() | (per_case["score"] < per_case["threshold"])]
    failed = failed.reset_index().rename(columns={"eval_id": "case", "metric_name": "grader"})
    failed["grader"] = failed["grader"].map(lambda m: GRADER_NAMES.get(m, m))
    failed["score"] = failed["score"].round(2)
    failed["answer"] = failed["answer"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True)
    failed["answer"] = failed["answer"].map(
        lambda a: a if len(a) <= ANSWER_PREVIEW_CHARS else a[:ANSWER_PREVIEW_CHARS - 1] + "…")
    return failed[["case", "grader", "score", "threshold", "answer"]]


def gate_report(rows: pd.DataFrame, adk_message: str) -> str:
    """A short failure report for the gate: which case missed which threshold.

    :param rows: the per-invocation CSV written with ``output_file``.
    :param adk_message: ``AgentEvaluator``'s assertion message, kept for failures the CSV cannot
        show (a run that produced no scores at all).
    :return: the report.
    """
    failed = gate_failures(rows)
    lines = ["The gate blocked this release. Cases below their threshold "
             "(score = average over the runs):", ""]
    lines.append(failed.to_string(index=False) if not failed.empty else "(none in the scores)")
    other = [line for line in adk_message.splitlines()[1:]
             if line.strip() and "Failed. Expected" not in line]
    if other:
        lines += ["", "Also reported by ADK:", *other]
    return "\n".join(lines)


@dataclass
class EvalReport:
    """Results of one eval run.

    :param rows: one row per metric, per case, per run, as written by ``AgentEvaluator``.
    :param passed: True when every metric met its threshold.
    :param failures: the failure report, empty when passed.
    """

    rows: pd.DataFrame
    passed: bool
    failures: str

    def scores(self) -> pd.DataFrame:
        """Average score per case and metric across runs.

        :return: cases as rows, metrics as columns.
        """
        return self.rows.pivot_table(
            index="eval_id", columns="metric_name", values="score", aggfunc="mean"
        ).round(2)

    def spread(self) -> pd.DataFrame:
        """Lowest and highest score per case and metric across runs.

        :return: cases as rows, (metric, min/max) as columns.
        """
        return self.rows.pivot_table(
            index="eval_id", columns="metric_name", values="score", aggfunc=["min", "max"]
        ).round(2)

    def answers(self) -> pd.DataFrame:
        """The agent's answers and tool calls, one row per case and run.

        :return: prompt, actual tool calls and actual response.
        """
        first_metric = self.rows["metric_name"].iloc[0]
        cols = ["eval_id", "prompt", "actual_tool_calls", "actual_response"]
        return self.rows.loc[self.rows["metric_name"] == first_metric, cols].reset_index(drop=True)

    def print_answers(self) -> None:
        """Print every answer in full, with its case id, question and tool calls, for reading and
        labelling (a table cuts long answers short)."""
        for row in self.answers().itertuples():
            tools = re.findall(r"\bname='([^']+)'", str(row.actual_tool_calls))
            print(f"=== {row.eval_id}\nQ:     {row.prompt}\nTools: {', '.join(tools) or 'none'}\n"
                  f"A:     {row.actual_response}\n")


def use_release(version: str) -> None:
    """Make the evaluator test another Concierge release in this process.

    :param version: ``"v1"`` or ``"v2"``.
    """
    concierge_agent.agent.root_agent = concierge_agent.agent.build_agent(version)


async def run_eval(eval_set: EvalSet, eval_config: EvalConfig, num_runs: int = 1) -> EvalReport:
    """Run every case ``num_runs`` times and grade it.

    :param eval_set: the cases.
    :param eval_config: the grading configuration (see ``workshop_eval.criteria``).
    :param num_runs: repetitions per case; scores are averaged before the threshold check.
    :return: the report.
    """
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "results.csv"
        try:
            await AgentEvaluator.evaluate_eval_set(
                agent_module=AGENT_MODULE,
                eval_set=eval_set,
                eval_config=eval_config,
                num_runs=num_runs,
                print_detailed_results=False,
                output_file=str(output),
            )
            passed, failures = True, ""
        except AssertionError as error:
            passed, failures = False, str(error)
        rows = pd.read_csv(output) if output.exists() else pd.DataFrame()
    return EvalReport(rows=rows, passed=passed, failures=failures)


def run_eval_sync(eval_set: EvalSet, eval_config: EvalConfig, num_runs: int = 1) -> EvalReport:
    """Blocking version of ``run_eval`` for scripts.

    :param eval_set: the cases.
    :param eval_config: the grading configuration.
    :param num_runs: repetitions per case.
    :return: the report.
    """
    return asyncio.run(run_eval(eval_set, eval_config, num_runs))
