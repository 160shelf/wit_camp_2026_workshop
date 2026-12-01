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


# What a miss means, in the words the notebook uses.
GRADER_MEANING = {
    "Tool check": "the agent did not call the tool(s) this case expects",
    "Word overlap": "the answer shares too few words with the reference answer",
    "Meaning judge": "the judge says the answer means something different from the reference",
    "Rules judge": "the judge found a rule of this case that the answer breaks",
}
GATE_COLUMNS = ["case", "grader", "score", "threshold", "passed", "answer", "expected_tools",
                "called_tools"]


def _tool_names(calls) -> str:
    """Tool names from ADK's text form of the calls (``... name='get_schedule' ...``)."""
    names = re.findall(r"name='([^']+)'", "" if pd.isna(calls) else str(calls))
    return ", ".join(names) if names else "none"


def _preview(text, limit: int = ANSWER_PREVIEW_CHARS) -> str:
    text = re.sub(r"\s+", " ", "" if pd.isna(text) else str(text)).strip()
    return text if len(text) <= limit else text[:limit - 1] + "…"


def read_gate_results(path: Path) -> pd.DataFrame:
    """``AgentEvaluator``'s per-invocation CSV; empty when no case produced a score.

    ADK writes an empty file when every case failed before grading (the model did not answer).
    """
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=["eval_id", "metric_name", "threshold", "score"])


NO_SCORES = ("GATE: RED, but no case got a score: the agent never produced an answer to grade. "
             "Usually the model server did not answer (starting up, busy, or a wrong MODAL_URL "
             "or WORKSHOP_TOKEN). Re-run the job; if it stays like this, check the secret and "
             "the variable.")


def gate_scores(rows: pd.DataFrame) -> pd.DataFrame:
    """Every (case, grader) score of a gate run, from ``AgentEvaluator``'s CSV.

    Scores are averaged over the runs before the comparison, as ``AgentEvaluator`` does. Cost
    metrics have no threshold and are left out.

    :param rows: the per-invocation CSV written with ``output_file``.
    :return: one row per case and grader: average score, threshold, passed, the first answer
        (shortened) and the tools the case expects and the agent called in that first run.
    """
    graded = rows[rows["threshold"].notna()]
    if graded.empty:
        return pd.DataFrame(columns=GATE_COLUMNS)
    graded = graded.reindex(columns=[*graded.columns.union(
        ["actual_response", "expected_tool_calls", "actual_tool_calls"], sort=False)])
    scores = graded.groupby(["eval_id", "metric_name"], sort=False).agg(
        score=("score", "mean"), threshold=("threshold", "first"),
        answer=("actual_response", "first"), expected_tools=("expected_tool_calls", "first"),
        called_tools=("actual_tool_calls", "first"))
    scores = scores.reset_index().rename(columns={"eval_id": "case", "metric_name": "grader"})
    scores["passed"] = scores["score"].notna() & (scores["score"] >= scores["threshold"])
    scores["grader"] = scores["grader"].map(lambda m: GRADER_NAMES.get(m, m))
    scores["score"] = scores["score"].round(2)
    scores["answer"] = scores["answer"].map(_preview)
    scores["expected_tools"] = scores["expected_tools"].map(_tool_names)
    scores["called_tools"] = scores["called_tools"].map(_tool_names)
    return scores[GATE_COLUMNS]


def gate_failures(rows: pd.DataFrame) -> pd.DataFrame:
    """The (case, grader) pairs that missed their threshold; see :func:`gate_scores`."""
    scores = gate_scores(rows)
    return scores[~scores["passed"]].reset_index(drop=True)


def _evidence(failure) -> str:
    """The one line that shows why a case failed: the tools for the tool check, else the answer."""
    if failure["grader"] == "Tool check":
        return f"expected {failure['expected_tools']}; called {failure['called_tools']}"
    return f"answer: {failure['answer']}"


def gate_report(rows: pd.DataFrame, adk_message: str, num_runs: int = 1) -> str:
    """A short failure report for the gate: which case missed which threshold, and why.

    :param rows: the per-invocation CSV written with ``output_file``.
    :param adk_message: ``AgentEvaluator``'s assertion message, kept for failures the CSV cannot
        show (a run that produced no scores at all).
    :param num_runs: runs per case, for the header.
    :return: the report.
    """
    scores = gate_scores(rows)
    if scores.empty:
        detail = [line for line in adk_message.splitlines()[1:] if line.strip()]
        return "\n".join([NO_SCORES, "", "ADK reported:", *detail[:12]])
    failed = scores[~scores["passed"]]
    cases = scores["case"].nunique()
    runs = f"{num_runs} run" if num_runs == 1 else f"average of {num_runs} runs"
    lines = [f"GATE: RED. {failed['case'].nunique()} of {cases} cases missed a threshold "
             f"(score = {runs}; it must be at least the threshold).", ""]
    for _, failure in failed.iterrows():
        score = "no score" if pd.isna(failure["score"]) else f"{failure['score']:g}"
        lines += [f"  {failure['case']}  {failure['grader']}: {score}, needs "
                  f"{failure['threshold']:g}",
                  f"      {_evidence(failure)}"]
    if failed.empty:
        lines.append("  (no failing score in the results: see ADK's message below)")
    meanings = [f"  {g}: {GRADER_MEANING[g]}" for g in GRADER_MEANING
                if g in set(failed["grader"])]
    if meanings:
        lines += ["", "What a miss means:", *meanings]
    other = [line for line in adk_message.splitlines()[1:]
             if line.strip() and "Failed. Expected" not in line]
    if other:
        lines += ["", "Also reported by ADK:", *other]
    return "\n".join(lines)


def gate_summary_markdown(rows: pd.DataFrame, passed: bool, num_runs: int = 1) -> str:
    """The gate result as Markdown, for the summary page of a GitHub Actions run.

    :param rows: the per-invocation CSV written with ``output_file``.
    :param passed: True when ``AgentEvaluator`` passed the release.
    :param num_runs: runs per case.
    :return: a heading, one table of every case and grader, and the evidence for each miss.
    """
    scores = gate_scores(rows)
    if scores.empty:
        return "## ❌ Gate red: no case got a score\n\n" + NO_SCORES.split(": ", 1)[1] + "\n"
    failed = scores[~scores["passed"]]
    cases = scores["case"].nunique()
    if passed:
        lines = [f"## ✅ Gate passed: all {cases} cases met their thresholds"]
    else:
        lines = [f"## ❌ Gate blocked this release: {failed['case'].nunique()} of {cases} cases "
                 "missed a threshold"]
    lines += ["", f"Score = {'one run' if num_runs == 1 else f'average of {num_runs} runs'}; "
              "a case passes when every score is at least its threshold.", ""]
    graders = list(dict.fromkeys(scores["grader"]))
    lines += ["| case | " + " | ".join(graders) + " |", "|---|" + "---|" * len(graders)]
    for case, group in scores.groupby("case", sort=False):
        by_grader = group.set_index("grader")
        cells = []
        for grader in graders:
            if grader not in by_grader.index:
                cells.append("")
                continue
            score = by_grader.loc[grader]
            value = "no score" if pd.isna(score["score"]) else f"{score['score']:g}"
            mark = "✅" if score["passed"] else "❌"
            cells.append(f"{mark} {value} (needs {score['threshold']:g})")
        lines.append(f"| {case} | " + " | ".join(cells) + " |")
    if not failed.empty:
        lines += ["", "### Why each miss failed", ""]
        for _, failure in failed.iterrows():
            lines.append(f"- **{failure['case']}**, {failure['grader']} "
                         f"({GRADER_MEANING.get(failure['grader'], 'below threshold')}): "
                         f"{_evidence(failure)}")
    return "\n".join(lines) + "\n"


def gate_annotations(rows: pd.DataFrame) -> list[str]:
    """GitHub Actions ``::error`` lines, one per miss, shown on the pull request's checks."""
    lines = []
    for _, failure in gate_failures(rows).iterrows():
        score = "no score" if pd.isna(failure["score"]) else f"{failure['score']:g}"
        message = (f"{failure['grader']} {score}, needs {failure['threshold']:g}: "
                   f"{_evidence(failure)}").replace("%", "%25").replace("\n", " ")
        lines.append(f"::error title=Gate: {failure['case']}::{message}")
    return lines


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
