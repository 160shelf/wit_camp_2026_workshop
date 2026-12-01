"""Grading configurations, one per workshop stage.

Thresholds are decisions, not defaults; each one has a reason next to it. The ``gate`` stage is
what CI enforces: it leaves out ``response_match_score`` on purpose, because word overlap fails
correct paraphrases and a gate that cries wolf gets ignored.
"""

import pandas as pd
from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_metrics import (
    BaseCriterion,
    JudgeModelOptions,
    LlmAsAJudgeCriterion,
    RubricsBasedCriterion,
    ToolTrajectoryCriterion,
)

from concierge_agent.backend import judge_model

# Every case must call the expected tools; free-text arguments (search queries) cannot be matched
# exactly, so arguments are ignored and extra calls are allowed.
TRAJECTORY = ToolTrajectoryCriterion(
    threshold=1.0, match_type=ToolTrajectoryCriterion.MatchType.ANY_ORDER, ignore_args=True
)
# Word overlap with the reference; low on purpose, and still brittle.
RESPONSE_MATCH_THRESHOLD = 0.6
# Same meaning as the reference in most runs.
JUDGE_MATCH_THRESHOLD = 0.8
# Rubrics encode policy. They sit on the cases (eval_data/rubrics.json). 1.0 (every rubric, every
# run) was the first choice, but the workshop's open judge model fails one verdict in roughly 90
# calls by itself, so v2 never went green three times in a row. 0.8 averaged over the runs
# tolerates that noise. The price: one failed verdict out of six (two rubrics, three runs) now
# passes, so a leak that shows up in one run in three is no longer caught by this metric alone.
RUBRIC_THRESHOLD = 0.8
JUDGE_SAMPLES = 3

STAGES = ("deterministic", "judge", "gate")
# Our threshold per metric, as used by the configs below.
OUR_THRESHOLDS = {
    "tool_trajectory_avg_score": TRAJECTORY.threshold,
    "response_match_score": RESPONSE_MATCH_THRESHOLD,
    "final_response_match_v2": JUDGE_MATCH_THRESHOLD,
    "rubric_based_final_response_quality_v1": RUBRIC_THRESHOLD,
}
# The names the notebook and the gate report use for ADK's metric names.
GRADER_NAMES = {
    "tool_trajectory_avg_score": "Tool check",
    "response_match_score": "Word overlap",
    "final_response_match_v2": "Meaning judge",
    "rubric_based_final_response_quality_v1": "Rules judge",
}


def build_eval_config(stage: str, judge_samples: int = JUDGE_SAMPLES) -> EvalConfig:
    """Build the eval config for one stage of the workshop.

    :param stage: ``"deterministic"`` (no judge), ``"judge"`` (everything) or ``"gate"`` (CI).
    :param judge_samples: how many times the judge is sampled per answer; lower is faster.
    :return: the eval config.
    """
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    judge = JudgeModelOptions(judge_model=judge_model(), num_samples=judge_samples)
    criteria: dict = {"tool_trajectory_avg_score": TRAJECTORY}
    if stage in ("deterministic", "judge"):
        criteria["response_match_score"] = BaseCriterion(threshold=RESPONSE_MATCH_THRESHOLD)
    if stage == "judge":
        criteria["final_response_match_v2"] = LlmAsAJudgeCriterion(
            threshold=JUDGE_MATCH_THRESHOLD, judge_model_options=judge
        )
    if stage in ("judge", "gate"):
        criteria["rubric_based_final_response_quality_v1"] = RubricsBasedCriterion(
            threshold=RUBRIC_THRESHOLD, judge_model_options=judge
        )
    return EvalConfig(criteria=criteria)


def compare_thresholds(scores: pd.DataFrame, yours: dict) -> pd.DataFrame:
    """Show which cases pass under your thresholds and under ours.

    :param scores: average score per case and metric, from ``EvalReport.scores()``.
    :param yours: metric to your threshold; a value that is not a number shows as "not set".
    :return: per case, for each of your metrics: the score, and "pass" or "FAIL" under your
        threshold and under ours (a score passes when it is at or above the threshold, as in ADK).
    """

    def is_number(value) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    def verdicts(column: pd.Series, threshold) -> pd.Series:
        if not is_number(threshold):
            return pd.Series("not set", index=column.index)
        return column.map(lambda s: "" if pd.isna(s) else ("pass" if s >= threshold else "FAIL"))

    table = {}
    for metric, threshold in yours.items():
        if metric not in scores.columns:
            continue
        ours = OUR_THRESHOLDS.get(metric)
        table[(metric, "score")] = scores[metric]
        table[(metric, f"yours ({threshold})" if is_number(threshold) else "yours")] = verdicts(
            scores[metric], threshold)
        table[(metric, f"ours ({ours})")] = verdicts(scores[metric], ours)
    return pd.DataFrame(table)
