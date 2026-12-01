"""Compare the LLM judge's verdicts with a human's, before trusting the judge as a gate."""

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from workshop_eval.run import EvalReport

# Fewer labels than this and agreement says more about luck than about the judge.
MIN_LABELS = 5


def judge_verdicts(report: EvalReport, metric: str, threshold: float) -> pd.Series:
    """Turn the judge's scores into pass/fail per case.

    :param report: a report that includes ``metric``.
    :param metric: the judge metric, e.g. ``"final_response_match_v2"``.
    :param threshold: score at or above which the judge says "pass".
    :return: eval id to True (pass) or False (fail).
    """
    scores = report.scores()[metric]
    return scores.dropna() >= threshold


def agreement(human: dict[str, bool | None], judge: pd.Series) -> dict:
    """Measure how often the judge agrees with your labels.

    :param human: eval id to your verdict (True = the answer is good); ``None`` means not labelled
        yet, and that case is skipped.
    :param judge: eval id to the judge's verdict, from ``judge_verdicts``.
    :return: the number of cases compared, the share of cases where both agree, and Cohen's kappa
        (agreement beyond chance; 1 is perfect, 0 is no better than chance). With fewer than
        ``MIN_LABELS`` labelled cases, agreement and kappa are None and ``message`` says why.
    """
    ids = [i for i, label in human.items() if label is not None and i in judge.index]
    if len(ids) < MIN_LABELS:
        return {"cases": len(ids), "agreement": None, "kappa": None,
                "message": f"Only {len(ids)} cases labelled. Replace None with True or False for "
                           f"at least {MIN_LABELS} cases, then run this cell again."}
    ours, theirs = [bool(human[i]) for i in ids], [bool(judge[i]) for i in ids]
    agree = sum(a == b for a, b in zip(ours, theirs, strict=True)) / len(ids)
    return {"cases": len(ids), "agreement": round(agree, 2),
            "kappa": round(cohen_kappa_score(ours, theirs), 2)}
