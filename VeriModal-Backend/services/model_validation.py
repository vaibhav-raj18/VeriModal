"""Reads the recorded held-out evaluation of the visual model, if any.

The evaluation report is produced by ``scripts/evaluate_model.py`` from
labelled data the user supplies. If it does not exist, the model is reported
as UNVALIDATED and the fusion stage will not issue a confident verdict.
Nothing in this file creates or edits metrics.
"""

import json

from config import (
    EVALUATION_REPORT_PATH,
    VALIDATION_MIN_ACCURACY,
    VALIDATION_MIN_SAMPLES,
)


def load_evaluation_report():
    if not EVALUATION_REPORT_PATH.exists():
        return None
    try:
        return json.loads(EVALUATION_REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def get_validation_status():
    report = load_evaluation_report()
    if report is None:
        return {
            "validated": False,
            "status": "unvalidated",
            "reason": (
                "No held-out evaluation report found "
                f"({EVALUATION_REPORT_PATH.name}). Run scripts/evaluate_model.py "
                "on labelled data to produce one."
            ),
            "metrics": None,
        }

    metrics = report.get("metrics") or {}
    samples = report.get("n_samples") or metrics.get("n_samples") or 0
    accuracy = metrics.get("accuracy")

    problems = []
    if not isinstance(accuracy, (int, float)):
        problems.append("report has no accuracy value")
    elif accuracy < VALIDATION_MIN_ACCURACY:
        problems.append(
            f"measured accuracy {accuracy:.3f} is below the "
            f"{VALIDATION_MIN_ACCURACY:.2f} reliability gate"
        )
    if samples < VALIDATION_MIN_SAMPLES:
        problems.append(
            f"only {samples} evaluation samples (need at least {VALIDATION_MIN_SAMPLES})"
        )
    if report.get("label_mapping_warning"):
        problems.append("report flags a possible inverted class mapping")

    return {
        "validated": not problems,
        "status": "validated" if not problems else "insufficient",
        "reason": None if not problems else "; ".join(problems),
        "metrics": metrics,
        "n_samples": samples,
        "dataset": report.get("dataset"),
        "evaluated_at": report.get("evaluated_at"),
        "unit": report.get("unit"),
    }
