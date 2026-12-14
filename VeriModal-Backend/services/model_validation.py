"""Reads the recorded held-out evaluation of the visual model, if any.

The evaluation report is produced by ``scripts/evaluate_model.py`` from
labelled data the user supplies. If it does not exist, the model is reported
as UNVALIDATED and the fusion stage will not issue a confident verdict.
Nothing in this file creates or edits metrics.

A report only counts for the model it measured. The gate therefore also
requires that

* the report names the checkpoint it evaluated (SHA-256) and that checkpoint is
  the one currently in use,
* the preprocessing settings in use (input size, normalisation, class order)
  and the inference engine (PyTorch or ONNX Runtime) equal those the
  evaluation used, and
* the model is not a test stand-in.

Without these checks, replacing the checkpoint or changing the class order
after an evaluation would silently keep the "validated" status.
"""

import json

from config import (
    EVALUATION_REPORT_PATH,
    VALIDATION_MIN_ACCURACY,
    VALIDATION_MIN_SAMPLES,
)

_SETTING_KEYS = ("input_size", "fake_class_index", "engine")
_VECTOR_KEYS = ("mean", "std")


def load_evaluation_report():
    if not EVALUATION_REPORT_PATH.exists():
        return None
    try:
        return json.loads(EVALUATION_REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _settings_problems(report_settings, current_settings):
    """Differences between the evaluated and the in-use preprocessing settings."""
    problems = []
    if not isinstance(report_settings, dict):
        return ["the report does not record the preprocessing settings it used"]
    for key in _SETTING_KEYS:
        if report_settings.get(key) != current_settings.get(key):
            problems.append(
                f"{key} differs (evaluated with {report_settings.get(key)!r}, "
                f"in use: {current_settings.get(key)!r})"
            )
    for key in _VECTOR_KEYS:
        a, b = report_settings.get(key), current_settings.get(key)
        try:
            same = a is not None and b is not None and all(
                abs(float(x) - float(y)) < 1e-6 for x, y in zip(a, b)
            ) and len(a) == len(b)
        except (TypeError, ValueError):
            same = False
        if not same:
            problems.append(f"{key} differs (evaluated with {a!r}, in use: {b!r})")
    return problems


def get_validation_status(model_info=None):
    """Validation state of the model that is currently in use.

    ``model_info`` (supplied by the classifier module) may contain:
    ``mode`` ("checkpoint" or "test-stub"), ``settings`` (the preprocessing
    settings in use, or ``None`` before the model is loaded) and
    ``fingerprint`` (``{"sha256": ...}`` of the checkpoint file, or ``None``).
    When omitted, only the report itself is checked and the result can not be
    "validated" for a specific model.
    """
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

    info = model_info or {}
    if info.get("mode") == "test-stub":
        problems.append(
            "a test stand-in classifier is active; its output is never validated"
        )
    else:
        reported = (report.get("checkpoint") or {}).get("sha256")
        current = (info.get("fingerprint") or {}).get("sha256")
        if not reported:
            problems.append(
                "the report does not identify the checkpoint it evaluated "
                "(re-run scripts/evaluate_model.py --write-report)"
            )
        elif not current:
            problems.append("the checkpoint in use could not be identified")
        elif reported != current:
            problems.append(
                "the report was produced for a different checkpoint file than the one in use"
            )

        current_settings = info.get("settings")
        if current_settings is None:
            problems.append(
                "the model has not been loaded, so its preprocessing settings "
                "cannot be compared with the evaluation yet"
            )
        else:
            problems.extend(_settings_problems(report.get("model_settings"), current_settings))

    return {
        "validated": not problems,
        "status": "validated" if not problems else "insufficient",
        "reason": None if not problems else "; ".join(problems),
        "metrics": metrics,
        "n_samples": samples,
        "dataset": report.get("dataset"),
        "evaluated_at": report.get("evaluated_at"),
        "unit": report.get("unit"),
        "evaluated_checkpoint": report.get("checkpoint"),
    }
