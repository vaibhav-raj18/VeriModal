r"""Inspect a PyTorch checkpoint WITHOUT PyTorch (and without running any code in it).

    python scripts\inspect_checkpoint.py                       # models\xception_model.pt
    python scripts\inspect_checkpoint.py path\to\file.pt --json report.json

This is the quick, dependency-free companion of scripts\validate_checkpoint.py.
It answers "what is in this file and does it fit the Xception architecture
the application expects?" using only NumPy and the standard library:

  1. size and SHA-256 of the file, and the ZIP integrity of the container;
  2. what the checkpoint stores (weights key, tensor/parameter counts, dtypes,
     training-only entries such as the optimiser state);
  3. whether tensor NAMES, SHAPES and ORDER match the reference architecture;
  4. whether every weight is finite and batch-norm variances are non-negative;
  5. which preprocessing facts the file does NOT record (input size, mean/std,
     class order) - those can only be settled with labelled data.

It does not run the network, so it cannot tell you whether the model is
accurate; run scripts\evaluate_model.py on labelled data for that.
Exit status: 0 = readable, compatible and finite; 1 = a problem was found;
2 = the file could not be read.
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from services.checkpoint_compat import (  # noqa: E402
    compare_shapes,
    file_fingerprint,
    locate_weights,
    shapes_of,
    strip_wrapper_prefix,
    summarize_checkpoint,
)
from services.checkpoint_reader import (  # noqa: E402
    CheckpointFormatError,
    iter_tensors,
    load_tensors,
    read_checkpoint,
)
from services.xception_reference import count_learnable_parameters, reference_state_shapes  # noqa: E402

# Facts a checkpoint may store about preprocessing and labels.
METADATA_KEYS = ("class_to_idx", "class_names", "classes", "idx_to_class", "labels",
                 "input_size", "img_size", "image_size", "mean", "std", "normalize", "transform")


def _plain(value, depth=0):
    """JSON-friendly copy of small plain-data structures (tensors become shape strings)."""
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return f"tensor{tuple(value.shape)}"
    if isinstance(value, dict):
        return {str(k): _plain(v, depth + 1) for k, v in list(value.items())[:20]}
    if isinstance(value, (list, tuple)):
        return [_plain(v, depth + 1) for v in list(value)[:20]]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return type(value).__name__


def _optimizer_summary(checkpoint):
    optimizer = checkpoint.get("optimizer_state") or checkpoint.get("optimizer")
    if not isinstance(optimizer, dict):
        return None
    summary = {"per_parameter_entries": len(optimizer.get("state", {}) or {})}
    groups = optimizer.get("param_groups")
    if isinstance(groups, list) and groups and isinstance(groups[0], dict):
        keep = ("lr", "initial_lr", "weight_decay", "betas", "eps", "decoupled_weight_decay")
        summary["hyperparameters"] = {k: _plain(groups[0][k]) for k in keep if k in groups[0]}
    return summary


def inspect(path):
    """Return a report dict; raises CheckpointFormatError / OSError if unreadable."""
    path = Path(path)
    report = {"file": str(path)}
    fingerprint = file_fingerprint(path)
    if fingerprint is None:
        raise OSError(f"{path} does not exist")
    report["size_bytes"] = fingerprint["size_bytes"]
    report["sha256"] = fingerprint["sha256"]

    try:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            report["zip"] = {"entries": len(archive.namelist()), "first_bad_entry": bad}
    except zipfile.BadZipFile as error:
        raise CheckpointFormatError(f"not a zip-based PyTorch checkpoint: {error}") from error

    checkpoint, prefix = read_checkpoint(path)
    report["archive_folder"] = prefix
    report["contents"] = summarize_checkpoint(checkpoint)
    state_dict, where = locate_weights(checkpoint)
    state_dict, _ = strip_wrapper_prefix(state_dict)
    actual = shapes_of(state_dict)

    classes = report["contents"].get("classifier_outputs")
    problems = []
    if classes is None:
        problems.append("no 'fc.weight' tensor: the classifier head was not found")
        classes = 2
    report["expected_class_count"] = classes
    expected = reference_state_shapes(num_classes=classes)
    comparison = compare_shapes(actual, expected)
    comparison["same_order"] = [k for k in actual if not k.endswith("num_batches_tracked")] == \
                               [k for k in expected if not k.endswith("num_batches_tracked")]
    comparison["learnable_parameters_in_reference"] = count_learnable_parameters(expected)
    report["architecture"] = comparison
    if not comparison["compatible"]:
        problems.append(comparison["message"])

    float_refs = {n: r for n, r in state_dict.items() if r.dtype.startswith("float")}
    values = load_tensors(path, prefix, float_refs)
    non_finite = sorted(n for n, v in values.items() if not np.isfinite(v).all())
    negative_var = sorted(n for n, v in values.items()
                          if n.endswith("running_var") and (v < 0).any())
    report["weights"] = {
        "float_tensors": len(values),
        "non_finite_tensors": non_finite[:10],
        "negative_running_var": negative_var[:10],
        "min": float(min(v.min() for v in values.values())),
        "max": float(max(v.max() for v in values.values())),
    }
    if "fc.weight" in values:
        report["classifier"] = {"weight_shape": list(values["fc.weight"].shape),
                                "bias": [round(float(b), 4) for b in values["fc.bias"].ravel()]}
    counters = {int(load_tensors(path, prefix, {n: r})[n]) for n, r in state_dict.items()
                if n.endswith("num_batches_tracked")}
    report["batch_norm_counters"] = sorted(counters)
    if non_finite:
        problems.append(f"{len(non_finite)} tensor(s) contain NaN/Inf")
    if negative_var:
        problems.append(f"{len(negative_var)} batch-norm running_var tensor(s) are negative")

    if isinstance(checkpoint, dict):
        report["optimizer"] = _optimizer_summary(checkpoint)
        report["scalar_entries"] = {k: v for k, v in checkpoint.items()
                                    if isinstance(v, (int, float, str)) and not isinstance(v, bool)}
        report["recorded_metadata"] = [k for k in checkpoint if str(k).lower() in METADATA_KEYS]
        report["not_recorded"] = [k for k in ("class_to_idx", "input_size", "mean", "std")
                                  if k not in checkpoint]
    report["tensors_total"] = sum(1 for _ in iter_tensors(checkpoint))
    report["problems"] = problems
    return report


def print_report(report):
    contents = report["contents"]
    print(f"File     : {report['file']}")
    print(f"Size     : {report['size_bytes']:,} bytes")
    print(f"SHA-256  : {report['sha256']}")
    print(f"Container: zip, {report['zip']['entries']} entries, "
          f"{'all CRC32 OK' if not report['zip']['first_bad_entry'] else 'BAD ENTRY ' + report['zip']['first_bad_entry']}")
    print()
    print(f"Stores   : weights under '{contents.get('weights_key')}', "
          f"{contents.get('tensor_count')} tensors, {contents.get('parameter_count', 0):,} values, "
          f"dtypes {contents.get('dtypes')}")
    print(f"Head     : {report['expected_class_count']} output classes; "
          f"classifier bias {report.get('classifier', {}).get('bias')}")
    if contents.get("other_entries"):
        print(f"Training-only entries (ignored at inference): {', '.join(contents['other_entries'])}")
    if report.get("scalar_entries"):
        print(f"Scalar entries: {report['scalar_entries']}")
    optimizer = report.get("optimizer")
    if optimizer:
        print(f"Optimiser: {optimizer['per_parameter_entries']} per-parameter states, "
              f"{optimizer.get('hyperparameters')}")
    arch = report["architecture"]
    print()
    print(f"Architecture: {'MATCHES' if arch['compatible'] else 'DOES NOT MATCH'} the Xception reference "
          f"({arch['counts']['checkpoint']} tensors vs {arch['counts']['expected']} expected; "
          f"same order: {arch['same_order']}; {arch['learnable_parameters_in_reference']:,} learnable values)")
    if not arch["compatible"]:
        print(f"  {arch['message']}")
    weights = report["weights"]
    print(f"Weights : {weights['float_tensors']} float tensors; non-finite: {len(weights['non_finite_tensors'])}; "
          f"negative running_var: {len(weights['negative_running_var'])}; "
          f"range {weights['min']:.3g} .. {weights['max']:.3g}")
    print(f"BN update counters: {report['batch_norm_counters']}")
    print()
    print("NOT recorded in the file (cannot be confirmed from it): "
          f"{', '.join(report.get('not_recorded', [])) or 'nothing missing'}")
    print("  -> input size, normalisation and class order stay UNVERIFIED defaults until a labelled\n"
          "     evaluation (scripts\\evaluate_model.py) supports them.")
    print()
    if report["problems"]:
        for problem in report["problems"]:
            print(f"[FAIL] {problem}")
    else:
        print("[ OK ] Readable, architecture-compatible, all weights finite. This says nothing about accuracy.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", nargs="?", default=str(BACKEND / "models" / "xception_model.pt"))
    parser.add_argument("--json", metavar="FILE", help="also write the report as JSON")
    args = parser.parse_args(argv)
    try:
        report = inspect(args.checkpoint)
    except (OSError, CheckpointFormatError, ValueError, KeyError) as error:
        print(f"[FAIL] cannot inspect {args.checkpoint}: {error}")
        return 2
    print_report(report)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
