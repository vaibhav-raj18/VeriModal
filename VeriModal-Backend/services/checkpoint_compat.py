"""Torch-free helpers for inspecting and comparing model checkpoints.

Everything here works on plain dictionaries and on objects that merely have a
``.shape`` attribute (torch tensors, numpy arrays, test doubles), so it can be
unit-tested without PyTorch and reused by the diagnostic scripts.

Nothing in this module invents properties of a checkpoint. It reports what is
in the object it is given, and says so plainly when something is missing.
"""

import hashlib
import threading
from math import prod
from pathlib import Path

# Keys under which common training scripts store the weights. The owner's own
# scripts (test_xception.py, compare_preprocessing.py) read ``model_state``.
WEIGHT_KEYS = ("model_state", "state_dict", "model_state_dict", "model")

# Prefixes added when a model is wrapped (DataParallel, a Lightning module, ...).
WRAPPER_PREFIXES = ("module.", "model.", "net.")

# Top-level entries that are training bookkeeping, not weights.
TRAINING_ONLY_HINTS = ("optim", "sched", "scaler", "epoch", "step", "loss", "best")


# ------------------------------------------------------------ fingerprint --
_fingerprint_cache = {}
_fingerprint_lock = threading.Lock()


def file_fingerprint(path):
    """Size and SHA-256 of a file, cached until the file's size or mtime changes.

    Returns ``None`` when the file does not exist.
    """
    path = Path(path)
    try:
        stat = path.stat()
    except OSError:
        return None

    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    with _fingerprint_lock:
        cached = _fingerprint_cache.get(key)
    if cached is not None:
        return dict(cached)

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    result = {"file": path.name, "size_bytes": stat.st_size, "sha256": digest.hexdigest()}
    with _fingerprint_lock:
        _fingerprint_cache.clear()  # keep one entry: checkpoints are large and few
        _fingerprint_cache[key] = result
    return dict(result)


def file_signature(path):
    """Cheap change detector: (size, mtime_ns) or ``None`` if the file is absent."""
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return (stat.st_size, stat.st_mtime_ns)


# ----------------------------------------------------------- weight lookup --
def _is_tensor_like(value):
    return hasattr(value, "shape")


def locate_weights(checkpoint):
    """Find the state dict inside a loaded checkpoint object.

    Returns ``(state_dict, where)``; ``where`` is the key used, or ``"<root>"``
    for a bare state dict. Raises ``ValueError`` with the top-level keys when no
    weights can be found.
    """
    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Checkpoint is a {type(checkpoint).__name__}, not a dictionary of weights."
        )
    for key in WEIGHT_KEYS:
        value = checkpoint.get(key)
        if isinstance(value, dict) and value and all(_is_tensor_like(v) for v in value.values()):
            return value, key
    values = list(checkpoint.values())
    if values and all(_is_tensor_like(v) for v in values):
        return checkpoint, "<root>"
    raise ValueError(
        "No model weights found. Top-level keys: "
        f"{sorted(map(str, checkpoint.keys()))[:20]}"
    )


def strip_wrapper_prefix(state_dict):
    """Remove a wrapper prefix (``module.`` ...) only if EVERY key carries it."""
    keys = list(state_dict)
    if not keys:
        return state_dict, None
    for prefix in WRAPPER_PREFIXES:
        if all(isinstance(k, str) and k.startswith(prefix) for k in keys):
            return {k[len(prefix):]: v for k, v in state_dict.items()}, prefix
    return state_dict, None


def shapes_of(state_dict):
    return {k: tuple(int(d) for d in v.shape) for k, v in state_dict.items()}


def summarize_checkpoint(checkpoint):
    """Describe what a loaded checkpoint object contains (no model required)."""
    info = {"top_level_type": type(checkpoint).__name__}
    if not isinstance(checkpoint, dict):
        return info

    info["top_level_keys"] = {
        str(k): (f"dict[{len(v)}]" if isinstance(v, dict) else type(v).__name__)
        for k, v in checkpoint.items()
    }
    try:
        state_dict, where = locate_weights(checkpoint)
    except ValueError as error:
        info["weights_error"] = str(error)
        return info

    state_dict, prefix = strip_wrapper_prefix(state_dict)
    shapes = shapes_of(state_dict)
    info.update({
        "weights_key": where,
        "stripped_prefix": prefix,
        "tensor_count": len(shapes),
        "parameter_count": int(sum(prod(s) for s in shapes.values())),
        "dtypes": sorted({str(getattr(v, "dtype", "unknown")) for v in state_dict.values()}),
    })
    head = [s for name, s in shapes.items() if name.endswith("fc.weight") or name == "fc.weight"]
    if head and len(head[0]) == 2:
        info["classifier_outputs"] = head[0][0]

    info["other_entries"] = [
        str(k) for k in checkpoint
        if k != where and any(h in str(k).lower() for h in TRAINING_ONLY_HINTS)
    ]
    return info


# -------------------------------------------------------------- comparison --
IGNORED_SUFFIXES = ("num_batches_tracked",)


def compare_shapes(actual, expected, head_prefix="fc.", ignore_suffixes=IGNORED_SUFFIXES):
    """Compare checkpoint tensor shapes with the shapes the architecture expects.

    ``actual`` and ``expected`` map parameter name -> shape tuple. The result
    is a plain dict; ``compatible`` is True only for an exact match. Batch-norm
    ``num_batches_tracked`` counters are ignored: they are training bookkeeping
    that inference never reads, and some exporters omit them.
    """
    actual = {k: v for k, v in actual.items() if not k.endswith(ignore_suffixes)}
    expected = {k: v for k, v in expected.items() if not k.endswith(ignore_suffixes)}
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    mismatched = sorted(
        (name, actual[name], expected[name])
        for name in set(actual) & set(expected)
        if tuple(actual[name]) != tuple(expected[name])
    )

    problems = missing + unexpected + [m[0] for m in mismatched]
    only_head = bool(problems) and all(p.startswith(head_prefix) for p in problems)

    if not problems:
        category, message = "compatible", "All tensor names and shapes match the architecture."
    elif only_head:
        category = "wrong_class_count"
        detail = ", ".join(f"{n} is {a}, expected {e}" for n, a, e in mismatched[:3]) or "head layer differs"
        message = (
            "The classifier layer does not match the expected 2-class head "
            f"({detail}). The checkpoint was probably trained with a different number of classes."
        )
    elif len(missing) + len(unexpected) > max(8, len(expected) // 4):
        category = "different_architecture"
        message = (
            f"{len(missing)} expected tensors are missing and {len(unexpected)} unexpected ones are "
            "present, which usually means the checkpoint belongs to a different architecture "
            "(or a different timm version names its layers differently)."
        )
    else:
        category = "partial_mismatch"
        message = (
            f"{len(missing)} missing, {len(unexpected)} unexpected and {len(mismatched)} "
            "shape-mismatched tensors."
        )

    return {
        "compatible": not problems,
        "category": category,
        "message": message,
        "missing": missing[:10],
        "unexpected": unexpected[:10],
        "shape_mismatches": [
            {"name": n, "checkpoint": list(a), "expected": list(e)} for n, a, e in mismatched[:10]
        ],
        "counts": {
            "missing": len(missing),
            "unexpected": len(unexpected),
            "shape_mismatches": len(mismatched),
            "expected": len(expected),
            "checkpoint": len(actual),
        },
    }
