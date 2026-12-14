"""Xception deepfake classifier (CPU inference).

Design notes
------------
* ``torch`` / ``timm`` are imported lazily, so the API starts and reports a
  clear status when they are missing instead of crashing at import time.
* The model is created once and cached. A cached *failure* is remembered per
  checkpoint file (size + modification time), so a broken file is not re-read
  on every request, and replacing the file clears the failure automatically.
* Before any weights are copied into the model, tensor names and shapes are
  compared with the architecture (``checkpoint_compat``) so an incompatible
  checkpoint produces one precise sentence instead of a wall of PyTorch text.
  After loading, the weights are checked for NaN/Inf and one forward pass on a
  constant input confirms a finite 2-class output. That constant input is a
  health check, never a prediction.
* Preprocessing settings (input size, normalisation, class order) are taken
  from the checkpoint when it stores them; otherwise they fall back to the
  defaults in ``config.py`` and the result is labelled "unverified". The
  source of every setting is exposed through :func:`get_model_status`.
* Nothing here measures or asserts accuracy. See ``model_validation.py``.
"""

import gc
import json
import re
import threading
import time
from importlib.util import find_spec

import cv2
import numpy as np

from config import (
    CLASSIFIER_BATCH_SIZE,
    ENABLE_TEST_HOOKS,
    EXPECTED_CHECKPOINT_SIZE_BYTES,
    FAKE_CLASS_INDEX,
    FRAME_FLAG_THRESHOLD,
    INFERENCE_ENGINE,
    MODEL_IDLE_UNLOAD_SECONDS,
    MODEL_INPUT_SIZE,
    MODEL_NORM_MEAN,
    MODEL_NORM_STD,
    MODEL_PATH,
    PROCESSED_FOLDER,
    TORCH_THREADS,
)
from services.checkpoint_compat import (
    compare_shapes,
    file_fingerprint,
    file_signature,
    locate_weights,
    shapes_of,
    strip_wrapper_prefix,
    summarize_checkpoint,
)
from services.face_detection import load_detections
from services.xception_reference import reference_state_shapes
from services.model_validation import get_validation_status, load_evaluation_report
from utils.resources import available_ram_mb, choose_batch_size

ARCHITECTURE = "legacy_xception"


class ModelUnavailableError(RuntimeError):
    """The visual model cannot be used. ``code`` is a stable machine-readable reason.

    Codes: ``missing_dependencies``, ``checkpoint_missing``, ``checkpoint_unreadable``,
    ``checkpoint_incompatible``, ``checkpoint_invalid``, ``load_failed``.
    ``cache`` says whether the failure should be remembered for this exact file.
    """

    def __init__(self, message, code="load_failed", cache=True):
        super().__init__(message)
        self.code = code
        self.cache = cache


_lock = threading.Lock()
_state = {
    "model": None,
    "settings": None,
    "error": None,
    "error_code": None,
    "signature": None,        # (size, mtime_ns) of the file the state belongs to
    "checkpoint_info": None,
    "compat": None,
    "loading": False,
    "loaded_at": None,
    "last_used": None,
    "last_batch_size": None,
}
_override = None  # test hook: callable(list[np.ndarray]) -> list[float fake prob 0-1]


def set_classifier_override(function):
    """Install a stand-in classifier. FOR AUTOMATED TESTS ONLY.

    Refused unless ``VERIMODAL_ENABLE_TEST_HOOKS=1``, so production code can
    never turn it on by accident. Results produced with an override are
    labelled ``mode: 'test-stub'`` and are never counted as validated.
    """
    global _override
    if function is not None and not ENABLE_TEST_HOOKS:
        raise RuntimeError(
            "Stand-in classifiers are disabled. Automated tests enable them "
            "with VERIMODAL_ENABLE_TEST_HOOKS=1; the application never does."
        )
    _override = function


def reset_classifier_cache():
    with _lock:
        _state.update({
            "model": None, "settings": None, "error": None, "error_code": None,
            "signature": None, "checkpoint_info": None, "compat": None,
            "loading": False, "loaded_at": None, "last_used": None,
            "last_batch_size": None,
        })
    gc.collect()


def unload_classifier():
    """Release the model's memory. Settings and checkpoint identity are kept."""
    with _lock:
        _state["model"] = None
    gc.collect()


def _checkpoint_changed():
    """True when the file on disk is not the one the cached state describes."""
    return _state["signature"] is not None and _state["signature"] != file_signature(MODEL_PATH)


def _drop_state_if_checkpoint_changed():
    if _checkpoint_changed():
        reset_classifier_cache()


def _maybe_unload_idle():
    if (
        MODEL_IDLE_UNLOAD_SECONDS
        and _state["model"] is not None
        and _state["last_used"] is not None
        and time.monotonic() - _state["last_used"] > MODEL_IDLE_UNLOAD_SECONDS
    ):
        unload_classifier()


# ------------------------------------------------------------ checkpoint --
_find_state_dict = locate_weights  # kept for the diagnostic scripts and tests


def _read_checkpoint_settings(checkpoint):
    """Extract preprocessing metadata the checkpoint may carry.

    Returns (settings, sources). Only well-formed values are accepted.
    """
    settings = {
        "input_size": MODEL_INPUT_SIZE,
        "mean": list(MODEL_NORM_MEAN),
        "std": list(MODEL_NORM_STD),
        "fake_class_index": FAKE_CLASS_INDEX,
    }
    sources = {key: "default (unverified)" for key in settings}

    if not isinstance(checkpoint, dict):
        return settings, sources

    for key in ("img_size", "image_size", "input_size"):
        value = checkpoint.get(key)
        if isinstance(value, (list, tuple)) and value:
            value = value[0]
        if isinstance(value, int) and 64 <= value <= 1024:
            settings["input_size"] = value
            sources["input_size"] = f"checkpoint['{key}']"
            break

    for target, keys in (("mean", ("mean", "norm_mean")), ("std", ("std", "norm_std"))):
        for key in keys:
            value = checkpoint.get(key)
            if isinstance(value, (list, tuple)) and len(value) == 3:
                try:
                    settings[target] = [float(v) for v in value]
                    sources[target] = f"checkpoint['{key}']"
                    break
                except (TypeError, ValueError):
                    continue

    # Class order: {'fake': 0, 'real': 1} style mappings or ordered name lists.
    mapping = checkpoint.get("class_to_idx")
    names = checkpoint.get("class_names") or checkpoint.get("classes")
    if isinstance(mapping, dict) and {"fake", "real"} <= {str(k).lower() for k in mapping}:
        lowered = {str(k).lower(): v for k, v in mapping.items()}
        if lowered["fake"] in (0, 1):
            settings["fake_class_index"] = int(lowered["fake"])
            sources["fake_class_index"] = "checkpoint['class_to_idx']"
    elif isinstance(names, (list, tuple)) and len(names) == 2:
        lowered = [str(n).lower() for n in names]
        if "fake" in lowered:
            settings["fake_class_index"] = lowered.index("fake")
            sources["fake_class_index"] = "checkpoint class names"

    return settings, sources


def _capabilities():
    return {
        "torch": find_spec("torch") is not None,
        "timm": find_spec("timm") is not None,
        "onnxruntime": find_spec("onnxruntime") is not None,
    }


def resolve_engine(caps=None):
    """"torch", "onnxruntime" or ``None`` (no usable runtime installed)."""
    caps = caps or _capabilities()
    torch_ok = caps["torch"] and caps["timm"]
    if INFERENCE_ENGINE == "torch":
        return "torch" if torch_ok else None
    if INFERENCE_ENGINE == "onnx":
        return "onnxruntime" if caps["onnxruntime"] else None
    if torch_ok:
        return "torch"
    return "onnxruntime" if caps["onnxruntime"] else None


def _status_code(caps, exists):
    if _override:
        return "test_stub"
    if resolve_engine(caps) is None:
        return "missing_dependencies"
    if not exists:
        return "checkpoint_missing"
    if _state["error"]:
        return _state["error_code"] or "load_failed"
    if _state["loading"]:
        return "loading"
    if _state["model"] is not None:
        return "ready"
    return "not_loaded"


def get_model_status():
    """Describe the model without loading it (safe for /api/health).

    ``state`` is a stable code: ``ready`` (loaded and passed its health check),
    ``not_loaded`` / ``loading`` (checkpoint present, compatibility not yet
    confirmed), ``missing_dependencies``, ``checkpoint_missing``,
    ``checkpoint_unreadable``, ``checkpoint_incompatible``, ``checkpoint_invalid``,
    ``load_failed`` or ``test_stub`` (automated tests only).
    """
    _drop_state_if_checkpoint_changed()
    _maybe_unload_idle()

    caps = _capabilities()
    exists = MODEL_PATH.exists()
    size = MODEL_PATH.stat().st_size if exists else None
    state = _status_code(caps, exists)

    status = {
        "architecture": ARCHITECTURE,
        "checkpoint_path": str(MODEL_PATH),
        "checkpoint_present": exists,
        "checkpoint_size_bytes": size,
        "checkpoint_size_matches_expected": (
            size == EXPECTED_CHECKPOINT_SIZE_BYTES if exists else None
        ),
        "dependencies": caps,
        "engine": resolve_engine(caps),
        "engine_setting": INFERENCE_ENGINE,
        "state": state,
        "loaded": _state["model"] is not None,
        "mode": "test-stub" if _override else "checkpoint",
        "load_error": _state["error"],
        "settings": _state["settings"],
        "checkpoint_info": _state["checkpoint_info"],
        "compatibility": _state["compat"],
        "batch_size_last_used": _state["last_batch_size"],
        "validation": validation_for_current_model(),
    }

    reasons = {
        "missing_dependencies": _missing_runtime_message(),
        "checkpoint_missing": f"Checkpoint not found at {MODEL_PATH}. See docs/MODEL_SETUP.md.",
    }
    status["available"] = state in ("ready", "not_loaded", "loading", "test_stub")
    status["unavailable_reason"] = (
        None if status["available"] else reasons.get(state) or _state["error"]
    )
    return status


def classifier_runtime_info():
    """Runtime settings worth recording next to every result."""
    return {
        "classifier_batch_size": _state["last_batch_size"],
        "inference_threads": TORCH_THREADS,
        "inference_engine": (_state["settings"] or {}).get("engine") or resolve_engine(),
    }


def _missing_runtime_message():
    if INFERENCE_ENGINE == "torch":
        return "VERIMODAL_INFERENCE_ENGINE=torch, but PyTorch and/or timm are not installed."
    if INFERENCE_ENGINE == "onnx":
        return "VERIMODAL_INFERENCE_ENGINE=onnx, but onnxruntime is not installed."
    return ("No inference runtime is installed: install PyTorch + timm "
            "(see the backend README) or, alternatively, onnxruntime.")


def validation_for_current_model():
    """Validation status of the model in use (checkpoint identity + settings)."""
    mode = "test-stub" if _override else "checkpoint"
    fingerprint = None
    # Hashing a 240 MB file is only worth doing when there is a report to compare.
    if mode == "checkpoint" and load_evaluation_report() is not None:
        fingerprint = file_fingerprint(MODEL_PATH)
    return get_validation_status({
        "mode": mode,
        "settings": _state["settings"],
        "fingerprint": fingerprint,
    })


def _short(error, limit=360):
    text = f"{type(error).__name__}: {error}".replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _build_model(signature):
    """Create the model with the selected engine. Raises ModelUnavailableError."""
    engine = resolve_engine()
    if engine is None:
        raise ModelUnavailableError(_missing_runtime_message(), "missing_dependencies", cache=False)
    if engine == "onnxruntime":
        return _build_onnx_model(signature)
    return _build_torch_model(signature)


def _build_onnx_model(signature):
    """Weights read safely without PyTorch; the network runs in ONNX Runtime."""
    from services.checkpoint_reader import CheckpointFormatError, load_tensors, read_checkpoint
    from services.onnx_engine import OnnxXception

    try:
        checkpoint, archive_folder = read_checkpoint(MODEL_PATH)
    except CheckpointFormatError as error:
        raise ModelUnavailableError(
            f"The checkpoint could not be read safely ({error}). It may be incomplete, damaged or "
            f"not a PyTorch zip checkpoint; its size should be {EXPECTED_CHECKPOINT_SIZE_BYTES:,} bytes.",
            "checkpoint_unreadable",
        ) from error
    except OSError as error:
        raise ModelUnavailableError(
            f"The checkpoint file could not be opened ({_short(error)}).",
            "checkpoint_unreadable", cache=False,
        ) from error
    except Exception as error:
        raise ModelUnavailableError(
            f"The checkpoint file is damaged ({_short(error)}). Copy it again.",
            "checkpoint_unreadable",
        ) from error

    try:
        state_dict, where = locate_weights(checkpoint)
    except ValueError as error:
        raise ModelUnavailableError(str(error), "checkpoint_incompatible") from error
    state_dict, _wrapper = strip_wrapper_prefix(state_dict)

    info = summarize_checkpoint(checkpoint)
    settings, sources = _read_checkpoint_settings(checkpoint)
    settings.update({
        "sources": sources,
        "weights_key": where,
        "engine": "onnxruntime",
        "engine_note": (
            "Graph built by VeriModal from the checkpoint and run with ONNX Runtime; it has not "
            "been cross-checked against PyTorch/timm on this checkpoint "
            "(scripts/validate_checkpoint.py does that where both are installed)."
        ),
    })

    compat = compare_shapes(shapes_of(state_dict), reference_state_shapes(2))
    if not compat["compatible"]:
        _state["compat"] = compat
        raise ModelUnavailableError(
            f"Checkpoint does not fit the 2-class Xception architecture: {compat['message']} "
            f"First missing: {compat['missing'][:3]}; first unexpected: {compat['unexpected'][:3]}.",
            "checkpoint_incompatible",
        )

    needed = {k: v for k, v in state_dict.items() if not k.endswith("num_batches_tracked")}
    try:
        arrays = load_tensors(MODEL_PATH, archive_folder, needed)
    except Exception as error:
        raise ModelUnavailableError(
            f"The checkpoint's tensor data could not be read ({_short(error)}).",
            "checkpoint_unreadable",
        ) from error
    broken = [k for k, a in arrays.items() if not bool(np.isfinite(a).all())]
    if broken:
        raise ModelUnavailableError(
            f"The checkpoint contains NaN or infinite values (first: {broken[:3]}).",
            "checkpoint_invalid",
        )
    del checkpoint, state_dict, needed

    try:
        engine = OnnxXception(arrays, settings["input_size"], threads=TORCH_THREADS)
    except Exception as error:
        raise ModelUnavailableError(
            f"ONNX Runtime could not create the model ({_short(error)}).", "load_failed"
        ) from error
    del arrays

    zeros = np.zeros((1, 3, settings["input_size"], settings["input_size"]), dtype=np.float32)
    try:
        output = engine.logits(zeros)
    except Exception as error:
        raise ModelUnavailableError(
            f"The model could not run a forward pass ({_short(error)}).", "checkpoint_invalid"
        ) from error
    if output.shape != (1, 2) or not bool(np.isfinite(output).all()):
        raise ModelUnavailableError(
            f"The model's health-check output was {output.shape} / non-finite; expected finite (1, 2).",
            "checkpoint_invalid",
        )

    _state.update({
        "compat": compat,
        "checkpoint_info": {
            k: info[k] for k in (
                "weights_key", "stripped_prefix", "tensor_count", "parameter_count",
                "dtypes", "classifier_outputs", "other_entries",
            ) if k in info
        },
    })
    return engine, settings


def _build_torch_model(signature):
    """PyTorch + timm path: create the model and copy the checkpoint into it."""
    try:
        import timm
        import torch
    except ImportError as error:
        raise ModelUnavailableError(
            "PyTorch and timm are required for visual classification "
            f"({error}). Install them as described in the backend README.",
            "missing_dependencies",
            cache=False,
        ) from error

    torch.set_num_threads(TORCH_THREADS)
    try:  # may only be set once per process, before parallel work starts
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    try:
        checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ModelUnavailableError(
            f"The checkpoint file could not be read ({_short(error)}). It may be incomplete or "
            f"damaged: its size should be {EXPECTED_CHECKPOINT_SIZE_BYTES:,} bytes. Copy it again.",
            "checkpoint_unreadable",
            cache=not isinstance(error, OSError),  # a locked file may be fine on retry
        ) from error

    try:
        state_dict, where = locate_weights(checkpoint)
    except ValueError as error:
        raise ModelUnavailableError(str(error), "checkpoint_incompatible") from error
    state_dict, prefix = strip_wrapper_prefix(state_dict)

    info = summarize_checkpoint(checkpoint)
    settings, sources = _read_checkpoint_settings(checkpoint)
    settings["sources"] = sources
    settings["weights_key"] = where
    settings["engine"] = "torch"
    del checkpoint  # drops any optimizer state that shares the file

    model = timm.create_model(ARCHITECTURE, pretrained=False, num_classes=2)
    compat = compare_shapes(shapes_of(state_dict), shapes_of(model.state_dict()))
    if not compat["compatible"]:
        _state["compat"] = compat
        raise ModelUnavailableError(
            f"Checkpoint does not fit timm {ARCHITECTURE} with 2 classes: {compat['message']} "
            f"First missing: {compat['missing'][:3]}; first unexpected: {compat['unexpected'][:3]}.",
            "checkpoint_incompatible",
        )

    result = model.load_state_dict(state_dict, strict=False)
    leftover = [
        k for k in list(result.missing_keys) + list(result.unexpected_keys)
        if not k.endswith("num_batches_tracked")
    ]
    if leftover:
        raise ModelUnavailableError(
            f"Checkpoint keys do not match the architecture: {leftover[:5]}.",
            "checkpoint_incompatible",
        )
    del state_dict

    broken = [
        name for name, tensor in model.state_dict().items()
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all())
    ]
    if broken:
        raise ModelUnavailableError(
            f"The checkpoint contains NaN or infinite values (first: {broken[:3]}).",
            "checkpoint_invalid",
        )

    model.eval()
    _health_check(model, torch, settings["input_size"])

    _state.update({
        "compat": compat,
        "checkpoint_info": {
            k: info[k] for k in (
                "weights_key", "stripped_prefix", "tensor_count", "parameter_count",
                "dtypes", "classifier_outputs", "other_entries",
            ) if k in info
        },
    })
    return model, settings


def _health_check(model, torch, input_size):
    """One forward pass on a constant tensor: output must be (1, 2) and finite.

    This only proves the network runs; the output is discarded and never shown
    as a prediction.
    """
    try:
        with torch.inference_mode():
            output = model(torch.zeros(1, 3, input_size, input_size))
    except Exception as error:
        raise ModelUnavailableError(
            f"The model could not run a forward pass at {input_size} px ({_short(error)}).",
            "checkpoint_invalid",
        ) from error
    if tuple(output.shape) != (1, 2) or not bool(torch.isfinite(output).all()):
        raise ModelUnavailableError(
            f"The model's health-check output was {tuple(output.shape)} / non-finite; "
            "expected a finite (1, 2) output.",
            "checkpoint_invalid",
        )


def load_classifier():
    """Load the Xception checkpoint once and reuse it.

    Raises :class:`ModelUnavailableError` with a stable ``code`` when the model
    cannot be used. Failures are remembered per file, so retrying costs nothing
    until the file changes.
    """
    _drop_state_if_checkpoint_changed()
    if _state["model"] is not None:
        _state["last_used"] = time.monotonic()
        return _state["model"]

    with _lock:
        _drop_state_if_checkpoint_changed()
        if _state["model"] is not None:
            _state["last_used"] = time.monotonic()
            return _state["model"]

        signature = file_signature(MODEL_PATH)
        if signature is None:
            raise ModelUnavailableError(
                f"Xception checkpoint not found: {MODEL_PATH}", "checkpoint_missing", cache=False
            )
        if _state["error"] and _state["signature"] == signature:
            raise ModelUnavailableError(_state["error"], _state["error_code"] or "load_failed")

        _state["loading"] = True
        try:
            model, settings = _build_model(signature)
        except ModelUnavailableError as error:
            _remember_failure(error, signature)
            raise
        except MemoryError as error:
            wrapped = ModelUnavailableError(
                "Not enough memory to load the model. Close other programs and try again.",
                "load_failed",
                cache=False,
            )
            _remember_failure(wrapped, signature)
            raise wrapped from error
        except Exception as error:
            wrapped = ModelUnavailableError(f"Model loading failed ({_short(error)}).", "load_failed")
            _remember_failure(wrapped, signature)
            raise wrapped from error
        finally:
            _state["loading"] = False

        _state.update({
            "model": model,
            "settings": settings,
            "error": None,
            "error_code": None,
            "signature": signature,
            "loaded_at": time.time(),
            "last_used": time.monotonic(),
        })
        gc.collect()  # release the temporary checkpoint dictionary

    return _state["model"]


def _remember_failure(error, signature):
    _state["error"] = str(error)
    _state["error_code"] = error.code
    # Only failures tied to the file contents are remembered for that file;
    # transient ones (locked file, low memory) stay visible but may be retried.
    _state["signature"] = signature if error.cache else None


def try_load_classifier():
    """Attempt to load the model; never raises. Returns :func:`get_model_status`."""
    if _override is None:
        try:
            load_classifier()
        except Exception:  # noqa: BLE001 - the failure is recorded in the state
            pass
    return get_model_status()


def start_background_preload():
    """Load the model in a daemon thread so the UI can show its real state early."""
    caps = _capabilities()
    if _override is not None or not MODEL_PATH.exists() or resolve_engine(caps) is None:
        return None
    thread = threading.Thread(target=try_load_classifier, name="model-preload", daemon=True)
    thread.start()
    return thread


# ------------------------------------------------------------ inference --
def preprocess_faces(crops_bgr, settings):
    """BGR crops -> normalised float32 NCHW numpy batch.

    PIL bilinear resizing is used because it matches torchvision's
    ``transforms.Resize`` on PIL images (the path used by test_xception.py).
    """
    from PIL import Image

    size = settings["input_size"]
    mean = np.asarray(settings["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(settings["std"], dtype=np.float32).reshape(1, 3, 1, 1)

    batch = []
    for crop in crops_bgr:
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        resized = np.asarray(
            Image.fromarray(rgb).resize((size, size), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        batch.append(np.transpose(resized, (2, 0, 1)))
    array = np.stack(batch, axis=0)
    return (array - mean) / std


def _batch_size():
    size = choose_batch_size(CLASSIFIER_BATCH_SIZE, available_ram_mb())
    _state["last_batch_size"] = size
    return size


def predict_fake_probabilities(crops_bgr):
    """Fake probability (0-1) for each crop. Batched; CPU only."""
    if not crops_bgr:
        return []

    if _override is not None:
        return [float(p) for p in _override(crops_bgr)]

    _maybe_unload_idle()
    model = load_classifier()

    settings = _state["settings"]
    fake_index = settings["fake_class_index"]
    batch_size = _batch_size()
    probabilities = []

    try:
        if settings.get("engine") == "onnxruntime":
            for start in range(0, len(crops_bgr), batch_size):
                batch = preprocess_faces(crops_bgr[start:start + batch_size], settings)
                logits = model.logits(batch).astype(np.float64)
                logits -= logits.max(axis=1, keepdims=True)
                soft = np.exp(logits)
                soft /= soft.sum(axis=1, keepdims=True)
                probabilities.extend(float(p) for p in soft[:, fake_index])
        else:
            import torch

            for start in range(0, len(crops_bgr), batch_size):
                batch = torch.from_numpy(preprocess_faces(crops_bgr[start:start + batch_size], settings))
                with torch.inference_mode():
                    soft = torch.softmax(model(batch), dim=1)
                probabilities.extend(float(p) for p in soft[:, fake_index].tolist())
                del batch, soft
    finally:
        _state["last_used"] = time.monotonic()

    return probabilities


def _crop_sort_key(path):
    match = re.search(r"frame_(\d+)_face_(\d+)", path.stem)
    return (int(match.group(1)), int(match.group(2))) if match else (10**9, 0)


def classify_video_faces(video_id, progress=None):
    """Classify every saved face crop of a video and summarise per frame.

    Uses ``detections.json`` (written by face detection) when available, so
    quality flags and boxes are preserved; otherwise falls back to the crop
    files alone.
    """
    from services.visual_aggregation import summarize_visual

    crops_folder = PROCESSED_FOLDER / video_id / "face_detection" / "face_crops"
    if not crops_folder.exists():
        raise FileNotFoundError("Face crops not found. Run face detection first.")

    crop_files = sorted(crops_folder.glob("*.jpg"), key=_crop_sort_key)
    if not crop_files:
        raise ValueError("No face crops available for classification.")

    detections = load_detections(video_id)
    if detections is None:
        detections = _detections_from_crop_files(crop_files)

    scores = {}
    pending = []   # (crop filename) of faces that will be classified
    skipped = []

    for frame_entry in detections["results"]:
        for face in frame_entry["faces"]:
            quality = face.get("quality", {})
            if quality and not quality.get("classifiable", True):
                skipped.append({
                    "filename": face["crop_filename"],
                    "reason": "Face crop is smaller than "
                              f"{quality.get('min_side_px', '?')} px side limit.",
                })
                continue
            pending.append(face["crop_filename"])

    # Crops are read from disk one chunk at a time, so memory stays flat no
    # matter how many faces a video contains.
    done = 0
    chunk_size = _batch_size()
    for start in range(0, len(pending), chunk_size):
        names, images = [], []
        for name in pending[start:start + chunk_size]:
            image = cv2.imread(str(crops_folder / name))
            if image is None:
                skipped.append({"filename": name, "reason": "Unable to read image."})
                continue
            names.append(name)
            images.append(image)
        if images:
            for name, probability in zip(names, predict_fake_probabilities(images)):
                scores[name] = probability
        done += len(pending[start:start + chunk_size])
        if progress:
            progress(done, len(pending))

    summary = summarize_visual(detections, scores, skipped)
    summary.update({
        "video_id": video_id,
        "model": "Xception",
        "architecture": f"timm {ARCHITECTURE}",
        "model_checkpoint": MODEL_PATH.name,
        "model_mode": "test-stub" if _override else "checkpoint",
        "model_settings": _state["settings"],
        "classification_performed": True,
        "frame_flag_threshold": FRAME_FLAG_THRESHOLD,
    })
    return summary


def _detections_from_crop_files(crop_files):
    """Rebuild a minimal detections structure from crop file names."""
    frames = {}
    for path in crop_files:
        match = re.search(r"crop_(frame_\d+)_face_(\d+)", path.stem)
        if not match:
            continue
        frame_name = f"{match.group(1)}.jpg"
        frames.setdefault(frame_name, []).append({
            "face_id": f"{match.group(1)}_face_{match.group(2)}",
            "crop_filename": path.name,
            "track_id": int(match.group(2)),
            "quality": {},
        })
    return {
        "results": [
            {
                "frame": name,
                "faces": faces,
                "face_count": len(faces),
                "annotated_filename": f"detected_{name}",
            }
            for name, faces in sorted(frames.items())
        ]
    }


# Kept so a JSON-serialisable copy of the settings can be embedded in reports.
def settings_as_json():
    return json.loads(json.dumps(_state["settings"])) if _state["settings"] else None
