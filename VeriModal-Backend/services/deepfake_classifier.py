"""Xception deepfake classifier (CPU inference).

Design notes
------------
* ``torch`` / ``timm`` are imported lazily, so the API starts and reports a
  clear status when they are missing instead of crashing at import time.
* The model is created once and cached.
* Preprocessing settings (input size, normalisation, class order) are taken
  from the checkpoint when it stores them; otherwise they fall back to the
  defaults in ``config.py`` and the result is labelled "unverified". The
  source of every setting is exposed through :func:`get_model_status`.
* Nothing here measures or asserts accuracy. See ``model_validation.py``.
"""

import json
import re
import threading
from importlib.util import find_spec

import cv2
import numpy as np

from config import (
    CLASSIFIER_BATCH_SIZE,
    EXPECTED_CHECKPOINT_SIZE_BYTES,
    FAKE_CLASS_INDEX,
    FRAME_FLAG_THRESHOLD,
    MODEL_INPUT_SIZE,
    MODEL_NORM_MEAN,
    MODEL_NORM_STD,
    MODEL_PATH,
    PROCESSED_FOLDER,
    TORCH_THREADS,
)
from services.face_detection import load_detections
from services.model_validation import get_validation_status

ARCHITECTURE = "legacy_xception"

_lock = threading.Lock()
_state = {
    "model": None,
    "settings": None,
    "error": None,
}
_override = None  # test hook: callable(list[np.ndarray]) -> list[float fake prob 0-1]


def set_classifier_override(function):
    """Install a stand-in classifier. FOR AUTOMATED TESTS ONLY.

    Results produced with an override are labelled ``mode: 'test-stub'``.
    """
    global _override
    _override = function


def reset_classifier_cache():
    with _lock:
        _state.update({"model": None, "settings": None, "error": None})


# ------------------------------------------------------------ checkpoint --
def _find_state_dict(checkpoint):
    """Locate the state dict inside a checkpoint object."""
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint is not a dictionary.")
    for key in ("model_state", "state_dict", "model_state_dict", "model"):
        value = checkpoint.get(key)
        if isinstance(value, dict) and value:
            return value, key
    # A bare state dict: every value is a tensor.
    values = list(checkpoint.values())
    if values and all(hasattr(v, "shape") for v in values):
        return checkpoint, "<root>"
    raise ValueError(
        "No model weights found. Top-level keys: "
        f"{sorted(map(str, checkpoint.keys()))[:20]}"
    )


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
    }


def get_model_status():
    """Describe the model without loading it (safe for /api/health)."""
    caps = _capabilities()
    exists = MODEL_PATH.exists()
    size = MODEL_PATH.stat().st_size if exists else None

    status = {
        "architecture": ARCHITECTURE,
        "checkpoint_path": str(MODEL_PATH),
        "checkpoint_present": exists,
        "checkpoint_size_bytes": size,
        "checkpoint_size_matches_expected": (
            size == EXPECTED_CHECKPOINT_SIZE_BYTES if exists else None
        ),
        "dependencies": caps,
        "loaded": _state["model"] is not None,
        "mode": "test-stub" if _override else "checkpoint",
        "load_error": _state["error"],
        "settings": _state["settings"],
        "validation": get_validation_status(),
    }

    if _override:
        status["available"] = True
        status["unavailable_reason"] = None
    elif not (caps["torch"] and caps["timm"]):
        status["available"] = False
        status["unavailable_reason"] = (
            "PyTorch and/or timm are not installed in this Python environment."
        )
    elif not exists:
        status["available"] = False
        status["unavailable_reason"] = (
            f"Checkpoint not found at {MODEL_PATH}. See docs/MODEL_SETUP.md."
        )
    elif _state["error"]:
        status["available"] = False
        status["unavailable_reason"] = _state["error"]
    else:
        status["available"] = True
        status["unavailable_reason"] = None
    return status


def load_classifier():
    """Load the Xception checkpoint once and reuse it."""
    if _state["model"] is not None:
        return _state["model"]

    with _lock:
        if _state["model"] is not None:
            return _state["model"]

        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Xception checkpoint not found: {MODEL_PATH}")

        try:
            import timm
            import torch
        except ImportError as error:
            raise RuntimeError(
                "PyTorch and timm are required for visual classification. "
                "Install them with pip (see backend README)."
            ) from error

        try:
            torch.set_num_threads(TORCH_THREADS)

            checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
            state_dict, state_key = _find_state_dict(checkpoint)
            state_dict = {
                (k[7:] if k.startswith("module.") else k): v
                for k, v in state_dict.items()
            }

            classifier_weight = state_dict.get("fc.weight")
            if classifier_weight is not None and classifier_weight.shape[0] != 2:
                raise ValueError(
                    f"Checkpoint classifier has {classifier_weight.shape[0]} outputs; "
                    "this application expects 2 (real/fake)."
                )

            model = timm.create_model(ARCHITECTURE, pretrained=False, num_classes=2)
            result = model.load_state_dict(state_dict, strict=False)
            if result.missing_keys or result.unexpected_keys:
                raise ValueError(
                    "Checkpoint does not match the architecture. "
                    f"Missing keys: {list(result.missing_keys)[:5]} "
                    f"(+{max(0, len(result.missing_keys) - 5)} more); "
                    f"unexpected keys: {list(result.unexpected_keys)[:5]} "
                    f"(+{max(0, len(result.unexpected_keys) - 5)} more)."
                )
            model.eval()

            settings, sources = _read_checkpoint_settings(checkpoint)
            settings["sources"] = sources
            settings["weights_key"] = state_key
            _state["settings"] = settings
            _state["model"] = model
            _state["error"] = None
        except Exception as error:
            _state["error"] = f"{type(error).__name__}: {error}"
            raise

    return _state["model"]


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


def predict_fake_probabilities(crops_bgr):
    """Fake probability (0-1) for each crop. Batched; CPU only."""
    if not crops_bgr:
        return []

    if _override is not None:
        return [float(p) for p in _override(crops_bgr)]

    model = load_classifier()
    import torch

    settings = _state["settings"]
    fake_index = settings["fake_class_index"]
    probabilities = []

    for start in range(0, len(crops_bgr), CLASSIFIER_BATCH_SIZE):
        chunk = crops_bgr[start:start + CLASSIFIER_BATCH_SIZE]
        batch = torch.from_numpy(preprocess_faces(chunk, settings))
        with torch.inference_mode():
            soft = torch.softmax(model(batch), dim=1)
        probabilities.extend(float(p) for p in soft[:, fake_index].tolist())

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
    pending, pending_ids = [], []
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
            image = cv2.imread(str(crops_folder / face["crop_filename"]))
            if image is None:
                skipped.append({
                    "filename": face["crop_filename"],
                    "reason": "Unable to read image.",
                })
                continue
            pending.append(image)
            pending_ids.append(face["crop_filename"])

    done = 0
    for start in range(0, len(pending), CLASSIFIER_BATCH_SIZE):
        chunk = pending[start:start + CLASSIFIER_BATCH_SIZE]
        probabilities = predict_fake_probabilities(chunk)
        for name, probability in zip(pending_ids[start:start + len(chunk)], probabilities):
            scores[name] = probability
        done += len(chunk)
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
