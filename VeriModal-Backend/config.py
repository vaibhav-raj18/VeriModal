"""Central configuration for the VeriModal backend.

Every tunable value can be overridden with an environment variable (all
prefixed ``VERIMODAL_``) so that analysis behaviour can be changed without
editing code. Inference is CPU only. The demo machine is Windows 11 with 16 GB of RAM; the
defaults are conservative so that an 8 GB machine should also work (not tested).

IMPORTANT: values marked PROVISIONAL are engineering defaults, not thresholds
that were tuned or validated on labelled data. See docs/ARCHITECTURE.md.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _env(name, default):
    return os.environ.get(f"VERIMODAL_{name}", default)


def _env_int(name, default, minimum=None, maximum=None):
    try:
        value = int(_env(name, default))
    except (TypeError, ValueError):
        value = default
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def _env_float(name, default, minimum=None, maximum=None):
    try:
        value = float(_env(name, default))
    except (TypeError, ValueError):
        value = default
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def _env_bool(name, default=False):
    raw = _env(name, None)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------- storage --
# Uploads and generated artefacts live under DATA_DIR (default: this folder).
DATA_DIR = Path(_env("DATA_DIR", BASE_DIR))
UPLOAD_FOLDER = DATA_DIR / "uploads"
PROCESSED_FOLDER = DATA_DIR / "processed"
MODELS_FOLDER = BASE_DIR / "models"

MAX_CONTENT_LENGTH = _env_int("MAX_UPLOAD_MB", 500, 1, 4096) * 1024 * 1024

ALLOWED_VIDEO_EXTENSIONS = {"mp4", "mov", "avi", "mkv", "webm"}

# ------------------------------------------------------------------ model --
MODEL_PATH = Path(_env("MODEL_PATH", MODELS_FOLDER / "xception_model.pt"))
EVALUATION_REPORT_PATH = MODELS_FOLDER / "evaluation_report.json"
HAAR_CASCADE_PATH = MODELS_FOLDER / "haarcascade_frontalface_default.xml"

# Size in bytes of the active checkpoint as stored in Google Drive. Used only
# to detect an incomplete copy; it is not a security check.
EXPECTED_CHECKPOINT_SIZE_BYTES = 250_177_879

# Defaults used ONLY when the checkpoint carries no preprocessing metadata.
# They reproduce the behaviour of the original code (224 px, ImageNet stats,
# class index 1 = fake) and are UNVERIFIED against the training pipeline.
MODEL_INPUT_SIZE = _env_int("INPUT_SIZE", 224, 64, 512)
MODEL_NORM_MEAN = (0.485, 0.456, 0.406)
MODEL_NORM_STD = (0.229, 0.224, 0.225)
FAKE_CLASS_INDEX = _env_int("FAKE_CLASS_INDEX", 1, 0, 1)

# 0 = choose automatically from free memory (1, 2, 4 or 8); >0 = fixed size.
CLASSIFIER_BATCH_SIZE = _env_int("BATCH_SIZE", 0, 0, 64)
TORCH_THREADS = _env_int("TORCH_THREADS", min(4, os.cpu_count() or 2), 1, 32)

# Which runtime executes the network: "auto" (PyTorch+timm if installed, else
# ONNX Runtime), "torch" or "onnx". The engine in use is shown in every result.
INFERENCE_ENGINE = (_env("INFERENCE_ENGINE", "auto") or "auto").strip().lower()
if INFERENCE_ENGINE not in {"auto", "torch", "onnx"}:
    INFERENCE_ENGINE = "auto"

# Load the checkpoint in a background thread when the server starts, so the
# interface can report "loaded" or the exact incompatibility before the first
# upload. Set to 0 to load lazily on the first analysis instead.
PRELOAD_MODEL = _env_bool("PRELOAD_MODEL", True)

# Release the model after this many idle seconds (0 = keep it loaded).
MODEL_IDLE_UNLOAD_SECONDS = _env_int("MODEL_IDLE_UNLOAD_SECONDS", 0, 0, 86400)

# Test-only switch: lets automated tests install a stand-in classifier. It is
# never enabled by the application; results from a stand-in are labelled
# mode "test-stub" and are never counted as validated.
ENABLE_TEST_HOOKS = _env_bool("ENABLE_TEST_HOOKS", False)

# ---------------------------------------------------------- frame sampling --
SAMPLE_MIN_FRAMES = _env_int("MIN_FRAMES", 10, 1, 200)
SAMPLE_MAX_FRAMES = _env_int("MAX_FRAMES", 24, 1, 200)
SAMPLES_PER_SECOND = _env_float("SAMPLES_PER_SECOND", 1.5, 0.1, 30.0)

# -------------------------------------------------------- face detection --
FACE_DETECTOR = _env("FACE_DETECTOR", "auto").lower()  # auto | mtcnn | haar
DETECTION_MIN_CONFIDENCE = _env_float("DETECTION_MIN_CONFIDENCE", 0.90, 0.0, 1.0)
MIN_DETECTABLE_FACE_PX = _env_int("MIN_DETECTABLE_FACE_PX", 40, 10, 400)
MAX_FACES_PER_FRAME = _env_int("MAX_FACES_PER_FRAME", 5, 1, 20)
# Extra context around the detected box as a fraction of box size per side.
# 0.0 reproduces the original tight MTCNN crops. The correct value depends on
# how the checkpoint was trained. Compare values on a VALIDATION split with
# scripts/evaluate_model.py (set VERIMODAL_FACE_CROP_MARGIN, re-run, compare).
FACE_CROP_MARGIN = _env_float("FACE_CROP_MARGIN", 0.0, 0.0, 1.0)

# Face-quality gates (a face failing these is shown but kept out of the verdict)
MIN_CLASSIFIABLE_FACE_PX = _env_int("MIN_CLASSIFIABLE_FACE_PX", 64, 16, 512)
BLUR_LAPLACIAN_THRESHOLD = _env_float("BLUR_THRESHOLD", 20.0, 0.0, 10000.0)
PARTIAL_FACE_CLIP_FRACTION = 0.05

# ------------------------------------------------------ visual aggregation --
FRAME_FLAG_THRESHOLD = _env_float("FRAME_FLAG_THRESHOLD", 50.0, 0.0, 100.0)  # PROVISIONAL
MIN_TRACK_FACES = _env_int("MIN_TRACK_FACES", 3, 1, 50)

# ---------------------------------------------------------------- fusion --
# PROVISIONAL. Chosen by judgement, never tuned on test data.
FUSION_MANIPULATED_SCORE = _env_float("FUSION_MANIPULATED_SCORE", 70.0, 0.0, 100.0)
FUSION_MANIPULATED_FLAGGED_FRACTION = _env_float("FUSION_MANIPULATED_FLAGGED_FRACTION", 0.5, 0.0, 1.0)
FUSION_GENUINE_SCORE = _env_float("FUSION_GENUINE_SCORE", 30.0, 0.0, 100.0)
FUSION_GENUINE_FLAGGED_FRACTION = _env_float("FUSION_GENUINE_FLAGGED_FRACTION", 0.1, 0.0, 1.0)
FUSION_SUSPICIOUS_SCORE = _env_float("FUSION_SUSPICIOUS_SCORE", 50.0, 0.0, 100.0)
FUSION_SUSPICIOUS_FLAGGED_FRACTION = _env_float("FUSION_SUSPICIOUS_FLAGGED_FRACTION", 0.3, 0.0, 1.0)
FUSION_MIN_FACES = _env_int("FUSION_MIN_FACES", 5, 1, 500)
FUSION_MIN_FRAMES = _env_int("FUSION_MIN_FRAMES", 3, 1, 200)

# A recorded held-out evaluation is required before the verdict is allowed to
# say "likely manipulated" / "likely genuine" (otherwise it is capped).
VALIDATION_MIN_SAMPLES = _env_int("VALIDATION_MIN_SAMPLES", 100, 1, 10_000_000)
VALIDATION_MIN_ACCURACY = _env_float("VALIDATION_MIN_ACCURACY", 0.80, 0.0, 1.0)

# ------------------------------------------------- audio-visual consistency --
AV_ANALYSIS_FPS = _env_int("AV_FPS", 12, 4, 30)
AV_MAX_SECONDS = _env_int("AV_MAX_SECONDS", 30, 5, 120)
AV_MIN_SPEECH_SECONDS = _env_float("AV_MIN_SPEECH_SECONDS", 3.0, 0.5, 60.0)
AV_MIN_FACE_COVERAGE = _env_float("AV_MIN_FACE_COVERAGE", 0.6, 0.1, 1.0)
AV_DETECT_EVERY_N_FRAMES = _env_int("AV_DETECT_EVERY", 6, 1, 60)
AV_PERMUTATIONS = _env_int("AV_PERMUTATIONS", 300, 50, 5000)
AV_MAX_LAG_MS = _env_int("AV_MAX_LAG_MS", 500, 0, 2000)

# ------------------------------------------------------------- runtime --
MAX_CONCURRENT_JOBS = 1  # analyses are CPU-heavy; extra requests are queued
FFMPEG_TIMEOUT_SECONDS = _env_int("FFMPEG_TIMEOUT", 300, 10, 3600)
JPEG_QUALITY = 88

CORS_ORIGINS = [
    origin.strip()
    for origin in _env(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:5174,http://127.0.0.1:5174,"
        "http://localhost:4173,http://127.0.0.1:4173",  # `npm run preview`
    ).split(",")
    if origin.strip()
]

HOST = _env("HOST", "127.0.0.1")
PORT = _env_int("PORT", 5000, 1, 65535)
DEBUG = _env_bool("DEBUG", False)
