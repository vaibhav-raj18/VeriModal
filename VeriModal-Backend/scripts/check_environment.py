r"""Check that this machine can run the VeriModal backend (Windows/Linux/macOS).

    python scripts/check_environment.py

Prints what is installed and what is missing. It changes nothing and never
downloads anything. Missing OPTIONAL items only reduce capability; the
application reports the same facts at GET /api/health.
"""

import shutil
import subprocess
import sys
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

OK, WARN, FAIL = "[ OK ]", "[WARN]", "[FAIL]"
problems = 0


def show(level, text):
    global problems
    if level == FAIL:
        problems += 1
    print(f"{level} {text}")


def version_of(dist):
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def main():
    major, minor = sys.version_info[:2]
    text = f"Python {major}.{minor}.{sys.version_info[2]}"
    show(OK if (3, 10) <= (major, minor) <= (3, 13) else WARN,
         text + ("" if (3, 10) <= (major, minor) <= (3, 13)
                 else " (project is written for 3.10-3.13; other versions are untested)"))

    required = [("Flask", "flask"), ("opencv-python", "cv2"),
                ("numpy", "numpy"), ("scipy", "scipy"), ("Pillow", "PIL")]
    for dist, module in required:
        v = version_of(dist)
        show(OK if v and find_spec(module) else FAIL,
             f"{dist} {v or 'NOT INSTALLED (pip install -r requirements.txt)'}")

    optional = [("flask-cors", "flask_cors", "a minimal built-in CORS fallback is used"),
                ("soundfile", "soundfile", "not needed by the current code path"),
                ("librosa", "librosa", "audio features use the numpy fallback only"),
                ("torch", "torch", "visual model unavailable: no deepfake score"),
                ("timm", "timm", "visual model unavailable: no deepfake score"),
                ("facenet-pytorch", "facenet_pytorch", "OpenCV Haar fallback (frontal faces only) is used")]
    for dist, module, consequence in optional:
        v = version_of(dist)
        show(OK if v and find_spec(module) else WARN,
             f"{dist} {v}" if v else f"{dist} not installed - {consequence}")

    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        if not path:
            show(FAIL, f"{tool} not found on PATH (audio extraction and video probing need it)")
            continue
        try:
            first = subprocess.run([path, "-version"], capture_output=True, text=True,
                                   timeout=20).stdout.splitlines()[0]
        except Exception as error:  # noqa: BLE001
            first = f"found at {path} but could not run: {error}"
        show(OK, first)

    try:
        from config import EXPECTED_CHECKPOINT_SIZE_BYTES, MODEL_PATH
        model = Path(MODEL_PATH)
        if not model.exists():
            show(WARN, f"Checkpoint missing: {model} (see docs/MODEL_SETUP.md)")
        else:
            size = model.stat().st_size
            same = size == EXPECTED_CHECKPOINT_SIZE_BYTES
            show(OK if same else WARN,
                 f"Checkpoint present, {size:,} bytes"
                 + ("" if same else f" (expected {EXPECTED_CHECKPOINT_SIZE_BYTES:,}); run validate_checkpoint.py"))
    except Exception as error:  # noqa: BLE001
        show(FAIL, f"Could not read config.py: {error}")

    print()
    print("Result:", "FAILED - fix the [FAIL] lines above" if problems else "no blocking problems found")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
