"""Shared fixtures. Every test runs against a throw-away data directory."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

# Must be set before `config` is imported anywhere.
_DATA = tempfile.mkdtemp(prefix="verimodal-test-")
os.environ["VERIMODAL_DATA_DIR"] = _DATA
os.environ["VERIMODAL_ENABLE_TEST_HOOKS"] = "1"   # lets tests install a stand-in classifier
os.environ["VERIMODAL_PRELOAD_MODEL"] = "0"       # tests must not load a real checkpoint in the background

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_DATA, ignore_errors=True)


@pytest.fixture(scope="session")
def client():
    from app import create_app
    app = create_app()
    app.testing = True
    return app.test_client()


@pytest.fixture(autouse=True)
def _reset_state():
    from services import audio_detector, deepfake_classifier
    deepfake_classifier.set_classifier_override(None)
    audio_detector.register_audio_detector(None)
    yield
    deepfake_classifier.set_classifier_override(None)


def _ffmpeg(*args):
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *args], check=True)


@pytest.fixture(scope="session")
def media(tmp_path_factory):
    """Small synthetic videos generated with ffmpeg (nothing is committed)."""
    if FFMPEG is None:
        pytest.skip("ffmpeg not installed")
    root = tmp_path_factory.mktemp("media")
    files = {}

    files["silent_noface"] = root / "silent_noface.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=320x240:rate=15:duration=4",
            "-pix_fmt", "yuv420p", str(files["silent_noface"]))

    files["audio_noface"] = root / "audio_noface.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=320x240:rate=15:duration=5",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=5",
            "-pix_fmt", "yuv420p", "-shortest", str(files["audio_noface"]))

    files["corrupt"] = root / "corrupt.mp4"
    files["corrupt"].write_bytes(os.urandom(4096))

    files["not_video"] = root / "notes.txt"
    files["not_video"].write_text("hello")

    files["fake_ext"] = root / "renamed.mp4"
    files["fake_ext"].write_text("this is text pretending to be a video")

    # Face video built from the sample frames of the repository's own test
    # clip, if present locally (skipped otherwise).
    frames = os.environ.get("VERIMODAL_TEST_FACE_FRAMES")
    if frames and Path(frames).is_dir() and list(Path(frames).glob("frame_*.jpg")):
        out = root / "faces.mp4"
        _ffmpeg("-framerate", "2", "-i", str(Path(frames) / "frame_%03d.jpg"),
                "-f", "lavfi", "-i", "sine=frequency=300:duration=5",
                "-vf", "scale=854:480", "-pix_fmt", "yuv420p", "-shortest", str(out))
        files["faces"] = out
    return files
