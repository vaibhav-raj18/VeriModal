"""End-to-end API tests against a throw-away data directory.

The visual classifier is replaced by a stub in the tests that need scores
(marked "stub"). Those tests check pipeline plumbing, NOT model accuracy.
"""

import io
import time
from pathlib import Path

import pytest

from conftest import needs_ffmpeg

pytestmark = needs_ffmpeg


def _upload(client, path, name=None):
    with open(path, "rb") as handle:
        return client.post(
            "/api/analyze", data={"video": (io.BytesIO(handle.read()), name or Path(path).name)},
            content_type="multipart/form-data")


def _wait(client, video_id, timeout=180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = client.get(f"/api/analysis/{video_id}/status").get_json()["data"]
        if status["state"] not in ("queued", "running"):
            return status
        time.sleep(0.3)
    raise AssertionError("analysis did not finish in time")


def _run(client, path):
    response = _upload(client, path)
    assert response.status_code == 202, response.get_json()
    video_id = response.get_json()["video_id"]
    status = _wait(client, video_id)
    assert status["state"] == "completed", status
    result = client.get(f"/api/analysis/{video_id}/result")
    assert result.status_code == 200
    return video_id, result.get_json()["data"]


# ------------------------------------------------------------------ basics --
def test_health(client):
    body = client.get("/api/health").get_json()
    assert body["status"] == "success" and body["device"] == "cpu"
    assert body["audio_detector"]["available"] is False
    assert "visual_model" in body and "capabilities" in body


def test_cors_allows_frontend_origin(client):
    response = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert response.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"
    blocked = client.get("/api/health", headers={"Origin": "http://evil.example"})
    assert blocked.headers.get("Access-Control-Allow-Origin") is None


def test_unknown_route_returns_json_404(client):
    response = client.get("/api/nope")
    assert response.status_code == 404 and response.get_json()["status"] == "error"


# -------------------------------------------------------- upload validation --
def test_rejects_missing_file(client):
    assert client.post("/api/analyze", data={}, content_type="multipart/form-data").status_code == 400


def test_rejects_bad_extension(client, media):
    response = _upload(client, media["not_video"])
    assert response.status_code == 400
    assert response.get_json()["code"] == "unsupported_format"


def test_rejects_corrupt_video(client, media):
    response = _upload(client, media["corrupt"])
    assert response.status_code == 400
    assert response.get_json()["code"] == "not_a_video"


def test_rejects_text_renamed_to_mp4(client, media):
    assert _upload(client, media["fake_ext"]).status_code == 400


def test_rejects_empty_file(client):
    response = client.post("/api/analyze", data={"video": (io.BytesIO(b""), "empty.mp4")},
                           content_type="multipart/form-data")
    assert response.status_code == 400


def test_unsafe_filename_is_sanitised(client, media):
    with open(media["silent_noface"], "rb") as handle:
        response = client.post(
            "/api/analyze",
            data={"video": (io.BytesIO(handle.read()), "../../etc/pass wd?.mp4")},
            content_type="multipart/form-data")
    body = response.get_json()
    assert response.status_code == 202
    assert "/" not in body["original_filename"] and ".." not in body["original_filename"]
    _wait(client, body["video_id"])


def test_invalid_ids_are_rejected(client):
    for bad in ("../secret", "abc", "G" * 32, "a" * 31):
        assert client.get(f"/api/analysis/{bad}/status").status_code in (400, 404)
    assert client.post("/api/analyze", json={"video_id": "../x"}).status_code == 400
    assert client.post("/api/detect-faces", json={"video_id": "../x"}).status_code == 400


def test_unknown_valid_id_is_404(client):
    assert client.get("/api/analysis/" + "a" * 32 + "/status").status_code == 404


# ------------------------------------------------------------ full analysis --
def test_video_without_faces_is_inconclusive_not_genuine(client, media):
    _, result = _run(client, media["audio_noface"])
    assert result["schema_version"] == "2.0"
    assert result["visual"]["status"] == "no_faces"
    assert "not evidence that the video is genuine" in result["visual"]["reason"]
    assert result["fusion"]["verdict"] == "INCONCLUSIVE"
    assert result["fusion"]["headline_score"] is None
    assert result["audio"]["status"] == "completed"
    assert result["audio"]["quality"]["quality_metrics"]["peak_amplitude"] > 0
    assert result["audio"]["deepfake_detector"]["available"] is False
    assert result["audio"]["deepfake_detector"]["fake_probability"] is None
    assert result["audio_visual"]["status"] == "not_assessable"
    assert result["media"]["has_audio"] is True
    assert result["environment"]["device"] == "cpu"


def test_video_without_audio_is_handled(client, media):
    _, result = _run(client, media["silent_noface"])
    assert result["audio"]["status"] == "no_audio_track"
    assert result["media"]["has_audio"] is False
    assert result["audio_visual"]["status"] == "not_assessable"
    assert any("no audio track" in c.lower() for c in result["fusion"]["caveats"])


def test_reanalysis_by_video_id(client, media):
    video_id, _ = _run(client, media["silent_noface"])
    again = client.post("/api/analyze", json={"video_id": video_id})
    assert again.status_code == 202
    assert _wait(client, video_id)["state"] == "completed"


def test_status_reports_stage_list(client, media):
    video_id, _ = _run(client, media["silent_noface"])
    status = client.get(f"/api/analysis/{video_id}/status").get_json()["data"]
    assert status["progress"] == 100.0
    assert [s["id"] for s in status["stages"]] == ["inspect", "faces", "visual", "audio", "av", "fusion", "report"]
    assert all(s["status"] == "completed" for s in status["stages"])


def test_result_before_completion_is_409(client):
    from services.jobs import job_manager
    video_id = "b" * 32
    with job_manager._lock:
        job_manager._jobs[video_id] = job_manager._blank_status(video_id)
    try:
        assert client.get(f"/api/analysis/{video_id}/result").status_code == 409
    finally:
        job_manager.forget(video_id)


def test_delete_removes_everything(client, media):
    from config import PROCESSED_FOLDER, UPLOAD_FOLDER
    video_id, _ = _run(client, media["silent_noface"])
    assert (PROCESSED_FOLDER / video_id).exists() and list(UPLOAD_FOLDER.glob(f"{video_id}_*"))
    assert client.delete(f"/api/analysis/{video_id}").status_code == 200
    assert not (PROCESSED_FOLDER / video_id).exists()
    assert not list(UPLOAD_FOLDER.glob(f"{video_id}_*"))
    assert client.get(f"/api/analysis/{video_id}/status").status_code == 404


def test_video_unreadable_by_decoder_fails_cleanly(client, tmp_path):
    """ffprobe sees a video stream but no frames can be decoded."""
    import subprocess
    from conftest import FFMPEG
    good = tmp_path / "good.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc=size=160x120:rate=10:duration=3", "-pix_fmt", "yuv420p", str(good)], check=True)
    data = good.read_bytes()
    truncated = tmp_path / "truncated.mp4"
    truncated.write_bytes(data[: len(data) // 8])  # moov atom lost
    response = _upload(client, truncated)
    if response.status_code == 202:  # ffprobe tolerated it: pipeline must fail gracefully
        status = _wait(client, response.get_json()["video_id"])
        assert status["state"] == "failed" and status["error"]["message"]
    else:
        assert response.status_code == 400


# --------------------------------------------- stub-classifier pipeline tests --
@pytest.fixture
def faces_video(media):
    if "faces" not in media:
        pytest.skip("set VERIMODAL_TEST_FACE_FRAMES to a folder of frame_NNN.jpg files containing faces")
    return media["faces"]


def test_stub_pipeline_localises_and_serves_evidence(client, faces_video):
    """STUB classifier: verifies detection, aggregation, annotation and retrieval."""
    from services import deepfake_classifier
    deepfake_classifier.set_classifier_override(lambda crops: [0.9] * len(crops))

    video_id, result = _run(client, faces_video)
    visual = result["visual"]
    assert visual["status"] == "completed"
    assert visual["model"]["mode"] == "test-stub"
    assert visual["detection"]["total_faces_detected"] > 0
    assert visual["video_fake_score"] == 90.0
    localization = visual["frame_localization"]
    assert localization["frames_flagged"] > 0 and "not pixel-level" in localization["type"]
    assert localization["suspicious_frames"], "flagged frames should be listed"

    # unvalidated model: verdict is capped even though every face scored 90%
    fusion = result["fusion"]
    assert fusion["verdict_before_validation_cap"] in ("LIKELY_MANIPULATED", "SUSPICIOUS")
    assert fusion["verdict"] != "LIKELY_MANIPULATED" and fusion["evidence_strength"] == "low"
    assert any("UNVALIDATED" in c for c in fusion["caveats"])

    # annotated evidence and crops are retrievable
    first = localization["frames"][0]
    image = client.get(f"/api/evidence/{video_id}/frame/{first['annotated_filename']}")
    assert image.status_code == 200 and image.mimetype == "image/jpeg" and len(image.data) > 1000
    assert client.get(f"/api/video-frame/{video_id}/{first['annotated_filename']}").status_code == 200
    face = next(f for f in localization["frames"] if f["faces"])["faces"][0]
    assert client.get(f"/api/evidence/{video_id}/crop/{face['crop_filename']}").status_code == 200

    # path traversal and bad names are refused
    for name in ("..%2F..%2Fconfig.py", "detected_frame_001.png", "x.jpg", "detected_frame_1.jpg"):
        assert client.get(f"/api/evidence/{video_id}/frame/{name}").status_code in (400, 404)
    assert client.get(f"/api/evidence/{'c' * 32}/frame/detected_frame_001.jpg").status_code == 404


def test_pipeline_survives_classifier_crash(client, faces_video):
    """A failing classifier must not discard audio and detection results."""
    from services import deepfake_classifier

    def boom(_crops):
        raise RuntimeError("simulated inference failure")

    deepfake_classifier.set_classifier_override(boom)
    _, result = _run(client, faces_video)
    assert result["visual"]["status"] == "error"
    assert result["errors"] and result["errors"][0]["stage"] == "visual"
    assert result["audio"]["status"] == "completed"
    assert result["fusion"]["verdict"] == "INCONCLUSIVE"


@pytest.fixture
def no_checkpoint(tmp_path, monkeypatch):
    """Point the loader at a missing file, whatever is installed on this machine."""
    from services import deepfake_classifier as dc
    monkeypatch.setattr(dc, "MODEL_PATH", tmp_path / "missing" / "xception_model.pt")
    dc.reset_classifier_cache()
    yield
    monkeypatch.undo()          # restore the real path first, then drop the cached failure
    dc.reset_classifier_cache()


def test_model_unavailable_still_returns_detection_evidence(client, faces_video, no_checkpoint):
    """Without a checkpoint the faces are still detected and shown, and NO score is invented.

    Hermetic: it does not depend on whether a real checkpoint exists on this machine.
    """
    video_id, result = _run(client, faces_video)
    assert result["visual"]["status"] == "model_unavailable"
    assert result["visual"]["model"]["state"] == "checkpoint_missing"
    assert result["visual"]["detection"]["total_faces_detected"] > 0
    assert result["visual"]["video_fake_score"] is None
    assert result["visual"]["frame_localization"]["frames_flagged"] == 0
    assert result["fusion"]["verdict"] == "INCONCLUSIVE"
    assert result["fusion"]["headline_score"] is None
    assert result["fusion"]["modalities_used"] == []


def test_real_checkpoint_inference_is_genuine_and_repeatable(client, faces_video):
    """NO stub installed: the recovered checkpoint scores the detected faces.

    Skipped unless the real checkpoint and an inference engine are available.
    Checks that results are real model outputs (mode, engine, varied scores, the
    same result twice) and that an unvalidated model cannot produce a confident
    verdict. It says nothing about accuracy: the videos are synthetic/unlabelled.
    """
    from services import deepfake_classifier as dc
    status = dc.try_load_classifier()
    if status["state"] != "ready":
        pytest.skip(f"real model not available here: {status['state']}")

    _, first = _run(client, faces_video)
    _, second = _run(client, faces_video)
    for result in (first, second):
        visual = result["visual"]
        assert visual["status"] == "completed"
        assert visual["model"]["mode"] == "checkpoint"                      # never "test-stub"
        assert visual["model"]["settings"]["engine"] in ("torch", "onnxruntime")
        assert 0.0 <= visual["video_fake_score"] <= 100.0
        faces = [f for fr in visual["frame_localization"]["frames"] for f in fr["faces"]]
        assert faces and all(0.0 <= f["fake_probability"] <= 100.0 for f in faces if f.get("fake_probability") is not None)
    assert first["visual"]["video_fake_score"] == second["visual"]["video_fake_score"]   # deterministic
    scores = {round(f["fake_probability"], 3) for fr in first["visual"]["frame_localization"]["frames"]
              for f in fr["faces"] if f.get("fake_probability") is not None}
    assert len(scores) > 1, "different faces must not all get the same score"
    if dc.validation_for_current_model()["status"] != "validated":
        assert first["fusion"]["verdict"] in ("INCONCLUSIVE", "SUSPICIOUS")
        assert first["fusion"]["evidence_strength"] == "low"


def test_cancel_running_analysis(client, faces_video):
    from services import deepfake_classifier

    def slow(crops):
        time.sleep(0.4)
        return [0.2] * len(crops)

    deepfake_classifier.set_classifier_override(slow)
    response = _upload(client, faces_video)
    video_id = response.get_json()["video_id"]
    time.sleep(0.2)
    assert client.post(f"/api/analysis/{video_id}/cancel").status_code in (202, 409)
    assert _wait(client, video_id)["state"] in ("cancelled", "completed")
