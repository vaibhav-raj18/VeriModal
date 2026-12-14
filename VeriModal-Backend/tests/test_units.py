"""Unit tests for pure logic. No model, torch or librosa required."""

import numpy as np
import pytest

from services import fusion
from services.audio_quality_analysis import analyze_signal, frame_rms
from services.av_consistency import correlate_with_null, speech_envelope
from services.deepfake_classifier import (
    _find_state_dict,
    _read_checkpoint_settings,
    preprocess_faces,
)
from services.face_tracking import assign_tracks
from services.visual_aggregation import summarize_visual

SR = 16000


# ------------------------------------------------------------------ audio --
def test_frame_rms_matches_naive_reference():
    rng = np.random.default_rng(1)
    signal = rng.standard_normal(SR).astype(np.float32) * 0.2
    fast = frame_rms(signal)
    pad = 1024
    padded = np.pad(signal, (pad, pad), mode="reflect")
    naive = np.array([
        np.sqrt(np.mean(padded[i:i + 2048].astype(np.float64) ** 2))
        for i in range(0, len(padded) - 2048 + 1, 512)
    ])
    assert fast.shape == naive.shape
    assert np.allclose(fast, naive, atol=1e-9)


def test_sine_rms_and_peak():
    t = np.arange(SR * 2) / SR
    signal = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    result = analyze_signal(signal, SR)
    metrics = result["quality_metrics"]
    assert metrics["average_rms_energy"] == pytest.approx(0.5 / np.sqrt(2), abs=1e-3)
    assert metrics["peak_amplitude"] == pytest.approx(0.5, abs=1e-3)
    assert metrics["silence_percentage"] < 5
    assert result["quality_rating"] == "good"


def test_clipping_and_silence_detected():
    t = np.arange(SR * 2) / SR
    clipped = np.clip(3 * np.sin(2 * np.pi * 200 * t), -1, 1).astype(np.float32)
    assert analyze_signal(clipped, SR)["quality_metrics"]["clipping_percentage"] > 5
    assert any("clipping" in w for w in analyze_signal(clipped, SR)["warnings"])

    silent = np.zeros(SR * 2, dtype=np.float32)
    result = analyze_signal(silent, SR)
    assert result["quality_rating"] == "poor"
    assert any("silence" in w.lower() for w in result["warnings"])


def test_half_silent_signal_percentage():
    t = np.arange(SR * 2) / SR
    tone = (0.4 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    signal = np.concatenate([tone, np.zeros(SR * 2, dtype=np.float32)])
    pct = analyze_signal(signal, SR)["quality_metrics"]["silence_percentage"]
    assert 40 < pct < 60


# --------------------------------------------------- audio-visual statistics --
def _speech_like(n, rng):
    envelope = np.convolve(rng.random(n) > 0.7, np.ones(5) / 5, mode="same")
    return envelope.astype(float)


def test_av_detects_synchrony_when_present():
    rng = np.random.default_rng(3)
    fps, n = 12, 360
    envelope = _speech_like(n, rng)
    motion = envelope + 0.05 * rng.standard_normal(n)
    result = correlate_with_null(motion, envelope, fps, permutations=200)
    assert result["best_correlation"] > 0.8
    assert result["p_value"] < 0.05
    assert abs(result["best_lag_ms"]) <= 100


def test_av_recovers_lag_direction():
    rng = np.random.default_rng(4)
    fps, n, lag = 12, 360, 3
    audio = _speech_like(n, rng)
    motion = np.roll(audio, -lag)  # audio lags the mouth by 3 frames
    result = correlate_with_null(motion, audio, fps, permutations=100)
    assert result["best_lag_ms"] == int(round(lag * 1000 / fps))


def test_av_not_significant_for_independent_signals():
    pvalues = []
    for seed in range(8):
        rng = np.random.default_rng(100 + seed)
        envelope = _speech_like(360, rng)
        motion = _speech_like(360, rng)
        pvalues.append(correlate_with_null(motion, envelope, 12, permutations=200)["p_value"])
    # Under the null the p-value is uniform: most runs must NOT be significant.
    assert sum(p < 0.05 for p in pvalues) <= 2


def test_av_returns_none_for_constant_motion():
    assert correlate_with_null(np.ones(200), np.random.default_rng(0).random(200), 12) is None


def test_speech_envelope_tracks_loudness():
    t = np.arange(SR * 4) / SR
    signal = np.concatenate([np.zeros(SR * 2), 0.5 * np.sin(2 * np.pi * 220 * t[:SR * 2])]).astype(np.float32)
    env = speech_envelope(signal, SR, 12, 4 * 12)
    assert env[:20].max() < 0.01 and env[30:].min() > 0.2


# ----------------------------------------------------------------- tracking --
def _face(x, y, size=100):
    return {"x": x, "y": y, "width": size, "height": size}


def test_tracking_keeps_identity_for_two_faces():
    frames = [
        [_face(50, 50), _face(400, 60)],
        [_face(55, 52), _face(395, 62)],
        [_face(60, 55), _face(390, 65)],
    ]
    assert assign_tracks(frames) == 2
    ids = [[f["track_id"] for f in frame] for frame in frames]
    assert ids[0] == ids[1] == ids[2]
    assert ids[0][0] != ids[0][1]


def test_tracking_new_track_for_new_face():
    frames = [[_face(50, 50)], [_face(50, 50), _face(500, 300)]]
    assert assign_tracks(frames) == 2


# -------------------------------------------------------------- aggregation --
def _detections(per_frame_scores, quality_ok=True):
    results, scores = [], {}
    for index, frame_scores in enumerate(per_frame_scores, start=1):
        faces = []
        for number, probability in enumerate(frame_scores, start=1):
            name = f"crop_frame_{index:03d}_face_{number:02d}.jpg"
            faces.append({
                "face_id": f"frame_{index:03d}_face_{number:02d}", "crop_filename": name,
                "x": 10, "y": 10, "width": 100, "height": 100, "track_id": number,
                "detection_confidence": 0.99,
                "quality": {"usable_for_verdict": quality_ok, "classifiable": True, "min_side_px": 100},
            })
            if probability is not None:
                scores[name] = probability
        results.append({"frame": f"frame_{index:03d}.jpg",
                        "annotated_filename": f"detected_frame_{index:03d}.jpg",
                        "faces": faces, "face_count": len(faces)})
    return {"results": results}, scores


def test_summary_flags_high_frames_and_video_uses_worst_track():
    detections, scores = _detections([[0.9, 0.1]] * 5)
    summary = summarize_visual(detections, scores, [])
    assert summary["video_fake_score"] == 90.0          # worst track, not the mean
    assert summary["average_fake_probability_all_eligible_faces"] == 50.0
    assert summary["frame_localization"]["frames_flagged"] == 5
    assert "NOT a pixel-level" in summary["frame_localization"]["note"]


def test_low_quality_faces_do_not_count():
    detections, scores = _detections([[0.99]] * 4, quality_ok=False)
    summary = summarize_visual(detections, scores, [])
    assert summary["video_fake_score"] is None
    assert summary["faces_used_for_verdict"] == 0
    assert all(f["status"] == "NOT_ANALYZED" for f in summary["frame_localization"]["frames"])
    assert summary["quality_warnings"]


def test_no_scores_means_not_analysed():
    detections, _ = _detections([[0.5]] * 3)
    summary = summarize_visual(detections, {}, [], scoring_available=False)
    assert summary["video_fake_score"] is None
    assert "not scored" in summary["frame_localization"]["frames"][0]["reason"]


# ------------------------------------------------------------------ fusion --
def _visual(score, fraction, faces=20, frames=10, status="completed"):
    return {"status": status, "video_fake_score": score, "flagged_fraction": fraction,
            "faces_used_for_verdict": faces, "frames_with_score": frames, "quality_warnings": []}


AUDIO_NO_DETECTOR = {"status": "completed", "quality": {"quality_rating": "good", "warnings": []},
                     "deepfake_detector": {"available": False}}
AV_NONE = {"status": "not_assessable", "reason": "no face"}
UNVALIDATED = {"validated": False, "status": "unvalidated", "reason": "no report", "metrics": None}
VALIDATED = {"validated": True, "status": "validated", "metrics": {"accuracy": 0.91}}


@pytest.mark.parametrize("score,fraction,expected", [
    (90, 0.9, "LIKELY_MANIPULATED"),
    (10, 0.0, "LIKELY_GENUINE"),
    (60, 0.2, "SUSPICIOUS"),
    (40, 0.35, "SUSPICIOUS"),
    (40, 0.1, "INCONCLUSIVE"),
])
def test_fusion_rules_when_validated(score, fraction, expected):
    result = fusion.fuse(_visual(score, fraction), AUDIO_NO_DETECTOR, AV_NONE, VALIDATED)
    assert result["verdict"] == expected
    assert result["capped_by_validation"] is False


def test_fusion_caps_verdict_without_validation():
    fake = fusion.fuse(_visual(95, 1.0), AUDIO_NO_DETECTOR, AV_NONE, UNVALIDATED)
    assert fake["verdict_before_validation_cap"] == "LIKELY_MANIPULATED"
    assert fake["verdict"] == "SUSPICIOUS" and fake["capped_by_validation"]
    real = fusion.fuse(_visual(5, 0.0), AUDIO_NO_DETECTOR, AV_NONE, UNVALIDATED)
    assert real["verdict"] == "INCONCLUSIVE" and real["capped_by_validation"]
    assert real["evidence_strength"] == "low"
    assert fake["headline_score"]["calibrated"] is False


@pytest.mark.parametrize("status", ["no_faces", "model_unavailable", "no_usable_faces", "error"])
def test_fusion_inconclusive_without_visual_evidence(status):
    result = fusion.fuse({"status": status, "reason": "x"}, AUDIO_NO_DETECTOR, AV_NONE, VALIDATED)
    assert result["verdict"] == "INCONCLUSIVE"
    assert result["headline_score"] is None
    assert result["modalities_used"] == []


def test_fusion_inconclusive_with_too_little_evidence():
    result = fusion.fuse(_visual(99, 1.0, faces=2, frames=2), AUDIO_NO_DETECTOR, AV_NONE, VALIDATED)
    assert result["verdict"] == "INCONCLUSIVE"


def test_fusion_never_invents_audio_score_and_says_so():
    result = fusion.fuse(_visual(90, 0.9), AUDIO_NO_DETECTOR, AV_NONE, VALIDATED)
    assert result["modalities"]["audio"]["used_in_verdict"] is False
    assert any("NOT assessed" in c for c in result["caveats"])


def test_av_result_never_changes_verdict():
    base = fusion.fuse(_visual(60, 0.2), AUDIO_NO_DETECTOR, AV_NONE, VALIDATED)["verdict"]
    for av in ({"status": "completed", "result": "no_synchrony_detected", "interpretation": "x"},
               {"status": "completed", "result": "synchrony_detected", "interpretation": "y"}):
        assert fusion.fuse(_visual(60, 0.2), AUDIO_NO_DETECTOR, av, VALIDATED)["verdict"] == base


# --------------------------------------------------- checkpoint metadata --
def test_checkpoint_settings_default_are_marked_unverified():
    settings, sources = _read_checkpoint_settings({"model_state": {}})
    assert settings["input_size"] == 224 and settings["fake_class_index"] == 1
    assert all("unverified" in v for v in sources.values())


def test_checkpoint_class_to_idx_overrides_label_order():
    # torchvision ImageFolder sorts classes alphabetically: fake=0, real=1.
    settings, sources = _read_checkpoint_settings(
        {"class_to_idx": {"fake": 0, "real": 1}, "img_size": 299,
         "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]})
    assert settings["fake_class_index"] == 0
    assert settings["input_size"] == 299 and settings["mean"] == [0.5, 0.5, 0.5]
    assert sources["fake_class_index"].startswith("checkpoint")


def test_checkpoint_garbage_metadata_is_ignored():
    settings, _ = _read_checkpoint_settings({"img_size": "big", "mean": [1], "class_to_idx": {"a": 3}})
    assert settings["input_size"] == 224 and len(settings["mean"]) == 3


class _T:
    shape = (1,)


def test_find_state_dict_variants():
    assert _find_state_dict({"model_state": {"a": _T()}})[1] == "model_state"
    assert _find_state_dict({"state_dict": {"a": _T()}})[1] == "state_dict"
    assert _find_state_dict({"a": _T(), "b": _T()})[1] == "<root>"
    with pytest.raises(ValueError):
        _find_state_dict({"epoch": 3})


def test_preprocess_shape_and_normalisation():
    crop = np.full((120, 90, 3), 128, dtype=np.uint8)
    settings = {"input_size": 224, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}
    batch = preprocess_faces([crop, crop], settings)
    assert batch.shape == (2, 3, 224, 224) and batch.dtype == np.float32
    assert np.allclose(batch, (128 / 255 - 0.5) / 0.5, atol=1e-3)


# ------------------------------------------------------------------ metrics --
def test_metrics_known_values():
    from services.metrics import compute_metrics, roc_auc
    labels = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    scores = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1, 0.6, 0.4, 0.2, 0.1]
    m = compute_metrics(labels, scores, threshold=0.5)
    assert m["confusion_matrix"] == {"labels": ["real", "fake"], "tp": 3, "fp": 1, "tn": 5, "fn": 1}
    assert m["accuracy"] == pytest.approx(0.8)
    assert m["precision"] == pytest.approx(0.75) and m["recall"] == pytest.approx(0.75)
    assert m["f1"] == pytest.approx(0.75)
    assert m["false_positive_rate"] == pytest.approx(1 / 6)
    assert m["false_negative_rate"] == pytest.approx(0.25)
    assert roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)  # textbook example
    assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)     # all ties
    assert roc_auc([1, 1], [0.2, 0.9]) is None


def test_inverted_scores_give_auc_below_half():
    from services.metrics import roc_auc
    labels = [0, 0, 0, 1, 1, 1]
    assert roc_auc(labels, [0.9, 0.8, 0.7, 0.2, 0.3, 0.1]) == pytest.approx(0.0)
