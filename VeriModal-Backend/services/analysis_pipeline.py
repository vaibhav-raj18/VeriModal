"""Unified end-to-end analysis: one call turns an uploaded video into a report.

Stages (each isolated, so a failure in one does not discard the others):
    inspect -> faces -> visual -> audio -> av -> fusion -> report

Only a video that cannot be decoded at all aborts the analysis.
"""

import json
import os
import platform
import gc
import time
from importlib import metadata
from pathlib import Path

from config import (
    AV_ANALYSIS_FPS,
    AV_MAX_SECONDS,
    FACE_CROP_MARGIN,
    FRAME_FLAG_THRESHOLD,
    MAX_FACES_PER_FRAME,
    PROCESSED_FOLDER,
    SAMPLE_MAX_FRAMES,
    SAMPLE_MIN_FRAMES,
    SAMPLES_PER_SECOND,
)
from services import audio_detector
from services.audio_processing import NoAudioTrackError, extract_audio
from services.audio_quality_analysis import analyze_audio_quality
from services.av_consistency import analyze_av_consistency
from services.deepfake_classifier import (
    classify_video_faces,
    classifier_runtime_info,
    try_load_classifier,
    validation_for_current_model,
)
from services.evidence import render_evidence_frames
from services.face_detection import detect_faces, detector_status
from services.fusion import fuse
from utils.resources import peak_rss_mb
from services.visual_aggregation import summarize_visual
from services.video_processing import inspect_video
from utils.file_utils import find_uploaded_video

SCHEMA_VERSION = "2.0"

STAGES = [
    ("inspect", "Inspecting video and sampling frames", 8),
    ("faces", "Detecting faces", 22),
    ("visual", "Classifying faces with Xception", 34),
    ("audio", "Extracting and analysing audio", 8),
    ("av", "Checking audio-visual consistency", 20),
    ("fusion", "Combining evidence", 4),
    ("report", "Writing report", 4),
]


class AnalysisCancelled(Exception):
    pass


def _noop(*_args, **_kwargs):
    return None


def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def environment_info():
    return {
        "python": platform.python_version(),
        "platform": platform.system(),
        "device": "cpu",
        "cpu_count": os.cpu_count(),
        "torch": _version("torch"),
        "timm": _version("timm"),
        "opencv": _version("opencv-python") or _version("opencv-python-headless"),
        "librosa": _version("librosa"),
        "peak_memory_mb": peak_rss_mb(),  # of the whole server process so far
        **classifier_runtime_info(),
    }


def _visual_stage(video_id, inspection, progress):
    """Detection + classification + aggregation + evidence rendering."""
    timestamps = {f["filename"]: f["timestamp_seconds"] for f in inspection["frames"]}
    # Try to load the model first: an incompatible checkpoint is then reported
    # as 'model unavailable' with the face-detection evidence still rendered.
    model = try_load_classifier()

    progress("faces", "Detecting faces", 0.0)
    detections = detect_faces(
        video_id, progress=lambda done, total: progress("faces", "Detecting faces", done / total)
    )

    detection_summary = {
        "detector": detections["detector"],
        "frames_analyzed": detections["frames_analyzed"],
        "frames_with_faces": detections["frames_with_faces"],
        "total_faces_detected": detections["total_faces_detected"],
        "approximate_tracks": detections["approximate_tracks"],
    }

    base = {
        "detection": detection_summary,
        "model": {k: model[k] for k in (
            "architecture", "checkpoint_present", "checkpoint_size_bytes",
            "checkpoint_size_matches_expected", "mode", "state", "available",
            "unavailable_reason", "load_error", "validation")},
        "timestamps": timestamps,
    }

    if detections["total_faces_detected"] == 0:
        visual = summarize_visual(detections, {}, [], scoring_available=False)
        visual.update(base)
        visual["status"] = "no_faces"
        visual["reason"] = (
            "No face was detected in the sampled frames, so visual facial "
            "analysis was unavailable. This is not evidence that the video is genuine."
        )
        return visual

    if not model["available"]:
        progress("visual", "Visual model unavailable", 1.0)
        visual = summarize_visual(detections, {}, [], scoring_available=False)
        visual.update(base)
        visual["status"] = "model_unavailable"
        visual["reason"] = model["unavailable_reason"]
        render_evidence_frames(video_id, visual["frame_localization"]["frames"], timestamps)
        return visual

    progress("visual", "Classifying faces with Xception", 0.0)
    classification = classify_video_faces(
        video_id,
        progress=lambda done, total: progress(
            "visual", "Classifying faces with Xception", done / max(total, 1)),
    )
    classification.update(base)
    classification["model"]["settings"] = classification.pop("model_settings", None)
    classification["status"] = (
        "completed" if classification["video_fake_score"] is not None else "no_usable_faces"
    )
    if classification["status"] == "no_usable_faces":
        classification["reason"] = (
            "Faces were detected but all were too small, blurry or partial to score."
        )
    render_evidence_frames(video_id, classification["frame_localization"]["frames"], timestamps)
    return classification


def _audio_stage(video_id, video_path, has_audio_hint):
    if has_audio_hint is False:
        return {"status": "no_audio_track", "reason": "The video has no audio track.",
                "deepfake_detector": audio_detector.audio_detector_status()}, None
    try:
        extraction = extract_audio(video_path, video_id)
    except NoAudioTrackError:
        return {"status": "no_audio_track", "reason": "The video has no audio track.",
                "deepfake_detector": audio_detector.audio_detector_status()}, None

    wav_path = Path(extraction["audio_path"])
    quality = analyze_audio_quality(video_id)

    features, features_note = None, None
    try:
        from services.audio_feature_extraction import extract_audio_features
        features = extract_audio_features(video_id)["features"]
    except Exception as error:  # librosa missing or failing must not abort
        features_note = f"Acoustic features unavailable: {error}"

    result = {
        "status": "completed",
        "extraction": {k: extraction[k] for k in ("sample_rate", "channels", "format")},
        "quality": quality,
        "features": features,
        "features_note": features_note,
        "deepfake_detector": audio_detector.run_audio_detector(wav_path),
    }
    return result, wav_path


def run_analysis(video_id, progress=None, original_filename=None):
    """Analyse an uploaded video and return the full report (also saved)."""
    progress = progress or _noop
    started = time.perf_counter()
    timings, errors = {}, []

    video_path = find_uploaded_video(video_id)
    if video_path is None:
        raise FileNotFoundError("Uploaded video not found.")

    def timed(name, function, *args):
        begin = time.perf_counter()
        try:
            return function(*args)
        finally:
            timings[name] = round(time.perf_counter() - begin, 2)

    # ---- inspect (fatal on failure: nothing to analyse) --------------------
    progress("inspect", "Inspecting video and sampling frames", 0.0)
    inspection = timed("inspect", inspect_video, video_id, video_path.name)
    progress("inspect", "Inspecting video and sampling frames", 1.0)
    media = {
        **inspection["metadata"],
        "file_size_bytes": video_path.stat().st_size,
        "frames_sampled": inspection["extracted_frame_count"],
        "undecodable_frame_positions": inspection.get("undecodable_positions", 0),
    }

    # ---- visual (faces + classification) ----------------------------------
    try:
        visual = timed("visual_total", _visual_stage, video_id, inspection, progress)
    except AnalysisCancelled:
        raise
    except Exception as error:
        errors.append({"stage": "visual", "message": f"{type(error).__name__}: {error}"})
        visual = {
            "status": "error",
            "reason": f"Visual analysis failed: {error}",
            "model": {"validation": validation_for_current_model()},
            "quality_warnings": [],
        }

    # ---- audio ---------------------------------------------------------------
    progress("audio", "Extracting and analysing audio", 0.0)
    wav_path = None
    try:
        audio, wav_path = timed("audio", _audio_stage, video_id, video_path,
                                inspection["metadata"].get("has_audio"))
    except AnalysisCancelled:
        raise
    except Exception as error:
        errors.append({"stage": "audio", "message": f"{type(error).__name__}: {error}"})
        audio = {"status": "error", "reason": f"Audio analysis failed: {error}",
                 "deepfake_detector": audio_detector.audio_detector_status()}
    progress("audio", "Extracting and analysing audio", 1.0)

    # ---- audio-visual consistency -------------------------------------------
    progress("av", "Checking audio-visual consistency", 0.0)
    try:
        audio_visual = timed("audio_visual", analyze_av_consistency, video_path, wav_path)
    except AnalysisCancelled:
        raise
    except Exception as error:
        errors.append({"stage": "av", "message": f"{type(error).__name__}: {error}"})
        audio_visual = {
            "status": "not_assessable", "preliminary": True, "result": None,
            "reason": f"analysis failed ({type(error).__name__}: {error})",
        }
    progress("av", "Checking audio-visual consistency", 1.0)

    # ---- fusion ---------------------------------------------------------------
    progress("fusion", "Combining evidence", 0.0)
    fusion = fuse(visual, audio, audio_visual, validation_for_current_model())
    progress("fusion", "Combining evidence", 1.0)

    timings["total"] = round(time.perf_counter() - started, 2)
    result = {
        "schema_version": SCHEMA_VERSION,
        "video_id": video_id,
        "original_filename": original_filename,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "media": media,
        "visual": visual,
        "audio": audio,
        "audio_visual": audio_visual,
        "fusion": fusion,
        "errors": errors,
        "settings": {
            "sample_min_frames": SAMPLE_MIN_FRAMES,
            "sample_max_frames": SAMPLE_MAX_FRAMES,
            "samples_per_second": SAMPLES_PER_SECOND,
            "max_faces_per_frame": MAX_FACES_PER_FRAME,
            "face_crop_margin": FACE_CROP_MARGIN,
            "frame_flag_threshold": FRAME_FLAG_THRESHOLD,
            "av_fps": AV_ANALYSIS_FPS,
            "av_max_seconds": AV_MAX_SECONDS,
        },
        "environment": environment_info(),
        "detector": detector_status(),
        "timings_seconds": timings,
    }

    progress("report", "Writing report", 0.0)
    _write_result(video_id, result)
    progress("report", "Writing report", 1.0)
    return result


def _write_result(video_id, result):
    folder = PROCESSED_FOLDER / video_id
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / "analysis_result.json.tmp"
    temp.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    temp.replace(folder / "analysis_result.json")


def load_result(video_id):
    path = PROCESSED_FOLDER / video_id / "analysis_result.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
