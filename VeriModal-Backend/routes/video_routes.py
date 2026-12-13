"""HTTP API.

Recommended workflow (used by the frontend):

    POST   /api/analyze                    upload + start analysis (202)
    GET    /api/analysis/<id>/status       progress / state
    GET    /api/analysis/<id>/result       full report (when completed)
    POST   /api/analysis/<id>/cancel       cooperative cancel
    DELETE /api/analysis/<id>              delete the upload and all artefacts
    GET    /api/evidence/<id>/frame/<f>    annotated frame image
    GET    /api/evidence/<id>/crop/<f>     face crop image

The individual step endpoints from earlier versions are kept for debugging.
"""

import re
from typing import NamedTuple

from flask import Blueprint, jsonify, request, send_from_directory

from config import PROCESSED_FOLDER, UPLOAD_FOLDER
from services.analysis_pipeline import load_result
from services.audio_feature_extraction import extract_audio_features
from services.audio_processing import NoAudioTrackError, extract_audio
from services.audio_quality_analysis import analyze_audio_quality
from services.deepfake_classifier import classify_video_faces, get_model_status
from services.face_detection import detect_faces
from services.feature_extraction import extract_visual_features
from services.jobs import job_manager
from services.model_validation import get_validation_status
from services.video_processing import inspect_video, probe_streams
from services.visual_analysis import analyze_visual_features
from utils.file_utils import (
    delete_video_artifacts,
    find_uploaded_video,
    generate_video_id,
    is_allowed_video,
    is_valid_video_id,
    safe_original_name,
)

video_bp = Blueprint("video", __name__)

FRAME_NAME = re.compile(r"detected_frame_\d{3,4}\.jpg")
CROP_NAME = re.compile(r"crop_frame_\d{3,4}_face_\d{2}\.jpg")


def _error(message, status, code=None):
    body = {"status": "error", "message": message}
    if code:
        body["code"] = code
    return jsonify(body), status


class SavedUpload(NamedTuple):
    video_id: str
    original: str
    path: object


def _json_video_id():
    data = request.get_json(silent=True) or {}
    video_id = data.get("video_id", "")
    return video_id if is_valid_video_id(video_id) else None


def _save_upload():
    """Validate and store the upload. Returns a SavedUpload, or an error response."""
    if "video" not in request.files:
        return _error("No video file was provided.", 400, "no_file")

    video = request.files["video"]
    if not video.filename:
        return _error("No video selected.", 400, "no_file")
    if not is_allowed_video(video.filename):
        return _error(
            "Unsupported video format. Use MP4, MOV, AVI, MKV or WebM.", 400, "unsupported_format"
        )

    original = safe_original_name(video.filename)
    video_id = generate_video_id()
    path = UPLOAD_FOLDER / f"{video_id}_{original}"

    try:
        video.save(path)
    except OSError:
        path.unlink(missing_ok=True)
        return _error("The video could not be saved.", 500, "save_failed")

    if path.stat().st_size == 0:
        path.unlink(missing_ok=True)
        return _error("The uploaded file is empty.", 400, "empty_file")

    streams = probe_streams(path)
    if streams is not None and not streams["has_video"]:
        path.unlink(missing_ok=True)
        return _error(
            "The file is not a readable video (no video stream found).", 400, "not_a_video"
        )

    return SavedUpload(video_id, original, path)


# ---------------------------------------------------------------- unified --
@video_bp.route("/analyze", methods=["POST"])
def analyze():
    """Start an analysis. Multipart ``video`` uploads and starts; JSON
    ``{"video_id": ...}`` (re)analyses a video uploaded earlier."""
    if request.files:
        saved = _save_upload()
        if not isinstance(saved, SavedUpload):
            return saved
        video_id, original, path = saved
        size = path.stat().st_size
    else:
        video_id = _json_video_id()
        if video_id is None:
            return _error("A video file or a valid video_id is required.", 400, "bad_request")
        path = find_uploaded_video(video_id)
        if path is None:
            return _error("Uploaded video not found.", 404, "not_found")
        original = path.name.split("_", 1)[1] if "_" in path.name else path.name
        size = path.stat().st_size

    status = job_manager.submit(video_id, original)
    return jsonify({
        "status": "accepted",
        "message": "Analysis started.",
        "video_id": video_id,
        "original_filename": original,
        "file_size_bytes": size,
        "analysis": status,
    }), 202


@video_bp.route("/analysis/<video_id>/status", methods=["GET"])
def analysis_status(video_id):
    if not is_valid_video_id(video_id):
        return _error("Invalid video ID.", 400, "bad_id")
    status = job_manager.status(video_id)
    if status is None:
        return _error("No analysis found for this video.", 404, "not_found")
    return jsonify({"status": "success", "data": status}), 200


@video_bp.route("/analysis/<video_id>/result", methods=["GET"])
def analysis_result(video_id):
    if not is_valid_video_id(video_id):
        return _error("Invalid video ID.", 400, "bad_id")
    status = job_manager.status(video_id)
    if status is None:
        return _error("No analysis found for this video.", 404, "not_found")
    if status["state"] in ("queued", "running"):
        return _error("The analysis is still running.", 409, "not_ready")
    if status["state"] != "completed":
        return _error(status.get("message") or "The analysis did not complete.", 422, status["state"])
    result = load_result(video_id)
    if result is None:
        return _error("The analysis report is missing.", 404, "result_missing")
    return jsonify({"status": "success", "data": result}), 200


@video_bp.route("/analysis/<video_id>/cancel", methods=["POST"])
def analysis_cancel(video_id):
    if not is_valid_video_id(video_id):
        return _error("Invalid video ID.", 400, "bad_id")
    if not job_manager.cancel(video_id):
        return _error("There is no running analysis to cancel.", 409, "not_running")
    return jsonify({"status": "success", "message": "Cancellation requested."}), 202


@video_bp.route("/analysis/<video_id>", methods=["DELETE"])
def analysis_delete(video_id):
    if not is_valid_video_id(video_id):
        return _error("Invalid video ID.", 400, "bad_id")
    status = job_manager.status(video_id)
    if status and status["state"] in ("queued", "running"):
        return _error("Cancel the running analysis before deleting it.", 409, "running")
    removed = delete_video_artifacts(video_id)
    job_manager.forget(video_id)
    if not removed:
        return _error("Nothing to delete for this video.", 404, "not_found")
    return jsonify({"status": "success", "message": "Video and generated files deleted."}), 200


@video_bp.route("/evaluation", methods=["GET"])
def evaluation():
    """Recorded held-out evaluation of the visual model (or its absence)."""
    return jsonify({"status": "success", "data": get_validation_status()}), 200


@video_bp.route("/model-status", methods=["GET"])
def model_status():
    return jsonify({"status": "success", "data": get_model_status()}), 200


# -------------------------------------------------------------- evidence --
def _serve(video_id, folder, filename, pattern):
    if not is_valid_video_id(video_id):
        return _error("Invalid video ID.", 400, "bad_id")
    if not pattern.fullmatch(filename):
        return _error("Invalid file name.", 400, "bad_name")
    if not folder.exists() or not (folder / filename).is_file():
        return _error("File not found.", 404, "not_found")
    response = send_from_directory(str(folder), filename, mimetype="image/jpeg")
    response.headers["Cache-Control"] = "no-store"
    return response


@video_bp.route("/video-frame/<video_id>/<filename>", methods=["GET"])
def get_annotated_video_frame(video_id, filename):
    folder = PROCESSED_FOLDER / video_id / "face_detection"
    return _serve(video_id, folder, filename, FRAME_NAME)


@video_bp.route("/evidence/<video_id>/frame/<filename>", methods=["GET"])
def evidence_frame(video_id, filename):
    folder = PROCESSED_FOLDER / video_id / "face_detection"
    return _serve(video_id, folder, filename, FRAME_NAME)


@video_bp.route("/evidence/<video_id>/crop/<filename>", methods=["GET"])
def evidence_crop(video_id, filename):
    folder = PROCESSED_FOLDER / video_id / "face_detection" / "face_crops"
    return _serve(video_id, folder, filename, CROP_NAME)


# ------------------------------------------------ individual step endpoints --
def _run_step(label, function, *, needs_video=False):
    """Shared wrapper for the single-step endpoints."""
    video_id = _json_video_id()
    if video_id is None:
        return _error("A valid video ID is required.", 400, "bad_id")

    try:
        if needs_video:
            path = find_uploaded_video(video_id)
            if path is None:
                return _error("Uploaded video not found.", 404, "not_found")
            result = function(video_id, path)
        else:
            result = function(video_id)
        return jsonify({
            "status": "success",
            "message": f"{label} completed successfully.",
            "data": result,
        }), 200
    except (ValueError, FileNotFoundError) as error:
        return _error(str(error), 400, "invalid_input")
    except Exception as error:
        print(f"{label.upper()} ERROR: {type(error).__name__}: {error}")
        return _error(f"An unexpected error occurred during {label.lower()}.", 500, "internal_error")


@video_bp.route("/upload-video", methods=["POST"])
def upload_video():
    saved = _save_upload()
    if not isinstance(saved, SavedUpload):
        return saved
    video_id, original, path = saved
    return jsonify({
        "status": "success",
        "message": "Video uploaded successfully.",
        "video_id": video_id,
        "original_filename": original,
        "stored_filename": path.name,
        "file_size_bytes": path.stat().st_size,
    }), 201


@video_bp.route("/inspect-video", methods=["POST"])
def inspect_uploaded_video():
    return _run_step(
        "Video inspection",
        lambda video_id, path: inspect_video(video_id, path.name),
        needs_video=True,
    )


@video_bp.route("/detect-faces", methods=["POST"])
def detect_video_faces():
    return _run_step("Face detection", detect_faces)


@video_bp.route("/extract-features", methods=["POST"])
def extract_video_features():
    return _run_step("Feature extraction", extract_visual_features)


@video_bp.route("/analyze-visual", methods=["POST"])
def analyze_video_visuals():
    return _run_step("Visual analysis", analyze_visual_features)


@video_bp.route("/extract-audio", methods=["POST"])
def extract_video_audio():
    def step(video_id, path):
        try:
            return extract_audio(path, video_id)
        except NoAudioTrackError as error:
            raise ValueError(str(error)) from error

    return _run_step("Audio extraction", step, needs_video=True)


@video_bp.route("/extract-audio-features", methods=["POST"])
def extract_video_audio_features():
    return _run_step("Audio feature extraction", extract_audio_features)


@video_bp.route("/analyze-audio-quality", methods=["POST"])
def analyze_video_audio_quality():
    return _run_step("Audio quality analysis", analyze_audio_quality)


@video_bp.route("/classify-video", methods=["POST"])
def classify_uploaded_video():
    return _run_step("Deepfake classification", classify_video_faces)
