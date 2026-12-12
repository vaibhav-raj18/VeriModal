
import re

from flask import Blueprint, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

from config import UPLOAD_FOLDER, PROCESSED_FOLDER
from utils.file_utils import is_allowed_video, generate_video_id
from services.video_processing import inspect_video
from services.face_detection import detect_faces
from services.feature_extraction import extract_visual_features
from services.visual_analysis import analyze_visual_features
from services.audio_processing import extract_audio
from services.audio_feature_extraction import extract_audio_features
from services.audio_quality_analysis import analyze_audio_quality
from services.deepfake_classifier import classify_video_faces

video_bp = Blueprint("video", __name__)


@video_bp.route("/upload-video", methods=["POST"])
def upload_video():

    if "video" not in request.files:
        return jsonify({
            "status": "error",
            "message": "No video file was provided."
        }), 400

    video = request.files["video"]

    if video.filename == "":
        return jsonify({
            "status": "error",
            "message": "No video selected."
        }), 400

    if not is_allowed_video(video.filename):
        return jsonify({
            "status": "error",
            "message": "Unsupported video format."
        }), 400

    original_filename = secure_filename(video.filename)
    video_id = generate_video_id()

    stored_filename = f"{video_id}_{original_filename}"
    file_path = UPLOAD_FOLDER / stored_filename

    video.save(file_path)

    file_size = file_path.stat().st_size

    return jsonify({
        "status": "success",
        "message": "Video uploaded successfully.",
        "video_id": video_id,
        "original_filename": original_filename,
        "stored_filename": stored_filename,
        "file_size_bytes": file_size
    }), 201


@video_bp.route("/inspect-video", methods=["POST"])
def inspect_uploaded_video():

    data = request.get_json(silent=True) or {}
    video_id = data.get("video_id", "")

    if not isinstance(video_id, str) or not re.fullmatch(r"[a-f0-9]{32}", video_id):
        return jsonify({
            "status": "error",
            "message": "A valid video ID is required."
        }), 400

    matching_files = list(UPLOAD_FOLDER.glob(f"{video_id}_*"))

    if not matching_files:
        return jsonify({
            "status": "error",
            "message": "Uploaded video not found."
        }), 404

    try:
        result = inspect_video(
            video_id,
            matching_files[0].name
        )

        return jsonify({
            "status": "success",
            "message": "Video inspected successfully.",
            "data": result
        }), 200

    except (ValueError, FileNotFoundError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception:
        return jsonify({
            "status": "error",
            "message": "An unexpected error occurred during video inspection."
        }), 500

@video_bp.route("/detect-faces", methods=["POST"])
def detect_video_faces():

    data = request.get_json(silent=True) or {}
    video_id = data.get("video_id", "")

    if not isinstance(video_id, str) or not re.fullmatch(r"[a-f0-9]{32}", video_id):
        return jsonify({
            "status": "error",
            "message": "A valid video ID is required."
        }), 400

    try:
        result = detect_faces(video_id)

        return jsonify({
            "status": "success",
            "message": "Face detection completed successfully.",
            "data": result
        }), 200

    except (ValueError, FileNotFoundError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception as error:
        print(
        f"FACE DETECTION ERROR: "
        f"{type(error).__name__}: {error}"
    )

    return jsonify({
        "status": "error",
        "message": "An unexpected error occurred during face detection."
    }), 500


@video_bp.route("/extract-features", methods=["POST"])
def extract_video_features():

    data = request.get_json(silent=True) or {}
    video_id = data.get("video_id", "")

    if not isinstance(video_id, str) or not re.fullmatch(
        r"[a-f0-9]{32}", video_id
    ):
        return jsonify({
            "status": "error",
            "message": "A valid video ID is required."
        }), 400

    try:
        result = extract_visual_features(video_id)

        return jsonify({
            "status": "success",
            "message": "Visual feature extraction completed successfully.",
            "data": result
        }), 200

    except (ValueError, FileNotFoundError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception as error:
        print(
            f"FEATURE EXTRACTION ERROR: "
            f"{type(error).__name__}: {error}"
        )

        return jsonify({
            "status": "error",
            "message": "An unexpected error occurred during feature extraction."
        }), 500

@video_bp.route("/analyze-visual", methods=["POST"])
def analyze_video_visuals():

    data = request.get_json(silent=True) or {}
    video_id = data.get("video_id", "")

    if not isinstance(video_id, str) or not re.fullmatch(
        r"[a-f0-9]{32}", video_id
    ):
        return jsonify({
            "status": "error",
            "message": "A valid video ID is required."
        }), 400

    try:
        result = analyze_visual_features(video_id)

        return jsonify({
            "status": "success",
            "message": "Visual analysis completed successfully.",
            "data": result
        }), 200

    except (ValueError, FileNotFoundError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception as error:
        print(
            f"VISUAL ANALYSIS ERROR: "
            f"{type(error).__name__}: {error}"
        )

        return jsonify({
            "status": "error",
            "message": "An unexpected error occurred during visual analysis."
        }), 500

@video_bp.route("/extract-audio", methods=["POST"])
def extract_video_audio():

    data = request.get_json(silent=True) or {}
    video_id = data.get("video_id", "")

    if not isinstance(video_id, str) or not re.fullmatch(
        r"[a-f0-9]{32}", video_id
    ):
        return jsonify({
            "status": "error",
            "message": "A valid video ID is required."
        }), 400

    matching_files = list(UPLOAD_FOLDER.glob(f"{video_id}_*"))

    if not matching_files:
        return jsonify({
            "status": "error",
            "message": "Uploaded video not found."
        }), 404

    try:
        result = extract_audio(
            matching_files[0],
            video_id
        )

        return jsonify({
            "status": "success",
            "message": "Audio extracted successfully.",
            "data": result
        }), 200

    except (ValueError, FileNotFoundError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception as error:
        print(
            f"AUDIO EXTRACTION ERROR: "
            f"{type(error).__name__}: {error}"
        )

        return jsonify({
            "status": "error",
            "message": "An unexpected error occurred during audio extraction."
        }), 500

@video_bp.route("/extract-audio-features", methods=["POST"])
def extract_video_audio_features():

    data = request.get_json(silent=True) or {}
    video_id = data.get("video_id", "")

    if not isinstance(video_id, str) or not re.fullmatch(
        r"[a-f0-9]{32}", video_id
    ):
        return jsonify({
            "status": "error",
            "message": "A valid video ID is required."
        }), 400

    try:
        result = extract_audio_features(video_id)

        return jsonify({
            "status": "success",
            "message": "Audio feature extraction completed successfully.",
            "data": result
        }), 200

    except (ValueError, FileNotFoundError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception as error:
        print(
            f"AUDIO FEATURE EXTRACTION ERROR: "
            f"{type(error).__name__}: {error}"
        )

        return jsonify({
            "status": "error",
            "message": "An unexpected error occurred during audio feature extraction."
        }), 500

@video_bp.route("/analyze-audio-quality", methods=["POST"])
def analyze_video_audio_quality():

    data = request.get_json(silent=True) or {}
    video_id = data.get("video_id", "")

    if not isinstance(video_id, str) or not re.fullmatch(
        r"[a-f0-9]{32}", video_id
    ):
        return jsonify({
            "status": "error",
            "message": "A valid video ID is required."
        }), 400

    try:
        result = analyze_audio_quality(video_id)

        return jsonify({
            "status": "success",
            "message": "Audio quality analysis completed successfully.",
            "data": result
        }), 200

    except (ValueError, FileNotFoundError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception as error:
        print(
            f"AUDIO QUALITY ANALYSIS ERROR: "
            f"{type(error).__name__}: {error}"
        )

        return jsonify({
            "status": "error",
            "message": "An unexpected error occurred during audio quality analysis."
        }), 500
@video_bp.route("/classify-video", methods=["POST"])
def classify_uploaded_video():

    data = request.get_json(silent=True) or {}
    video_id = data.get("video_id", "")

    if not isinstance(video_id, str) or not re.fullmatch(
        r"[a-f0-9]{32}", video_id
    ):
        return jsonify({
            "status": "error",
            "message": "A valid video ID is required."
        }), 400

    try:
        result = classify_video_faces(video_id)

        return jsonify({
            "status": "success",
            "message": "Deepfake classification completed.",
            "data": result
        }), 200

    except (ValueError, FileNotFoundError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception as error:
        print(
            f"DEEPFAKE CLASSIFICATION ERROR: "
            f"{type(error).__name__}: {error}"
        )

        return jsonify({
            "status": "error",
            "message": "Deepfake classification failed."
        }), 500
@video_bp.route(
    "/video-frame/<video_id>/<filename>",
    methods=["GET"]
)
def get_annotated_video_frame(video_id, filename):

    if not re.fullmatch(r"[a-f0-9]{32}", video_id):
        return jsonify({
            "status": "error",
            "message": "Invalid video ID."
        }), 400

    if not re.fullmatch(r"detected_frame_\d+\.jpg", filename):
        return jsonify({
            "status": "error",
            "message": "Invalid frame filename."
        }), 400

    frame_folder = (
        PROCESSED_FOLDER
        / video_id
        / "face_detection"
    )

    if not frame_folder.exists():
        return jsonify({
            "status": "error",
            "message": "Annotated frames not found."
        }), 404

    return send_from_directory(
        str(frame_folder),
        filename,
        mimetype="image/jpeg"
    )