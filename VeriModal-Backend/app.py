from importlib.util import find_spec
import shutil

from flask import Flask, jsonify

from config import (
    DEBUG,
    HOST,
    MAX_CONTENT_LENGTH,
    PORT,
    PRELOAD_MODEL,
    PROCESSED_FOLDER,
    UPLOAD_FOLDER,
)
from routes.video_routes import video_bp
from services.audio_detector import audio_detector_status
from services.deepfake_classifier import get_model_status, start_background_preload
from services.face_detection import detector_status
from utils.cors import init_cors

APP_VERSION = "2.0.0"


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)

    init_cors(app)

    @app.route("/api/health", methods=["GET"])
    def health_check():
        model = get_model_status()
        return jsonify({
            "status": "success",
            "message": "VeriModal Backend is running!",
            "application": "VeriModal",
            "version": APP_VERSION,
            "device": "cpu",
            "capabilities": {
                "ffmpeg": shutil.which("ffmpeg") is not None,
                "ffprobe": shutil.which("ffprobe") is not None,
                "librosa": find_spec("librosa") is not None,
                "torch": model["dependencies"]["torch"],
                "timm": model["dependencies"]["timm"],
                "face_detector": detector_status(),
            },
            "visual_model": {
                "available": model["available"],
                "unavailable_reason": model["unavailable_reason"],
                "checkpoint_present": model["checkpoint_present"],
                "checkpoint_size_matches_expected": model["checkpoint_size_matches_expected"],
                "state": model["state"],
                "loaded": model["loaded"],
                "validation": model["validation"]["status"],
                "validation_reason": model["validation"].get("reason"),
                "mode": model["mode"],
            },
            "audio_detector": audio_detector_status(),
        }), 200

    app.register_blueprint(video_bp, url_prefix="/api")

    @app.errorhandler(413)
    def file_too_large(_error):
        limit_mb = MAX_CONTENT_LENGTH // (1024 * 1024)
        return jsonify({
            "status": "error",
            "code": "too_large",
            "message": f"Video exceeds the maximum upload size of {limit_mb} MB.",
        }), 413

    @app.errorhandler(404)
    def not_found(_error):
        return jsonify({"status": "error", "code": "not_found",
                        "message": "Endpoint not found."}), 404

    @app.errorhandler(405)
    def method_not_allowed(_error):
        return jsonify({"status": "error", "code": "method_not_allowed",
                        "message": "Method not allowed."}), 405

    @app.errorhandler(500)
    def internal_error(_error):
        return jsonify({"status": "error", "code": "internal_error",
                        "message": "An unexpected server error occurred."}), 500

    return app


app = create_app()


if __name__ == "__main__":
    # Debug is off by default: the Werkzeug debugger allows code execution and
    # the reloader would load the model twice. Set VERIMODAL_DEBUG=1 to enable.
    if PRELOAD_MODEL:
        start_background_preload()  # no-op unless torch, timm and the checkpoint exist
    app.run(host=HOST, port=PORT, debug=DEBUG, use_reloader=False, threaded=True)
