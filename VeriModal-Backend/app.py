
from flask import Flask, jsonify
from flask_cors import CORS

from config import (
    UPLOAD_FOLDER,
    PROCESSED_FOLDER,
    MAX_CONTENT_LENGTH
)

from routes.video_routes import video_bp

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)

CORS(app, resources={
    r"/api/*": {
        "origins": [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5174"
        ]
    }
})


@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "success",
        "message": "VeriModal Backend is running!",
        "application": "VeriModal",
        "version": "1.0.0"
    }), 200


app.register_blueprint(video_bp, url_prefix="/api")


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "status": "error",
        "message": "Video exceeds the maximum upload size of 500 MB."
    }), 413


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
