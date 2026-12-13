"""CORS setup. Uses flask-cors when installed, otherwise a minimal fallback."""

from config import CORS_ORIGINS


def init_cors(app):
    try:
        from flask_cors import CORS
    except ImportError:  # keep the API usable without the optional package
        _install_fallback(app)
        return "fallback"

    CORS(app, resources={r"/api/*": {"origins": CORS_ORIGINS}})
    return "flask-cors"


def _install_fallback(app):
    allowed = set(CORS_ORIGINS)

    @app.after_request
    def add_cors_headers(response):
        from flask import request

        origin = request.headers.get("Origin")
        if origin in allowed and request.path.startswith("/api/"):
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Vary"] = "Origin"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
        return response
