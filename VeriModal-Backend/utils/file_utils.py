
from pathlib import Path
from uuid import uuid4

from config import ALLOWED_VIDEO_EXTENSIONS


def is_allowed_video(filename):
    extension = Path(filename).suffix.lower().lstrip(".")

    return extension in ALLOWED_VIDEO_EXTENSIONS


def generate_video_id():
    return uuid4().hex
