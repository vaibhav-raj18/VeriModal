import re
import shutil
from pathlib import Path
from uuid import uuid4

from werkzeug.utils import secure_filename

from config import (
    ALLOWED_VIDEO_EXTENSIONS,
    PROCESSED_FOLDER,
    UPLOAD_FOLDER,
)

VIDEO_ID_PATTERN = re.compile(r"[a-f0-9]{32}")


def is_allowed_video(filename):
    extension = Path(filename or "").suffix.lower().lstrip(".")
    return extension in ALLOWED_VIDEO_EXTENSIONS


def generate_video_id():
    return uuid4().hex


def is_valid_video_id(video_id):
    return isinstance(video_id, str) and bool(VIDEO_ID_PATTERN.fullmatch(video_id))


def safe_original_name(filename):
    """Sanitised display name. Never used to build a path on its own."""
    cleaned = secure_filename(filename or "")
    return cleaned or "video"


def find_uploaded_video(video_id):
    """Return the stored upload for a validated video id, or None."""
    if not is_valid_video_id(video_id):
        return None
    matches = sorted(UPLOAD_FOLDER.glob(f"{video_id}_*"))
    return matches[0] if matches else None


def processed_dir(video_id, create=False):
    """Folder holding all generated artefacts for a video id."""
    if not is_valid_video_id(video_id):
        raise ValueError("A valid video ID is required.")
    folder = PROCESSED_FOLDER / video_id
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    return folder


def delete_video_artifacts(video_id):
    """Delete the upload and processed folder for ONE video id.

    Only paths that resolve inside the uploads/processed folders are touched.
    Returns the number of filesystem entries removed.
    """
    if not is_valid_video_id(video_id):
        raise ValueError("A valid video ID is required.")

    removed = 0
    upload = find_uploaded_video(video_id)
    if upload is not None and upload.resolve().parent == UPLOAD_FOLDER.resolve():
        upload.unlink()
        removed += 1

    folder = (PROCESSED_FOLDER / video_id).resolve()
    if folder.parent == PROCESSED_FOLDER.resolve() and folder.is_dir():
        shutil.rmtree(folder)
        removed += 1
    return removed
