import math
import shutil
import subprocess

import cv2

from config import (
    PROCESSED_FOLDER,
    SAMPLE_MAX_FRAMES,
    SAMPLE_MIN_FRAMES,
    SAMPLES_PER_SECOND,
    UPLOAD_FOLDER,
)


def probe_streams(video_path):
    """Return {'has_video': bool, 'has_audio': bool} using ffprobe.

    Returns None only when ffprobe itself is unavailable (or timed out), so
    callers can fall back to other checks instead of guessing. A file ffprobe
    cannot parse is reported with has_video False and ``unreadable`` True.
    """
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        completed = subprocess.run(
            [
                ffprobe, "-v", "error",
                "-show_entries", "stream=codec_type",
                "-of", "csv=p=0",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if completed.returncode != 0:
        # ffprobe ran but could not parse the file: corrupt or not media.
        return {"has_video": False, "has_audio": False, "unreadable": True}
    kinds = {line.strip() for line in completed.stdout.splitlines() if line.strip()}
    return {"has_video": "video" in kinds, "has_audio": "audio" in kinds}


def choose_frame_count(duration_seconds, total_frames):
    """Number of frames to sample: scales with duration within configured bounds."""
    wanted = math.ceil(max(duration_seconds, 0) * SAMPLES_PER_SECOND)
    wanted = max(SAMPLE_MIN_FRAMES, min(SAMPLE_MAX_FRAMES, wanted))
    return max(1, min(wanted, total_frames))


def inspect_video(video_id, stored_filename):
    """Extract video metadata and evenly spaced representative frames."""

    video_path = UPLOAD_FOLDER / stored_filename

    if not video_path.exists():
        raise FileNotFoundError("Uploaded video could not be found.")

    streams = probe_streams(video_path)
    if streams is not None and not streams["has_video"]:
        raise ValueError("The file does not contain a video stream.")

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError("Unable to open the uploaded video. It may be corrupted.")

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
            raise ValueError("Invalid or unsupported video file.")

        duration = frame_count / fps

        frame_folder = PROCESSED_FOLDER / video_id
        frame_folder.mkdir(parents=True, exist_ok=True)

        # Remove frames from an earlier run of the same video so that stale
        # frames can never be mixed into a new analysis.
        for old in frame_folder.glob("frame_*.jpg"):
            old.unlink()

        number_of_frames = choose_frame_count(duration, frame_count)
        positions = sorted({
            int(i * (frame_count - 1) / max(number_of_frames - 1, 1))
            for i in range(number_of_frames)
        })

        extracted_frames = []
        failed_positions = 0

        for position in positions:
            capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            success, frame = capture.read()

            if not success or frame is None:
                failed_positions += 1
                continue

            index = len(extracted_frames) + 1
            frame_filename = f"frame_{index:03d}.jpg"

            if cv2.imwrite(str(frame_folder / frame_filename), frame):
                extracted_frames.append({
                    "frame_number": position,
                    "filename": frame_filename,
                    "timestamp_seconds": round(position / fps, 2),
                })

        if not extracted_frames:
            raise ValueError(
                "No video frames could be decoded. The file may be corrupted."
            )

        return {
            "video_id": video_id,
            "metadata": {
                "duration_seconds": round(duration, 2),
                "fps": round(fps, 2),
                "total_frames": frame_count,
                "resolution": {"width": width, "height": height},
                "has_audio": None if streams is None else streams["has_audio"],
            },
            "extracted_frame_count": len(extracted_frames),
            "undecodable_positions": failed_positions,
            "frames": extracted_frames,
        }

    finally:
        capture.release()
