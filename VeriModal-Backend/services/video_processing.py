
import cv2
from pathlib import Path

from config import UPLOAD_FOLDER, PROCESSED_FOLDER


def inspect_video(video_id, stored_filename):
    """
    Extract video metadata and representative frames.
    """

    video_path = UPLOAD_FOLDER / stored_filename

    if not video_path.exists():
        raise FileNotFoundError("Uploaded video could not be found.")

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError("Unable to open the uploaded video.")

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0 or frame_count <= 0:
            raise ValueError("Invalid or unsupported video file.")

        duration = frame_count / fps

        # Create a separate folder for this video's extracted frames
        frame_folder = PROCESSED_FOLDER / video_id
        frame_folder.mkdir(parents=True, exist_ok=True)

        # Extract up to 10 representative frames
        number_of_frames = min(10, frame_count)

        frame_positions = [
            int(i * (frame_count - 1) / max(number_of_frames - 1, 1))
            for i in range(number_of_frames)
        ]

        extracted_frames = []

        for index, position in enumerate(frame_positions):
            capture.set(cv2.CAP_PROP_POS_FRAMES, position)

            success, frame = capture.read()

            if not success:
                continue

            frame_filename = f"frame_{index + 1:03d}.jpg"
            frame_path = frame_folder / frame_filename

            saved = cv2.imwrite(str(frame_path), frame)

            if saved:
                extracted_frames.append({
                    "frame_number": position,
                    "filename": frame_filename,
                    "timestamp_seconds": round(position / fps, 2)
                })

        if not extracted_frames:
            raise ValueError("No video frames could be extracted.")

        return {
            "video_id": video_id,
            "metadata": {
                "duration_seconds": round(duration, 2),
                "fps": round(fps, 2),
                "total_frames": frame_count,
                "resolution": {
                    "width": width,
                    "height": height
                }
            },
            "extracted_frame_count": len(extracted_frames),
            "frames": extracted_frames
        }

    finally:
        capture.release()
