"""Render annotated evidence frames.

Output files keep the original naming (``detected_frame_NNN.jpg`` inside
``face_detection/``) so the existing frame endpoint keeps working.

Annotation is frame-level: a box per detected face coloured by its score.
It is NOT a pixel-level manipulation mask.
"""

import cv2

from config import JPEG_QUALITY, PROCESSED_FOLDER

RED = (60, 60, 230)      # BGR
GREEN = (80, 190, 80)
GREY = (150, 150, 150)
WHITE = (255, 255, 255)


def _label(image, text, origin, color):
    scale = max(0.45, min(image.shape[1] / 1400.0, 1.0))
    thickness = 1 if scale < 0.7 else 2
    (w, h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = origin
    y = max(h + baseline + 2, y)
    cv2.rectangle(image, (x, y - h - baseline - 2), (x + w + 6, y + 2), color, -1)
    cv2.putText(image, text, (x + 3, y - baseline), cv2.FONT_HERSHEY_SIMPLEX,
                scale, WHITE, thickness, cv2.LINE_AA)


def render_evidence_frames(video_id, frames, timestamps=None):
    """Re-draw every sampled frame with per-face status.

    ``frames`` is ``visual["frame_localization"]["frames"]``. ``timestamps``
    optionally maps frame filename -> seconds. Returns the number written.
    """
    source_folder = PROCESSED_FOLDER / video_id
    output_folder = source_folder / "face_detection"
    output_folder.mkdir(parents=True, exist_ok=True)
    written = 0

    for frame in frames:
        source = source_folder / frame["frame"]
        image = cv2.imread(str(source))
        if image is None:
            continue

        for face in frame["faces"]:
            box = face["box"]
            x1, y1 = int(box["x"]), int(box["y"])
            x2, y2 = x1 + int(box["width"]), y1 + int(box["height"])
            probability = face.get("fake_probability")

            flags = (face.get("quality") or {}).get("flags", [])
            if probability is None or not face.get("used_for_verdict"):
                color = GREY
                if probability is None:
                    text = "too small to score" if "small" in flags else "not scored"
                else:
                    text = f"{probability:.0f}% (low quality, excluded)"
            elif probability >= 50:
                color, text = RED, f"fake score {probability:.0f}%"
            else:
                color, text = GREEN, f"fake score {probability:.0f}%"

            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
            _label(image, text, (x1, y1 - 4), color)

        status = frame["status"]
        if status == "FLAGGED":
            banner, color = f"FLAGGED  {frame['average_fake_probability']:.0f}%", RED
        elif status == "NOT_FLAGGED":
            banner, color = f"not flagged  {frame['average_fake_probability']:.0f}%", GREEN
        else:
            banner, color = "not analysed", GREY
        if timestamps and frame["frame"] in timestamps:
            banner += f"  @ {timestamps[frame['frame']]:.1f}s"
        _label(image, banner, (8, 24), color)

        target = output_folder / (frame["annotated_filename"] or f"detected_{frame['frame']}")
        if cv2.imwrite(str(target), image, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]):
            written += 1
    return written
