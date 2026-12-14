"""Face detection, cropping and quality assessment.

Two detector back-ends are supported:

* MTCNN (``facenet-pytorch``): used when installed. Finds angled and profile
  faces. On the committed sample clip it found 30 faces in 10 frames, against
  19 for Haar (every profile face was missed by Haar).
* OpenCV Haar cascade: dependency-free fallback. Frontal faces only.

The detector is created lazily and cached, so importing this module is cheap
and the API still starts when MTCNN/torch are not installed.
"""

import json
import shutil
import threading

import cv2
import numpy as np

from config import (
    BLUR_LAPLACIAN_THRESHOLD,
    DETECTION_MIN_CONFIDENCE,
    FACE_CROP_MARGIN,
    FACE_DETECTOR,
    HAAR_CASCADE_PATH,
    JPEG_QUALITY,
    MAX_FACES_PER_FRAME,
    MIN_CLASSIFIABLE_FACE_PX,
    MIN_DETECTABLE_FACE_PX,
    PARTIAL_FACE_CLIP_FRACTION,
    PROCESSED_FOLDER,
)
from services.face_tracking import assign_tracks

_detector = None
_detector_lock = threading.Lock()


class _MTCNNBackend:
    name = "mtcnn"

    def __init__(self):
        import torch
        from facenet_pytorch import MTCNN

        self._mtcnn = MTCNN(
            image_size=224,
            margin=0,
            min_face_size=MIN_DETECTABLE_FACE_PX,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=False,
            keep_all=True,
            device=torch.device("cpu"),
        )

    def detect(self, frame_bgr):
        from PIL import Image

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        boxes, probabilities = self._mtcnn.detect(Image.fromarray(rgb))
        found = []
        if boxes is None or probabilities is None:
            return found
        for box, probability in zip(boxes, np.asarray(probabilities).reshape(-1)):
            box = np.asarray(box, dtype=np.float32)
            if (
                np.isfinite(box).all()
                and box[2] > box[0]
                and box[3] > box[1]
                and np.isfinite(probability)
                and probability >= DETECTION_MIN_CONFIDENCE
            ):
                found.append((box, float(probability)))
        return found


class _HaarBackend:
    name = "haar"

    def __init__(self):
        path = HAAR_CASCADE_PATH
        cascade = cv2.CascadeClassifier(str(path)) if path.exists() else None
        if cascade is None or cascade.empty():
            cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
        if cascade.empty():
            raise RuntimeError("OpenCV Haar cascade could not be loaded.")
        self._cascade = cascade

    def detect(self, frame_bgr):
        gray = cv2.equalizeHist(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
        rects = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(MIN_DETECTABLE_FACE_PX, MIN_DETECTABLE_FACE_PX),
        )
        # Haar produces no probability, so confidence is reported as None.
        return [
            (np.array([x, y, x + w, y + h], dtype=np.float32), None)
            for (x, y, w, h) in rects
        ]


def get_face_detector(force=None):
    """Return the cached detector. ``force`` may be 'haar' or 'mtcnn'."""
    global _detector

    choice = (force or FACE_DETECTOR or "auto").lower()

    if force is None and _detector is not None:
        return _detector

    with _detector_lock:
        if force is None and _detector is not None:
            return _detector

        detector = None
        if choice in ("auto", "mtcnn"):
            try:
                detector = _MTCNNBackend()
            except Exception as error:  # ImportError, torch/DLL problems, ...
                if choice == "mtcnn":
                    raise RuntimeError(
                        f"MTCNN was requested but is unavailable: {error}"
                    ) from error
                detector = None
        if detector is None:
            detector = _HaarBackend()

        if force is None:
            _detector = detector
        return detector


def detector_status():
    """Cheap status for /api/health (does not construct a detector)."""
    from importlib.util import find_spec

    mtcnn_installed = find_spec("facenet_pytorch") is not None
    if FACE_DETECTOR == "haar" or (FACE_DETECTOR == "auto" and not mtcnn_installed):
        active = "haar"
    else:
        active = "mtcnn"
    return {
        "configured": FACE_DETECTOR,
        "mtcnn_installed": mtcnn_installed,
        "expected_backend": active,
        "loaded_backend": _detector.name if _detector is not None else None,
    }


def assess_face_quality(crop_bgr, frame_shape, box):
    """Quality measurements for one face crop.

    ``box`` is the *unclipped* detector box (x1, y1, x2, y2) in frame pixels.
    """
    frame_h, frame_w = frame_shape[:2]
    x1, y1, x2, y2 = box
    box_w, box_h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    full_area = box_w * box_h
    clipped_w = max(0.0, min(x2, frame_w) - max(x1, 0))
    clipped_h = max(0.0, min(y2, frame_h) - max(y1, 0))
    clipped_fraction = 1.0 - (clipped_w * clipped_h) / full_area

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    # Resize first so sharpness is comparable between large and small faces.
    gray224 = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    sharpness = float(cv2.Laplacian(gray224, cv2.CV_64F).var())
    brightness = float(gray.mean())
    contrast = float(gray.std())
    min_side = int(min(crop_bgr.shape[:2]))

    flags = []
    if min_side < MIN_CLASSIFIABLE_FACE_PX:
        flags.append("small")
    if sharpness < BLUR_LAPLACIAN_THRESHOLD:
        flags.append("blurry")
    if clipped_fraction > PARTIAL_FACE_CLIP_FRACTION:
        flags.append("partial")
    if brightness < 40:
        flags.append("dark")
    elif brightness > 220:
        flags.append("overexposed")
    if contrast < 20:
        flags.append("low_contrast")

    # Small faces are not classified at all; blurry/partial faces are
    # classified but kept out of the verdict. Lighting flags are warnings only.
    classifiable = "small" not in flags
    usable_for_verdict = classifiable and not ({"blurry", "partial"} & set(flags))

    return {
        "min_side_px": min_side,
        "sharpness": round(sharpness, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "clipped_fraction": round(float(clipped_fraction), 3),
        "flags": flags,
        "classifiable": classifiable,
        "usable_for_verdict": usable_for_verdict,
    }


def crop_face(frame_bgr, box, margin=FACE_CROP_MARGIN):
    """Crop ``box`` (plus optional margin) from the frame, clipped to bounds."""
    frame_h, frame_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    pad_x, pad_y = (x2 - x1) * margin, (y2 - y1) * margin
    cx1 = max(0, int(round(x1 - pad_x)))
    cy1 = max(0, int(round(y1 - pad_y)))
    cx2 = min(frame_w, int(round(x2 + pad_x)))
    cy2 = min(frame_h, int(round(y2 + pad_y)))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return frame_bgr[cy1:cy2, cx1:cx2].copy()


def detect_in_frame(frame_bgr, detector=None):
    """Detect faces in one BGR frame. Returns face dicts with crops attached."""
    detector = detector or get_face_detector()
    detections = detector.detect(frame_bgr)

    # Keep the largest faces first, up to the configured maximum.
    detections.sort(
        key=lambda item: (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]),
        reverse=True,
    )
    detections = detections[:MAX_FACES_PER_FRAME]
    # Stable reading order (left to right) for naming and display.
    detections.sort(key=lambda item: item[0][0])

    faces = []
    for box, confidence in detections:
        crop = crop_face(frame_bgr, box)
        if crop is None or crop.size == 0:
            continue
        x1 = max(0, int(round(box[0])))
        y1 = max(0, int(round(box[1])))
        x2 = min(frame_bgr.shape[1], int(round(box[2])))
        y2 = min(frame_bgr.shape[0], int(round(box[3])))
        if x2 <= x1 or y2 <= y1:
            continue
        faces.append({
            "x": x1,
            "y": y1,
            "width": x2 - x1,
            "height": y2 - y1,
            "detection_confidence": confidence,
            "quality": assess_face_quality(crop, frame_bgr.shape, box),
            "_crop": crop,
        })
    return faces


def detect_faces(video_id, progress=None):
    """Detect faces in every extracted frame of a video.

    Writes face crops and annotated frames to
    ``processed/<id>/face_detection`` and a ``detections.json`` summary that
    later stages (classification, reporting) read back. ``progress`` is an
    optional callable ``progress(done, total)``.
    """
    frame_folder = PROCESSED_FOLDER / video_id
    output_folder = frame_folder / "face_detection"
    crops_folder = output_folder / "face_crops"

    if not frame_folder.exists():
        raise FileNotFoundError("Processed frames not found. Inspect the video first.")

    frame_files = sorted(frame_folder.glob("frame_*.jpg"))
    if not frame_files:
        raise FileNotFoundError("No extracted frames were found.")

    if output_folder.exists():
        shutil.rmtree(output_folder)
    crops_folder.mkdir(parents=True, exist_ok=True)

    detector = get_face_detector()
    jpeg = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]

    results = []
    total_faces = 0

    for position, frame_path in enumerate(frame_files, start=1):
        frame = cv2.imread(str(frame_path))
        if frame is None:
            results.append({
                "frame": frame_path.name,
                "face_count": 0,
                "faces": [],
                "annotated_filename": None,
                "error": "Frame could not be read.",
            })
            continue

        faces = detect_in_frame(frame, detector)
        annotated = frame.copy()

        for face_number, face in enumerate(faces, start=1):
            crop_filename = f"crop_{frame_path.stem}_face_{face_number:02d}.jpg"
            if not cv2.imwrite(str(crops_folder / crop_filename), face.pop("_crop"), jpeg):
                raise RuntimeError(f"Unable to save face crop: {crop_filename}")
            face["face_id"] = f"{frame_path.stem}_face_{face_number:02d}"
            face["crop_filename"] = crop_filename
            cv2.rectangle(
                annotated,
                (face["x"], face["y"]),
                (face["x"] + face["width"], face["y"] + face["height"]),
                (0, 255, 0),
                2,
            )
            total_faces += 1

        annotated_name = f"detected_{frame_path.name}"
        if not cv2.imwrite(str(output_folder / annotated_name), annotated, jpeg):
            raise RuntimeError(f"Unable to save annotated frame: {annotated_name}")

        results.append({
            "frame": frame_path.name,
            "face_count": len(faces),
            "faces": faces,
            "annotated_filename": annotated_name,
        })

        if progress:
            progress(position, len(frame_files))

    track_count = assign_tracks([entry["faces"] for entry in results])

    summary = {
        "video_id": video_id,
        "detector": detector.name,
        "frames_analyzed": len(results),
        "frames_with_faces": sum(1 for entry in results if entry["face_count"] > 0),
        "total_faces_detected": total_faces,
        "approximate_tracks": track_count,
        "annotated_frames_folder": str(output_folder),
        "face_crops_folder": str(crops_folder),
        "results": results,
    }

    (output_folder / "detections.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    return summary


def load_detections(video_id):
    """Read the detections written by :func:`detect_faces`, or None."""
    path = PROCESSED_FOLDER / video_id / "face_detection" / "detections.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
