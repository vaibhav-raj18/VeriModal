from pathlib import Path
import threading

import cv2
import numpy as np
import timm
import torch
import re


from config import BASE_DIR, PROCESSED_FOLDER


MODEL_PATH = BASE_DIR / "models" / "xception_model.pt"
MIN_FACE_SIZE = 64
IMAGE_SIZE = 224
SUSPICIOUS_FRAME_THRESHOLD = 50.0

_model = None
_model_lock = threading.Lock()


def load_classifier():
    """Load Xception once and reuse it for subsequent predictions."""

    global _model

    if _model is not None:
        return _model

    with _model_lock:
        if _model is not None:
            return _model

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Xception checkpoint not found: {MODEL_PATH}"
            )

        torch.set_num_threads(2)

        model = timm.create_model(
            "legacy_xception",
            pretrained=False,
            num_classes=2
        )

        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(
            checkpoint["model_state"],
            strict=True
        )

        model.eval()
        _model = model

    return _model


def preprocess_face(image):
    """Convert an OpenCV face crop into the model's expected tensor."""

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    image = image.astype(np.float32) / 255.0

    image = np.transpose(image, (2, 0, 1))

    tensor = torch.from_numpy(image)

    mean = torch.tensor(
        [0.485, 0.456, 0.406],
        dtype=torch.float32
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225],
        dtype=torch.float32
    ).view(3, 1, 1)

    return ((tensor - mean) / std).unsqueeze(0)


def classify_video_faces(video_id):
    
    """Classify detected face crops and aggregate their model scores."""

    crops_folder = (
        PROCESSED_FOLDER
        / video_id
        / "face_detection"
        / "face_crops"
    )

    if not crops_folder.exists():
        raise FileNotFoundError(
            "Face crops not found. Run face detection first."
        )

    crop_files = sorted(crops_folder.glob("*.jpg"))

    if not crop_files:
        raise ValueError(
            "No face crops available for classification."
        )

    model = load_classifier()

    predictions = []
    skipped_crops = []

    person_groups = {}


    for crop_path in crop_files:

        image = cv2.imread(str(crop_path))

        if image is None:
            skipped_crops.append({
                "filename": crop_path.name,
                "reason": "Unable to read image."
            })
            continue

        height, width = image.shape[:2]

        if min(height, width) < MIN_FACE_SIZE:
            skipped_crops.append({
                "filename": crop_path.name,
                "reason": "Face crop is smaller than 64 pixels."
            })
            continue

        input_tensor = preprocess_face(image)

        with torch.inference_mode():
            output = model(input_tensor)
            probabilities = torch.softmax(output, dim=1)[0]

        real_probability = float(probabilities[0].item())
        fake_probability = float(probabilities[1].item())

        prediction = (
            "FAKE"
            if fake_probability >= 0.5
            else "REAL"
        )

        frame_name = crop_path.name.split("_face_")[0]
        frame_name = frame_name.replace("crop_", "") + ".jpg"

        predictions.append({
            "filename": crop_path.name,
            "frame": frame_name,
            "prediction": prediction,
            "real_probability": round(real_probability * 100, 2),
            "fake_probability": round(fake_probability * 100, 2),
            "input_dimensions": {
                "width": width,
                "height": height
            }
        })

        match = re.search(r"_face_(\d+)", crop_path.stem)

        face_slot = (
            match.group(1)
            if match
            else "unknown"
        )

        person_groups.setdefault(face_slot, []).append(
            fake_probability * 100
        )


    if not predictions:
        raise ValueError(
            "No usable face crops were available for classification."
        )
            # ---------- Frame-level suspiciousness analysis ----------

    frame_folder = PROCESSED_FOLDER / video_id
    frame_files = sorted(frame_folder.glob("frame_*.jpg"))

    # Create an entry for every extracted frame.
    frame_groups = {
        frame_path.name: {
            "predictions": [],
            "skipped": 0
        }
        for frame_path in frame_files
    }

    # Group successful predictions by their original frame.
    for item in predictions:
        frame_groups.setdefault(
            item["frame"],
            {"predictions": [], "skipped": 0}
        )

        frame_groups[item["frame"]]["predictions"].append(item)

    # Also account for face crops skipped during classification.
    for item in skipped_crops:
        frame_name = item["filename"].split("_face_")[0]
        frame_name = frame_name.replace("crop_", "") + ".jpg"

        frame_groups.setdefault(
            frame_name,
            {"predictions": [], "skipped": 0}
        )

        frame_groups[frame_name]["skipped"] += 1

    frame_results = []

    for frame_name, group in frame_groups.items():

        face_predictions = group["predictions"]

        if not face_predictions:
            frame_results.append({
                "frame": frame_name,
                "annotated_filename": f"detected_{frame_name}",
                "faces_detected": group["skipped"],
                "faces_classified": 0,
                "faces_skipped": group["skipped"],
                "average_fake_probability": None,
                "status": "NOT_ANALYZED",
                "reason": "No usable face predictions available."
            })
            continue

        average_fake = sum(
            face["fake_probability"]
            for face in face_predictions
        ) / len(face_predictions)

        average_fake = round(average_fake, 2)

        status = (
            "FLAGGED"
            if average_fake >= SUSPICIOUS_FRAME_THRESHOLD
            else "NOT_FLAGGED"
        )

        frame_results.append({
            "frame": frame_name,
            "annotated_filename": f"detected_{frame_name}",
            "faces_detected": (
                len(face_predictions) + group["skipped"]
            ),
            "faces_classified": len(face_predictions),
            "faces_skipped": group["skipped"],
            "average_fake_probability": average_fake,
            "status": status,
            "reason": (
                "Frame exceeded the experimental suspiciousness threshold."
                if status == "FLAGGED"
                else "Frame remained below the experimental threshold."
            )
        })

    suspicious_frames = sorted(
        [
            frame for frame in frame_results
            if frame["status"] == "FLAGGED"
        ],
        key=lambda item: item["average_fake_probability"],
        reverse=True
    )

    average_fake_probability = sum(
        item["fake_probability"] for item in predictions
    ) / len(predictions)

    average_real_probability = 100 - average_fake_probability

    
    video_assessment = "INCONCLUSIVE"

    person_summary = []

    for face_slot, scores in sorted(person_groups.items()):
        person_summary.append({
        "face_slot": face_slot,
        "faces_analyzed": len(scores),
        "average_fake_probability": round(
            sum(scores) / len(scores), 2
        ),
        "minimum_fake_probability": round(min(scores), 2),
        "maximum_fake_probability": round(max(scores), 2)
    })

    return {
        "video_id": video_id,
        "model": "Xception",
        "architecture": "timm legacy_xception",
        "model_checkpoint": "xception_model.pt",
        "input_size": IMAGE_SIZE,
        "classification_performed": True,
        "aggregation_method": "Arithmetic mean of face-crop fake probabilities",
        "video_assessment": video_assessment,
        "average_fake_probability": round(
            average_fake_probability, 2
        ),
        "average_real_probability": round(
            average_real_probability, 2
        ),
        "faces_classified": len(predictions),
        "faces_skipped": len(skipped_crops),
        "predictions": predictions,
        "skipped_crops": skipped_crops,
        "limitations": [
            "Face crops are extracted using MTCNN.",
"Predictions can vary substantially across faces and frames.",
"Model scores are not calibrated authenticity probabilities.",
        ],
        "frame_localization": {
            "performed": True,
            "method": "Average fake probability of classified face crops per frame",
            "threshold": SUSPICIOUS_FRAME_THRESHOLD,
            "frames_analyzed": len(frame_results),
            "frames_flagged": len(suspicious_frames),
            "frames": frame_results,
            "suspicious_frames": suspicious_frames
        },
          "person_summary": person_summary,
"assessment_note": (
    "Experimental model scores only. "
    "A reliable REAL or FAKE verdict cannot be established "
    "without further model validation."
),      
    }
