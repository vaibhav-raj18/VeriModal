
import cv2
import numpy as np

from config import PROCESSED_FOLDER


def extract_visual_features(video_id):
    """
    Extract basic visual features from detected face crops.
    """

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
            "No face crops available for feature extraction."
        )

    results = []

    for crop_path in crop_files:

        image = cv2.imread(str(crop_path))

        if image is None:
            continue

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        brightness = float(np.mean(gray))

        contrast = float(np.std(gray))

        sharpness = float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F
            ).var()
        )

        edges = cv2.Canny(
            gray,
            100,
            200
        )

        edge_density = float(
            np.count_nonzero(edges) / edges.size
        )

        texture_variation = float(
            np.std(gray)
        )

        height, width = gray.shape

        results.append({
            "filename": crop_path.name,
            "dimensions": {
                "width": width,
                "height": height
            },
            "brightness": round(brightness, 2),
            "contrast": round(contrast, 2),
            "sharpness": round(sharpness, 2),
            "edge_density": round(edge_density, 4),
            "texture_variation": round(
                texture_variation, 2
            )
        })

    if not results:
        raise ValueError(
            "Unable to extract features from face crops."
        )

    return {
        "video_id": video_id,
        "faces_analyzed": len(results),
        "features": results
    }
