
import numpy as np

from services.feature_extraction import extract_visual_features


def analyze_visual_features(video_id):

    extraction_result = extract_visual_features(video_id)

    features = extraction_result["features"]

    brightness_values = [
        item["brightness"] for item in features
    ]

    contrast_values = [
        item["contrast"] for item in features
    ]

    sharpness_values = [
        item["sharpness"] for item in features
    ]

    edge_density_values = [
        item["edge_density"] for item in features
    ]

    low_quality_count = sum(
        1 for item in features
        if item["sharpness"] < 20
        or item["dimensions"]["width"] < 40
        or item["dimensions"]["height"] < 40
    )

    return {
        "video_id": video_id,
        "faces_analyzed": len(features),
        "low_quality_crops": low_quality_count,
        "average_features": {
            "brightness": round(
                float(np.mean(brightness_values)), 2
            ),
            "contrast": round(
                float(np.mean(contrast_values)), 2
            ),
            "sharpness": round(
                float(np.mean(sharpness_values)), 2
            ),
            "edge_density": round(
                float(np.mean(edge_density_values)), 4
            )
        },
        "feature_details": features
    }
