"""Pure functions that turn per-face model scores into frame/track/video results.

Aggregation policy (documented in docs/ARCHITECTURE.md):

* A face contributes to the verdict only if it was classified AND passed the
  quality gates (not small, blurry or partial).
* Frame score = mean fake probability of that frame's verdict-eligible faces.
* Track score = mean over the track's eligible faces; tracks with fewer than
  ``MIN_TRACK_FACES`` eligible faces are reported but not used for the video.
* Video score = the highest eligible track score: a video is as suspicious as
  its most suspicious, sufficiently observed face. The mean over all faces is
  reported alongside for comparison.

Scores are uncalibrated model outputs, never probabilities of manipulation.
"""

import numpy as np

from config import FRAME_FLAG_THRESHOLD, MIN_TRACK_FACES

LOCALIZATION_NOTE = (
    "Frame-level localisation: each sampled frame is scored through its face "
    "crops and shown with a bounding box. This is NOT a pixel-level "
    "manipulation mask."
)


def _pct(value):
    return round(float(value) * 100.0, 2)


def summarize_visual(detections, scores, skipped_crops, scoring_available=True):
    """Build the visual-analysis summary.

    ``detections`` is the structure produced by face detection, ``scores``
    maps crop filename -> fake probability (0-1) and ``skipped_crops`` lists
    crops that were not classified.
    """
    frames = []
    predictions = []
    tracks = {}
    eligible_scores = []

    for entry in detections["results"]:
        face_rows = []
        eligible_in_frame = []

        for face in entry["faces"]:
            quality = face.get("quality") or {}
            probability = scores.get(face["crop_filename"])
            classified = probability is not None
            eligible = classified and quality.get("usable_for_verdict", True)

            row = {
                "face_id": face.get("face_id"),
                "track_id": face.get("track_id"),
                "crop_filename": face["crop_filename"],
                "box": {
                    "x": face.get("x"),
                    "y": face.get("y"),
                    "width": face.get("width"),
                    "height": face.get("height"),
                },
                "detection_confidence": face.get("detection_confidence"),
                "quality": quality,
                "classified": classified,
                "used_for_verdict": bool(eligible),
                "fake_probability": _pct(probability) if classified else None,
                "real_probability": _pct(1 - probability) if classified else None,
            }
            face_rows.append(row)

            if classified:
                predictions.append({
                    "filename": face["crop_filename"],
                    "frame": entry["frame"],
                    "prediction": "FAKE" if probability >= 0.5 else "REAL",
                    "real_probability": row["real_probability"],
                    "fake_probability": row["fake_probability"],
                    "input_dimensions": {
                        "width": face.get("width") or quality.get("min_side_px"),
                        "height": face.get("height") or quality.get("min_side_px"),
                    },
                    "used_for_verdict": bool(eligible),
                })
            if eligible:
                eligible_in_frame.append(probability)
                eligible_scores.append(probability)
                tracks.setdefault(face.get("track_id"), []).append({
                    "frame": entry["frame"],
                    "probability": probability,
                })

        if eligible_in_frame:
            frame_score = _pct(np.mean(eligible_in_frame))
            status = "FLAGGED" if frame_score >= FRAME_FLAG_THRESHOLD else "NOT_FLAGGED"
            reason = (
                "Average face score is at or above the provisional "
                f"{FRAME_FLAG_THRESHOLD:g}% flag threshold."
                if status == "FLAGGED"
                else "Average face score is below the provisional flag threshold."
            )
        else:
            frame_score, status = None, "NOT_ANALYZED"
            if not entry["faces"]:
                reason = "No face was detected in this frame."
            elif not scoring_available:
                reason = "Faces were detected but not scored (visual model unavailable)."
            else:
                reason = "Detected faces were too small, blurry or partial to score."

        frames.append({
            "frame": entry["frame"],
            "annotated_filename": entry.get("annotated_filename"),
            "faces_detected": len(entry["faces"]),
            "faces_classified": sum(1 for r in face_rows if r["classified"]),
            "faces_used_for_verdict": len(eligible_in_frame),
            "faces_skipped": len(entry["faces"]) - sum(1 for r in face_rows if r["classified"]),
            "average_fake_probability": frame_score,
            "status": status,
            "reason": reason,
            "faces": face_rows,
        })

    track_summaries = []
    for track_id, items in sorted(tracks.items(), key=lambda kv: str(kv[0])):
        values = [item["probability"] for item in items]
        track_summaries.append({
            "track_id": track_id,
            "faces_analyzed": len(values),
            "frames": sorted({item["frame"] for item in items}),
            "average_fake_probability": _pct(np.mean(values)),
            "median_fake_probability": _pct(np.median(values)),
            "minimum_fake_probability": _pct(min(values)),
            "maximum_fake_probability": _pct(max(values)),
            "sufficient_observations": len(values) >= MIN_TRACK_FACES,
            "note": "Approximate identity grouping across sampled frames.",
        })

    scoring_tracks = [t for t in track_summaries if t["sufficient_observations"]]
    if scoring_tracks:
        video_score = max(t["average_fake_probability"] for t in scoring_tracks)
        basis = "highest average score among sufficiently observed face tracks"
    elif eligible_scores:
        video_score = _pct(np.mean(eligible_scores))
        basis = "mean of all eligible faces (no track had enough observations)"
    else:
        video_score, basis = None, None

    analysed_frames = [f for f in frames if f["status"] != "NOT_ANALYZED"]
    flagged = [f for f in frames if f["status"] == "FLAGGED"]

    suspicious_frames = sorted(
        flagged, key=lambda f: f["average_fake_probability"], reverse=True
    )

    total_faces = sum(len(e["faces"]) for e in detections["results"])
    quality_warnings = []
    low_quality = sum(
        1
        for frame in frames
        for face in frame["faces"]
        if face["quality"] and not face["quality"].get("usable_for_verdict", True)
    )
    if total_faces and low_quality:
        quality_warnings.append(
            f"{low_quality} of {total_faces} detected faces were small, blurry or "
            "partial and were kept out of the verdict."
        )
    if frames and len(analysed_frames) < len(frames):
        quality_warnings.append(
            f"{len(frames) - len(analysed_frames)} of {len(frames)} sampled frames "
            "had no scorable face."
        )

    return {
        "aggregation_method": basis,
        "average_fake_probability_all_eligible_faces": (
            _pct(np.mean(eligible_scores)) if eligible_scores else None
        ),
        "video_fake_score": video_score,
        "faces_classified": len(predictions),
        "faces_used_for_verdict": len(eligible_scores),
        "faces_skipped": len(skipped_crops),
        "predictions": predictions,
        "skipped_crops": skipped_crops,
        "tracks": track_summaries,
        "frames_with_score": len(analysed_frames),
        "flagged_fraction": (
            round(len(flagged) / len(analysed_frames), 3) if analysed_frames else None
        ),
        "quality_warnings": quality_warnings,
        "frame_localization": {
            "performed": True,
            "type": "frame-level (face bounding box); not pixel-level",
            "method": "Mean fake probability of verdict-eligible face crops per frame",
            "threshold": FRAME_FLAG_THRESHOLD,
            "threshold_status": "provisional, not tuned on labelled data",
            "frames_analyzed": len(frames),
            "frames_flagged": len(flagged),
            "frames": frames,
            "suspicious_frames": suspicious_frames,
            "note": LOCALIZATION_NOTE,
        },
        "limitations": [
            "Scores are uncalibrated model outputs, not probabilities of manipulation.",
            "Only sampled frames are examined, not every frame of the video.",
            "Only facial regions are analysed; manipulation elsewhere is not detected.",
            "Face tracks are approximate because frames are sampled seconds apart.",
            "Performance on manipulation methods unseen in training is not guaranteed.",
        ],
    }
