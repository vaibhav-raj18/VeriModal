"""Approximate face tracking across sampled frames.

Frames are sampled seconds apart, so identity continuity cannot be guaranteed.
Tracks are therefore a *grouping aid* (per-face score summaries) and are
labelled "approximate" wherever they are shown.
"""


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _center_distance_ratio(a, b):
    acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    size = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 1.0)
    return (((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5) / size


def assign_tracks(frames, min_iou=0.2, max_center_ratio=0.8):
    """Assign ``track_id`` to every face dict, in place.

    ``frames`` is a list (ordered by time) of lists of face dicts, each with
    ``x``, ``y``, ``width`` and ``height``. Greedy matching against the most
    recent box of every open track. Returns the number of tracks created.
    """
    tracks = []  # each: {"id": int, "box": (x1, y1, x2, y2)}

    for faces in frames:
        candidates = []
        for face_index, face in enumerate(faces):
            box = (
                face["x"], face["y"],
                face["x"] + face["width"], face["y"] + face["height"],
            )
            for track_index, track in enumerate(tracks):
                overlap = _iou(box, track["box"])
                near = _center_distance_ratio(box, track["box"])
                if overlap >= min_iou or near <= max_center_ratio:
                    # Higher is better: overlap first, closeness as tie-break.
                    candidates.append((overlap - 0.1 * near, face_index, track_index))

        candidates.sort(reverse=True)
        used_faces, used_tracks = set(), set()
        for _, face_index, track_index in candidates:
            if face_index in used_faces or track_index in used_tracks:
                continue
            used_faces.add(face_index)
            used_tracks.add(track_index)
            face = faces[face_index]
            tracks[track_index]["box"] = (
                face["x"], face["y"],
                face["x"] + face["width"], face["y"] + face["height"],
            )
            face["track_id"] = tracks[track_index]["id"]

        for face_index, face in enumerate(faces):
            if face_index in used_faces:
                continue
            track_id = len(tracks) + 1
            tracks.append({
                "id": track_id,
                "box": (
                    face["x"], face["y"],
                    face["x"] + face["width"], face["y"] + face["height"],
                ),
            })
            face["track_id"] = track_id

    return len(tracks)
