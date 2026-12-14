"""Preliminary audio-visual consistency check (mouth motion vs speech energy).

What it does
------------
Measures how much the mouth region of the largest detected face moves over
time and correlates that with the speech-energy envelope of the audio, over a
small range of time offsets. To avoid arbitrary correlation cut-offs, the
observed correlation is compared with a null distribution built by circularly
shifting the audio envelope (random offsets >= 2 s). A small p-value means the
alignment is unlikely to be chance for THIS clip.

What it does NOT do
-------------------
* It is not a lip-sync deepfake detector and no pretrained lip-sync model is
  used. Its output is never treated as evidence of manipulation.
* Absence of synchrony is common in genuine video (off-screen speaker, music,
  voice-over, hand over mouth, little mouth movement), so "no synchrony
  detected" is informational only.
* Only the largest face is followed; head and camera motion are not removed.
"""

import numpy as np

from config import (
    AV_ANALYSIS_FPS,
    AV_DETECT_EVERY_N_FRAMES,
    AV_MAX_LAG_MS,
    AV_MAX_SECONDS,
    AV_MIN_FACE_COVERAGE,
    AV_MIN_SPEECH_SECONDS,
    AV_PERMUTATIONS,
)

METHOD = (
    "Mouth-region frame-difference energy of the largest face, correlated with "
    "the speech-energy envelope over small time offsets, compared against "
    "circularly shifted audio (permutation test)."
)

LIMITATIONS = [
    "Preliminary heuristic, not a trained lip-sync detector.",
    "Never used as evidence of manipulation; absence of synchrony is common in genuine video.",
    "Only the largest face is followed; head and camera motion are not removed.",
    "Resolution is limited by the analysis frame rate "
    f"({AV_ANALYSIS_FPS} fps, about {1000 // AV_ANALYSIS_FPS} ms per step).",
]


# ------------------------------------------------------------ core maths --
def _smooth(values, width=3):
    if width <= 1:
        return values
    kernel = np.ones(width) / width
    out = np.convolve(np.nan_to_num(values, nan=0.0), kernel, mode="same")
    valid = np.convolve((~np.isnan(values)).astype(float), kernel, mode="same")
    result = np.where(valid > 0.5, out / np.maximum(valid, 1e-9), np.nan)
    return result


def _masked_pearson(a, b):
    mask = ~np.isnan(a) & ~np.isnan(b)
    if mask.sum() < 30:
        return None
    x, y = a[mask], b[mask]
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt((x * x).sum() * (y * y).sum())
    if denom <= 1e-12:
        return None
    return float((x * y).sum() / denom)


def _best_over_lags(motion, envelope, lags):
    best_corr, best_lag, per_lag = None, 0, {}
    for lag in lags:
        corr = _masked_pearson(motion, np.roll(envelope, -lag))
        per_lag[lag] = corr
        if corr is not None and (best_corr is None or corr > best_corr):
            best_corr, best_lag = corr, lag
    return best_corr, best_lag, per_lag


def correlate_with_null(motion, envelope, fps, max_lag_ms=AV_MAX_LAG_MS,
                        permutations=AV_PERMUTATIONS, min_shift_seconds=2.0, seed=0):
    """Correlate ``motion`` with ``envelope`` and test against shifted controls.

    Positive lag means the audio lags behind the mouth movement.
    Returns None when the signals do not contain enough valid samples.
    """
    motion = _smooth(np.asarray(motion, dtype=float))
    envelope = np.asarray(envelope, dtype=float)
    count = len(motion)
    max_lag = int(round(max_lag_ms / 1000.0 * fps))
    lags = list(range(-max_lag, max_lag + 1))

    observed, best_lag, per_lag = _best_over_lags(motion, envelope, lags)
    if observed is None:
        return None

    min_shift = int(min_shift_seconds * fps)
    rng = np.random.default_rng(seed)
    exceed, done = 0, 0
    if count > 2 * min_shift + 1:
        for _ in range(permutations):
            shift = int(rng.integers(min_shift, count - min_shift))
            null_best, _, _ = _best_over_lags(motion, np.roll(envelope, shift), lags)
            if null_best is None:
                continue
            done += 1
            if null_best >= observed:
                exceed += 1
    p_value = (exceed + 1) / (done + 1) if done else None

    return {
        "best_correlation": round(observed, 3),
        "best_lag_ms": int(round(best_lag * 1000.0 / fps)),
        "zero_lag_correlation": (
            None if per_lag.get(0) is None else round(per_lag[0], 3)
        ),
        "p_value": None if p_value is None else round(p_value, 4),
        "permutations": done,
    }


def speech_envelope(signal, rate, fps, n_frames):
    """RMS of the audio in windows centred on each analysis frame time."""
    window = max(int(rate / fps), 1)
    env = np.zeros(n_frames, dtype=float)
    for i in range(n_frames):
        centre = int((i / fps) * rate)
        start = max(0, centre - window // 2)
        segment = signal[start:start + window]
        env[i] = float(np.sqrt(np.mean(segment.astype(np.float64) ** 2))) if len(segment) else 0.0
    return env


# ---------------------------------------------------------- video side --
def _interpolate_boxes(key_indices, key_boxes, n_frames, fps):
    """Linear box interpolation between key frames that plausibly show the
    same face; frames far from any detection are left as NaN."""
    boxes = np.full((n_frames, 4), np.nan)
    if not key_indices:
        return boxes
    hold = int(fps)  # hold a box for at most ~1 s past a detection
    for a in range(len(key_indices)):
        i0, b0 = key_indices[a], np.asarray(key_boxes[a], dtype=float)
        boxes[i0] = b0
        if a + 1 < len(key_indices):
            i1, b1 = key_indices[a + 1], np.asarray(key_boxes[a + 1], dtype=float)
            size = max(b0[2] - b0[0], b1[2] - b1[0], 1.0)
            shift = np.hypot((b0[0] + b0[2] - b1[0] - b1[2]) / 2,
                             (b0[1] + b0[3] - b1[1] - b1[3]) / 2)
            if shift < size:  # same face: interpolate
                for i in range(i0 + 1, i1):
                    t = (i - i0) / (i1 - i0)
                    boxes[i] = b0 * (1 - t) + b1 * t
            else:
                for i in range(i0 + 1, min(i1, i0 + hold + 1)):
                    boxes[i] = b0
        else:
            for i in range(i0 + 1, min(n_frames, i0 + hold + 1)):
                boxes[i] = b0
    return boxes


def _mouth_motion(gray_frames, boxes, scale_x, scale_y):
    n = len(gray_frames)
    import cv2

    rois = []
    for i in range(n):
        box = boxes[i]
        if np.isnan(box).any():
            rois.append(None)
            continue
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        mx1, mx2 = x1 + 0.2 * w, x2 - 0.2 * w
        my1, my2 = y1 + 0.55 * h, y2
        frame = gray_frames[i]
        ih, iw = frame.shape
        ix1, ix2 = int(max(0, mx1 * scale_x)), int(min(iw, mx2 * scale_x))
        iy1, iy2 = int(max(0, my1 * scale_y)), int(min(ih, my2 * scale_y))
        if ix2 - ix1 < 4 or iy2 - iy1 < 4:
            rois.append(None)
            continue
        roi = cv2.resize(frame[iy1:iy2, ix1:ix2], (48, 32), interpolation=cv2.INTER_AREA)
        rois.append(roi.astype(np.float32))

    motion = np.full(n, np.nan)
    for i in range(1, n):
        if rois[i] is not None and rois[i - 1] is not None:
            a, b = rois[i - 1], rois[i]
            motion[i] = float(np.mean(np.abs((b - b.mean()) - (a - a.mean()))) / 255.0)
    return motion


def _read_video_samples(video_path, fps_target, max_seconds):
    """Sample frames at ``fps_target``; detect the largest face on key frames."""
    import cv2

    from services.face_detection import get_face_detector

    detector = get_face_detector(force="haar")  # fast; no GPU/torch needed
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("Unable to open the video for audio-visual analysis.")

    try:
        source_fps = capture.get(cv2.CAP_PROP_FPS) or 0
        if source_fps <= 0:
            raise ValueError("Video frame rate is unknown.")
        step = max(1, int(round(source_fps / fps_target)))
        effective_fps = source_fps / step
        max_samples = int(max_seconds * effective_fps)

        small_gray, key_indices, key_boxes = [], [], []
        index, sampled = 0, 0
        scale_x = scale_y = 1.0

        while sampled < max_samples:
            ok = capture.grab()
            if not ok:
                break
            if index % step == 0:
                ok, frame = capture.retrieve()
                if not ok or frame is None:
                    break
                height, width = frame.shape[:2]
                small_w = 320
                small_h = max(1, int(round(height * small_w / width)))
                scale_x, scale_y = small_w / width, small_h / height
                small_gray.append(
                    cv2.cvtColor(cv2.resize(frame, (small_w, small_h)), cv2.COLOR_BGR2GRAY)
                )
                if sampled % AV_DETECT_EVERY_N_FRAMES == 0:
                    detections = detector.detect(frame)
                    if detections:
                        box, _ = max(
                            detections,
                            key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]),
                        )
                        key_indices.append(sampled)
                        key_boxes.append([
                            box[0] * scale_x, box[1] * scale_y,
                            box[2] * scale_x, box[3] * scale_y,
                        ])
                sampled += 1
            index += 1
        return small_gray, key_indices, key_boxes, effective_fps
    finally:
        capture.release()


# ------------------------------------------------------------ public API --
def _not_assessable(reason, **extra):
    return {
        "status": "not_assessable",
        "preliminary": True,
        "result": None,
        "reason": reason,
        "method": METHOD,
        "interpretation": "Audio-visual consistency could not be assessed: " + reason,
        "limitations": LIMITATIONS,
        **extra,
    }


def analyze_av_consistency(video_path, wav_path):
    """Run the preliminary audio-visual consistency analysis."""
    from services.audio_quality_analysis import load_wav_mono

    if wav_path is None:
        return _not_assessable("the video has no audio track.")

    signal, rate = load_wav_mono(wav_path)
    if len(signal) == 0:
        return _not_assessable("the audio track is empty.")

    gray_frames, key_indices, key_boxes, fps = _read_video_samples(
        video_path, AV_ANALYSIS_FPS, AV_MAX_SECONDS
    )
    n = len(gray_frames)
    if n < int(3 * fps):
        return _not_assessable("the video is too short (under 3 seconds).")

    boxes = _interpolate_boxes(key_indices, key_boxes, n, fps)
    coverage = float(np.mean(~np.isnan(boxes[:, 0])))
    envelope = speech_envelope(signal, rate, fps, n)
    speech_threshold = 0.1 * envelope.max() if envelope.max() > 0 else 0
    speech_seconds = float(np.sum(envelope > speech_threshold) / fps) if speech_threshold else 0.0

    common = {
        "analysed_seconds": round(n / fps, 1),
        "analysis_fps": round(fps, 2),
        "face_coverage": round(coverage, 3),
        "speech_seconds": round(speech_seconds, 1),
        "face_selection": "largest detected face",
    }

    if coverage < AV_MIN_FACE_COVERAGE:
        return _not_assessable(
            f"a face was visible in only {coverage:.0%} of the analysed frames "
            f"(needs {AV_MIN_FACE_COVERAGE:.0%}).", **common)
    if speech_seconds < AV_MIN_SPEECH_SECONDS:
        return _not_assessable(
            f"only {speech_seconds:.1f} s of speech-level audio was found "
            f"(needs {AV_MIN_SPEECH_SECONDS:.0f} s).", **common)

    motion = _mouth_motion(gray_frames, boxes, 1.0, 1.0)
    stats = correlate_with_null(motion, envelope, fps)
    if stats is None:
        return _not_assessable("too little mouth movement was measurable.", **common)

    significant = stats["p_value"] is not None and stats["p_value"] < 0.05
    if significant:
        result = "synchrony_detected"
        text = (
            "Mouth movement and speech energy were aligned more closely than "
            "chance would explain, which is consistent with the audio "
            "belonging to the visible speaker."
        )
        if abs(stats["best_lag_ms"]) >= 300:
            text += (
                f" The best alignment was offset by about {abs(stats['best_lag_ms'])} ms."
            )
    else:
        result = "no_synchrony_detected"
        text = (
            "No synchrony between mouth movement and speech energy could be "
            "distinguished from chance. This is common in genuine video and "
            "is not evidence of manipulation."
        )

    return {
        "status": "completed",
        "preliminary": True,
        "result": result,
        "method": METHOD,
        "interpretation": text,
        "limitations": LIMITATIONS,
        **common,
        **stats,
    }
