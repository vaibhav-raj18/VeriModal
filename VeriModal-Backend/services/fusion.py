"""Transparent, rule-based multimodal fusion.

There is deliberately no weighted sum of scores. Only one component is a
trained detector (the visual Xception model). Audio has no detector and the
audio-visual check is a heuristic, so inventing weights for them would
manufacture a precise-looking score with nothing behind it.

Decision rules (all thresholds are PROVISIONAL and live in config.py):

1. No usable visual evidence                       -> INCONCLUSIVE
2. Fewer than FUSION_MIN_FACES scored faces or
   FUSION_MIN_FRAMES scored frames                 -> INCONCLUSIVE
3. video score >= MANIPULATED_SCORE and flagged
   fraction >= MANIPULATED_FRACTION                -> LIKELY_MANIPULATED
4. video score <= GENUINE_SCORE and flagged
   fraction <= GENUINE_FRACTION                    -> LIKELY_GENUINE
5. video score >= SUSPICIOUS_SCORE or flagged
   fraction >= SUSPICIOUS_FRACTION                 -> SUSPICIOUS
6. otherwise                                     -> INCONCLUSIVE
7. VALIDATION GATE: unless a held-out evaluation of the model is on record
   (see model_validation.py), LIKELY_MANIPULATED is capped at SUSPICIOUS and
   LIKELY_GENUINE at INCONCLUSIVE.

Audio quality and audio-visual consistency are reported as independent
findings and as caveats. They never change the verdict.
"""

from config import (
    FUSION_GENUINE_FLAGGED_FRACTION,
    FUSION_GENUINE_SCORE,
    FUSION_MANIPULATED_FLAGGED_FRACTION,
    FUSION_MANIPULATED_SCORE,
    FUSION_MIN_FACES,
    FUSION_MIN_FRAMES,
    FUSION_SUSPICIOUS_FLAGGED_FRACTION,
    FUSION_SUSPICIOUS_SCORE,
)

VERDICT_LABELS = {
    "LIKELY_MANIPULATED": "Likely manipulated",
    "SUSPICIOUS": "Suspicious - needs further examination",
    "INCONCLUSIVE": "Inconclusive - insufficient evidence",
    "LIKELY_GENUINE": "Likely genuine",
}

THRESHOLDS = {
    "status": "provisional (not tuned on labelled data)",
    "manipulated_score": FUSION_MANIPULATED_SCORE,
    "manipulated_flagged_fraction": FUSION_MANIPULATED_FLAGGED_FRACTION,
    "genuine_score": FUSION_GENUINE_SCORE,
    "genuine_flagged_fraction": FUSION_GENUINE_FLAGGED_FRACTION,
    "suspicious_score": FUSION_SUSPICIOUS_SCORE,
    "suspicious_flagged_fraction": FUSION_SUSPICIOUS_FLAGGED_FRACTION,
    "min_scored_faces": FUSION_MIN_FACES,
    "min_scored_frames": FUSION_MIN_FRAMES,
}

_VISUAL_UNAVAILABLE_TEXT = {
    "no_faces": "No face was detected, so visual facial analysis was unavailable. "
                "This is not evidence that the video is genuine.",
    "model_unavailable": "The visual classifier is not available, so no visual "
                         "assessment could be made.",
    "no_usable_faces": "Faces were detected but all were too small, blurry or "
                       "partial to score.",
    "error": "Visual analysis failed.",
}


def _raw_verdict(score, flagged_fraction):
    if (score >= FUSION_MANIPULATED_SCORE
            and flagged_fraction >= FUSION_MANIPULATED_FLAGGED_FRACTION):
        return "LIKELY_MANIPULATED"
    if (score <= FUSION_GENUINE_SCORE
            and flagged_fraction <= FUSION_GENUINE_FLAGGED_FRACTION):
        return "LIKELY_GENUINE"
    if (score >= FUSION_SUSPICIOUS_SCORE
            or flagged_fraction >= FUSION_SUSPICIOUS_FLAGGED_FRACTION):
        return "SUSPICIOUS"
    return "INCONCLUSIVE"


def fuse(visual, audio, audio_visual, model_validation):
    """Combine the independent modality results into one explained verdict."""

    reasons, caveats = [], []
    modalities = {
        "visual": {"used_in_verdict": False, "status": visual.get("status")},
        "audio": {"used_in_verdict": False, "status": audio.get("status")},
        "audio_visual": {"used_in_verdict": False, "status": audio_visual.get("status")},
    }

    verdict = "INCONCLUSIVE"
    raw = "INCONCLUSIVE"
    capped = False
    headline = None
    strength = "insufficient"

    status = visual.get("status")
    if status != "completed":
        reasons.append(
            visual.get("reason") or _VISUAL_UNAVAILABLE_TEXT.get(status, "No visual evidence.")
        )
    else:
        faces = visual.get("faces_used_for_verdict", 0)
        frames = visual.get("frames_with_score", 0)
        score = visual.get("video_fake_score")
        fraction = visual.get("flagged_fraction") or 0.0
        modalities["visual"]["used_in_verdict"] = True
        headline = {
            "name": "visual_model_fake_score",
            "value": score,
            "unit": "percent",
            "calibrated": False,
            "note": "Uncalibrated output of the Xception face classifier; "
                    "not the probability that the video is fake.",
        }

        if faces < FUSION_MIN_FACES or frames < FUSION_MIN_FRAMES:
            reasons.append(
                f"Only {faces} usable face(s) in {frames} frame(s) were scored; "
                f"at least {FUSION_MIN_FACES} faces in {FUSION_MIN_FRAMES} frames "
                "are needed for a verdict."
            )
        else:
            raw = _raw_verdict(score, fraction)
            verdict = raw
            reasons.append(
                f"The visual model's score for the most suspicious well-observed "
                f"face was {score:.1f}%, and {fraction:.0%} of scored frames were "
                "flagged."
            )
            strength = "low" if faces < 10 else "moderate"

            if not model_validation.get("validated"):
                strength = "low"
                if raw == "LIKELY_MANIPULATED":
                    verdict, capped = "SUSPICIOUS", True
                elif raw == "LIKELY_GENUINE":
                    verdict, capped = "INCONCLUSIVE", True
                if capped:
                    reasons.append(
                        "The verdict was capped because the visual model has no "
                        "recorded held-out evaluation: "
                        f"{model_validation.get('reason')}"
                    )
                caveats.append(
                    "The visual model is UNVALIDATED here: its scores have not "
                    "been measured against labelled data in this project."
                )
            elif (
                (model_validation.get("metrics") or {}).get("accuracy", 0) >= 0.90
                and faces >= 20
            ):
                strength = "high"

    # ---- independent audio finding ----------------------------------------
    detector = audio.get("deepfake_detector") or {}
    if audio.get("status") == "no_audio_track":
        caveats.append("The video has no audio track, so no audio analysis was possible.")
    elif not detector.get("available"):
        caveats.append(
            "Audio authenticity was NOT assessed: no trained audio deepfake "
            "detector is available. Audio was checked for signal quality only."
        )
    quality = audio.get("quality") or {}
    if quality.get("quality_rating") == "poor":
        caveats.append("Audio quality is poor, which limits any audio-based conclusion.")
    for warning in quality.get("warnings", []):
        caveats.append(f"Audio: {warning}")

    # ---- independent audio-visual finding ---------------------------------
    av_status = audio_visual.get("status")
    if av_status == "completed":
        caveats.append(
            "Audio-visual (preliminary, informational): "
            + audio_visual.get("interpretation", "")
        )
    elif av_status == "not_assessable":
        caveats.append(
            "Audio-visual consistency was not assessed: "
            + str(audio_visual.get("reason") or "insufficient data")
        )

    for warning in visual.get("quality_warnings", []) or []:
        caveats.append(f"Visual: {warning}")

    modalities_used = [name for name, info in modalities.items() if info["used_in_verdict"]]

    return {
        "verdict": verdict,
        "verdict_label": VERDICT_LABELS[verdict],
        "verdict_before_validation_cap": raw,
        "capped_by_validation": capped,
        "evidence_strength": strength,
        "headline_score": headline,
        "modalities": modalities,
        "modalities_used": modalities_used,
        "reasons": reasons,
        "caveats": caveats,
        "method": "Rule-based fusion; thresholds are provisional. "
                  "Audio and audio-visual findings never change the verdict.",
        "thresholds": THRESHOLDS,
        "model_validation": model_validation,
    }
