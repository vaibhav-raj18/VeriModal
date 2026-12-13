"""Audio deepfake detector interface.

No trained audio deepfake classifier ships with VeriModal. RMS, peak level,
silence and spectral statistics are quality measurements, not detectors, so
this module reports the detector as UNAVAILABLE and never fabricates a score.

To add a real detector later, implement :class:`AudioDeepfakeDetector` and
call :func:`register_audio_detector`. The pipeline, fusion stage and UI read
the status from here and will pick it up automatically.
"""

from abc import ABC, abstractmethod

_UNAVAILABLE_REASON = (
    "No trained audio deepfake classifier is bundled with this project. "
    "Audio is analysed for signal quality only, which cannot show whether "
    "speech is synthetic."
)


class AudioDeepfakeDetector(ABC):
    name = "unnamed-detector"

    @abstractmethod
    def is_available(self):
        """True when the detector (weights, dependencies) can run."""

    @abstractmethod
    def predict(self, wav_path):
        """Return ``{"fake_probability": float 0-1, ...}`` for a 16 kHz mono WAV."""


_registered = None


def register_audio_detector(detector):
    global _registered
    if detector is not None and not isinstance(detector, AudioDeepfakeDetector):
        raise TypeError("detector must subclass AudioDeepfakeDetector")
    _registered = detector


def run_audio_detector(wav_path):
    """Run the registered detector, or return an honest 'unavailable' result."""
    if _registered is None or not _registered.is_available():
        return {
            "available": False,
            "name": None,
            "fake_probability": None,
            "reason": _UNAVAILABLE_REASON,
        }

    try:
        output = _registered.predict(wav_path)
        return {
            "available": True,
            "name": _registered.name,
            "fake_probability": float(output["fake_probability"]),
            "details": {k: v for k, v in output.items() if k != "fake_probability"},
            "reason": None,
        }
    except Exception as error:  # a broken plug-in must not break the analysis
        return {
            "available": False,
            "name": _registered.name,
            "fake_probability": None,
            "reason": f"Detector failed: {type(error).__name__}: {error}",
        }


def audio_detector_status():
    available = _registered is not None and _registered.is_available()
    return {
        "available": available,
        "name": _registered.name if available else None,
        "reason": None if available else _UNAVAILABLE_REASON,
    }
