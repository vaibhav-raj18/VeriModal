
import numpy as np
import librosa

from config import PROCESSED_FOLDER


def analyze_audio_quality(video_id):
    """
    Analyze basic audio quality characteristics.
    """

    audio_path = (
        PROCESSED_FOLDER
        / video_id
        / "audio"
        / "audio.wav"
    )

    if not audio_path.exists():
        raise FileNotFoundError(
            "Audio file not found. Extract audio first."
        )

    signal, sample_rate = librosa.load(
        str(audio_path),
        sr=None,
        mono=True
    )

    if len(signal) == 0:
        raise ValueError("The audio file is empty.")

    duration = len(signal) / sample_rate

    # Calculate RMS energy for each audio frame.
    rms = librosa.feature.rms(y=signal)[0]

    # Detect quiet sections.
    quiet_threshold = 0.01
    quiet_frames = rms < quiet_threshold

    quiet_percentage = (
        np.mean(quiet_frames) * 100
    )

    # Detect clipping.
    clipping_threshold = 0.99
    clipped_samples = np.abs(signal) >= clipping_threshold

    clipping_percentage = (
        np.mean(clipped_samples) * 100
    )

    # Calculate overall signal level.
    peak_amplitude = float(np.max(np.abs(signal)))

    rms_mean = float(np.sqrt(np.mean(signal ** 2)))

    # Detect silence using Librosa.
    non_silent_intervals = librosa.effects.split(
        signal,
        top_db=30
    )

    non_silent_duration = sum(
        end - start
        for start, end in non_silent_intervals
    ) / sample_rate

    silence_duration = max(
        0,
        duration - non_silent_duration
    )

    silence_percentage = (
        silence_duration / duration
    ) * 100

    # Basic quality observations.
    warnings = []

    if quiet_percentage > 50:
        warnings.append("High proportion of low-volume audio.")

    if clipping_percentage > 0.5:
        warnings.append("Possible audio clipping detected.")

    if silence_percentage > 70:
        warnings.append("High proportion of silence detected.")

    if rms_mean < 0.005:
        warnings.append("Audio signal is extremely quiet.")

    return {
        "video_id": video_id,
        "audio_duration_seconds": round(duration, 2),
        "sample_rate": sample_rate,
        "quality_metrics": {
            "average_rms_energy": round(rms_mean, 6),
            "peak_amplitude": round(peak_amplitude, 4),
            "quiet_audio_percentage": round(
                float(quiet_percentage), 2
            ),
            "silence_percentage": round(
                float(silence_percentage), 2
            ),
            "clipping_percentage": round(
                float(clipping_percentage), 4
            ),
            "non_silent_duration_seconds": round(
                non_silent_duration, 2
            )
        },
        "warnings": warnings
    }
