
from pathlib import Path

import numpy as np

from config import PROCESSED_FOLDER


def extract_audio_features(video_id):
    """
    Extract basic acoustic features from an extracted WAV file.
    """

    try:
        import librosa
    except ImportError as error:
        raise RuntimeError(
            "librosa is required for acoustic feature extraction. "
            "Install it with: pip install librosa"
        ) from error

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
        raise ValueError("The extracted audio file is empty.")

    duration = len(signal) / sample_rate

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=13
    )

    rms = librosa.feature.rms(y=signal)

    zero_crossing_rate = librosa.feature.zero_crossing_rate(
        y=signal
    )

    spectral_centroid = librosa.feature.spectral_centroid(
        y=signal,
        sr=sample_rate
    )

    spectral_bandwidth = librosa.feature.spectral_bandwidth(
        y=signal,
        sr=sample_rate
    )

    spectral_rolloff = librosa.feature.spectral_rolloff(
        y=signal,
        sr=sample_rate
    )

    return {
        "video_id": video_id,
        "audio_duration_seconds": round(duration, 2),
        "sample_rate": sample_rate,
        "total_samples": len(signal),
        "features": {
            "mfcc_mean": np.round(
                np.mean(mfcc, axis=1), 4
            ).tolist(),

            "mfcc_std": np.round(
                np.std(mfcc, axis=1), 4
            ).tolist(),

            "rms_energy_mean": round(
                float(np.mean(rms)), 4
            ),

            "zero_crossing_rate_mean": round(
                float(np.mean(zero_crossing_rate)), 4
            ),

            "spectral_centroid_mean": round(
                float(np.mean(spectral_centroid)), 2
            ),

            "spectral_bandwidth_mean": round(
                float(np.mean(spectral_bandwidth)), 2
            ),

            "spectral_rolloff_mean": round(
                float(np.mean(spectral_rolloff)), 2
            )
        }
    }
