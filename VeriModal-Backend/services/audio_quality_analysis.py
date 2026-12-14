"""Audio signal-quality analysis (numpy/scipy only).

IMPORTANT: these are signal-quality measurements. They say whether the audio
is usable and flag abnormal recording conditions. They are NOT evidence that
the audio is synthetic or genuine; no trained audio deepfake detector is
bundled (see ``audio_detector.py``).

The frame-based energy measures replicate ``librosa.feature.rms`` (2048
window, 512 hop, centred) so results stay comparable with earlier runs.
"""

import numpy as np

from config import PROCESSED_FOLDER

FRAME_LENGTH = 2048
HOP_LENGTH = 512


def load_wav_mono(path):
    """Load a PCM WAV file as float32 in [-1, 1] and return (signal, rate)."""
    from scipy.io import wavfile

    rate, data = wavfile.read(str(path))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / float(np.iinfo(data.dtype).max + 1)
    else:
        data = data.astype(np.float32)
    return data, int(rate)


def frame_rms(signal, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH):
    """Centred frame RMS, matching ``librosa.feature.rms`` defaults."""
    pad = frame_length // 2
    padded = np.pad(signal, (pad, pad), mode="reflect" if len(signal) > pad else "constant")
    if len(padded) < frame_length:
        padded = np.pad(padded, (0, frame_length - len(padded)))
    count = 1 + (len(padded) - frame_length) // hop_length
    shape = (count, frame_length)
    strides = (padded.strides[0] * hop_length, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)
    return np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))


def effective_bandwidth_hz(signal, rate, energy_fraction=0.999):
    """Frequency below which ``energy_fraction`` of the spectral power lies."""
    from scipy.signal import welch

    if len(signal) < 256:
        return None
    freqs, power = welch(signal, fs=rate, nperseg=min(2048, len(signal)))
    total = power.sum()
    if total <= 0:
        return None
    cumulative = np.cumsum(power) / total
    return float(freqs[int(np.searchsorted(cumulative, energy_fraction))])


def analyze_signal(signal, rate):
    """Quality metrics and warnings for a mono float signal."""
    duration = len(signal) / rate
    rms_frames = frame_rms(signal)

    quiet_percentage = float(np.mean(rms_frames < 0.01) * 100)
    clipping_percentage = float(np.mean(np.abs(signal) >= 0.99) * 100)
    peak = float(np.max(np.abs(signal)))
    rms_mean = float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))
    dc_offset = float(np.mean(signal))

    # Non-silent frames: within 30 dB of the loudest frame (like top_db=30).
    max_rms = float(rms_frames.max())
    if max_rms > 0:
        db = 20 * np.log10(np.maximum(rms_frames, 1e-10) / max_rms)
        non_silent = db > -30
    else:
        non_silent = np.zeros_like(rms_frames, dtype=bool)
    non_silent_duration = float(np.mean(non_silent) * duration)
    silence_percentage = float((1 - np.mean(non_silent)) * 100)

    # Noise floor / dynamic range from the 10th and 95th percentile frames.
    noise_floor_db = float(20 * np.log10(max(np.percentile(rms_frames, 10), 1e-10)))
    loud_db = float(20 * np.log10(max(np.percentile(rms_frames, 95), 1e-10)))
    dynamic_range_db = loud_db - noise_floor_db

    # Informational only: no threshold on this value reliably separates normal
    # speech from band-limited recordings, so it never raises a warning.
    bandwidth = effective_bandwidth_hz(signal, rate, 0.999)

    warnings, notes = [], []
    if peak < 1e-4:
        warnings.append("Audio track is digital silence.")
    if quiet_percentage > 50:
        warnings.append("High proportion of low-volume audio.")
    if clipping_percentage > 0.5:
        warnings.append("Possible audio clipping detected.")
    if silence_percentage > 70:
        warnings.append("High proportion of silence detected.")
    if rms_mean < 0.005 and peak >= 1e-4:
        warnings.append("Audio signal is extremely quiet.")
    if abs(dc_offset) > 0.02:
        warnings.append("Noticeable DC offset in the signal.")
    if peak < 1e-4 or silence_percentage > 90 or rms_mean < 0.002:
        rating = "poor"
    elif warnings:
        rating = "fair"
    else:
        rating = "good"

    return {
        "audio_duration_seconds": round(duration, 2),
        "sample_rate": rate,
        "quality_metrics": {
            "average_rms_energy": round(rms_mean, 6),
            "peak_amplitude": round(peak, 4),
            "quiet_audio_percentage": round(quiet_percentage, 2),
            "silence_percentage": round(silence_percentage, 2),
            "clipping_percentage": round(clipping_percentage, 4),
            "non_silent_duration_seconds": round(non_silent_duration, 2),
            "dc_offset": round(dc_offset, 5),
            "noise_floor_db": round(noise_floor_db, 1),
            "dynamic_range_db": round(dynamic_range_db, 1),
            "effective_bandwidth_hz": None if bandwidth is None else round(bandwidth),
        },
        "quality_rating": rating,
        "warnings": warnings,
        "notes": notes,
    }


def analyze_audio_quality(video_id):
    audio_path = PROCESSED_FOLDER / video_id / "audio" / "audio.wav"

    if not audio_path.exists():
        raise FileNotFoundError("Audio file not found. Extract audio first.")

    signal, rate = load_wav_mono(audio_path)
    if len(signal) == 0:
        raise ValueError("The audio file is empty.")

    result = analyze_signal(signal, rate)
    result["video_id"] = video_id
    return result
