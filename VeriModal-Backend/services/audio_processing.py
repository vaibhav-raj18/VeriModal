import shutil
import subprocess
from pathlib import Path

from config import FFMPEG_TIMEOUT_SECONDS, PROCESSED_FOLDER

TARGET_SAMPLE_RATE = 16000


class NoAudioTrackError(ValueError):
    """Raised when the video has no audio stream."""


def extract_audio(video_path, video_id):
    """Extract the audio track to a mono, 16 kHz, 16-bit PCM WAV file."""

    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")

    if not ffmpeg_path or not ffprobe_path:
        raise RuntimeError(
            "FFmpeg or FFprobe was not found. "
            "Make sure FFmpeg is installed and added to PATH."
        )

    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError("Uploaded video file was not found.")

    audio_folder = PROCESSED_FOLDER / video_id / "audio"
    audio_folder.mkdir(parents=True, exist_ok=True)
    audio_path = audio_folder / "audio.wav"

    try:
        probe_result = subprocess.run(
            [
                ffprobe_path, "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=codec_type",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Inspecting the audio stream timed out.") from error

    if probe_result.returncode != 0:
        raise RuntimeError("Unable to inspect the video's audio stream.")

    if not probe_result.stdout.strip():
        raise NoAudioTrackError("This video does not contain an audio track.")

    try:
        result = subprocess.run(
            [
                ffmpeg_path, "-y", "-i", str(video_path),
                "-vn", "-ac", "1", "-ar", str(TARGET_SAMPLE_RATE),
                "-c:a", "pcm_s16le", str(audio_path),
            ],
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Audio extraction timed out.") from error

    if result.returncode != 0:
        raise RuntimeError("Audio extraction failed: " + result.stderr[-1000:])

    return {
        "video_id": video_id,
        "audio_file": audio_path.name,
        "audio_path": str(audio_path),
        "sample_rate": TARGET_SAMPLE_RATE,
        "channels": 1,
        "format": "WAV",
    }
