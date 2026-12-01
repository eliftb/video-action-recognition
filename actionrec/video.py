"""Video I/O: read frames, pick clip indices, fetch videos from URLs."""

import shutil
import subprocess
import urllib.request
from pathlib import Path

import cv2
import numpy as np


def read_video(path) -> tuple[np.ndarray, float]:
    """Decode a whole video into a uint8 RGB array of shape (T, H, W, 3).

    Returns the frames and the video's FPS. Demo clips are a few seconds long,
    so keeping everything in memory is simpler than streaming.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"No frames decoded from {path}")
    return np.stack(frames), fps


def clip_indices(total_frames: int, num_frames: int, sampling_rate: int) -> np.ndarray:
    """Indices of one clip of `num_frames` frames spaced `sampling_rate` apart,
    centred in the video.

    If the video is shorter than the clip span, the frames are spread evenly
    over the whole video instead (some may repeat).
    """
    span = num_frames * sampling_rate
    if total_frames >= span:
        start = (total_frames - span) // 2
        return start + np.arange(num_frames) * sampling_rate
    return np.linspace(0, total_frames - 1, num_frames).round().astype(int)


def fetch_video(url: str, dest_dir: Path) -> Path:
    """Download a video from a direct link, or from YouTube if yt-dlp is installed."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if "youtube.com" in url or "youtu.be" in url:
        if shutil.which("yt-dlp") is None:
            raise RuntimeError("YouTube links need yt-dlp: pip install yt-dlp")
        out = dest_dir / "youtube_%(id)s.%(ext)s"
        # A short low-res mp4 is enough for recognition and fast to download.
        # Prefer H.264 (avc1): YouTube often serves AV1, which OpenCV's
        # bundled FFmpeg usually cannot decode (it opens but yields no frames).
        fmt = ("bv[vcodec^=avc1][height<=480]/b[vcodec^=avc1][height<=480]/"
               "mp4[height<=480]/best[height<=480]")
        result = subprocess.run(
            ["yt-dlp", "-f", fmt, "--download-sections", "*0-15", "--force-overwrites",
             "-o", str(out), "--print", "after_move:filepath", url],
            check=True, capture_output=True, text=True,
        )
        lines = [ln for ln in result.stdout.splitlines() if ln.strip()]
        path = Path(lines[-1]) if lines and Path(lines[-1]).exists() else \
            max(dest_dir.glob("youtube_*"), key=lambda p: p.stat().st_mtime)
        return ensure_decodable(path)
    target = dest_dir / Path(url.split("?")[0]).name
    if not target.exists():
        urllib.request.urlretrieve(url, target)
    return ensure_decodable(target)


def _decodable(path: Path) -> bool:
    cap = cv2.VideoCapture(str(path))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    return bool(ok)


def ensure_decodable(path) -> Path:
    """Return a video OpenCV can read, re-encoding it to H.264 with ffmpeg if needed."""
    path = Path(path)
    if _decodable(path):
        return path
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(f"OpenCV cannot decode {path.name} and ffmpeg is not installed")
    fixed = path.with_name(path.stem + "_h264.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-an",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
                    str(fixed)], check=True, capture_output=True, text=True)
    if not _decodable(fixed):
        raise RuntimeError(f"Could not convert {path.name} to a readable video")
    path.unlink()
    return fixed
