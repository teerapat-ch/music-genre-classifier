from pathlib import Path

import yt_dlp
from yt_dlp.utils import download_range_func

from .config import DURATION

MAX_MINUTES = 15   # กันวิดีโอยาวเกิน (เช่น มิกซ์เป็นชั่วโมง)


def download_youtube_audio(url: str, out_dir: str) -> tuple[str, str]:
    base_opts = {"quiet": True, "noplaylist": True}

    with yt_dlp.YoutubeDL(base_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    if info.get("is_live"):
        raise ValueError("ไม่รองรับไลฟ์สด")
    duration = info.get("duration") or 0
    if duration > MAX_MINUTES * 60:
        raise ValueError(f"วิดีโอยาวเกิน {MAX_MINUTES} นาที")

    start = max(0, (duration - DURATION) // 2)
    opts = {
        **base_opts,
        "format": "bestaudio/best",
        "outtmpl": str(Path(out_dir) / "audio.%(ext)s"),
        "download_ranges": download_range_func(None, [(start, start + DURATION)]),
        "force_keyframes_at_cuts": True,
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])

    return str(Path(out_dir) / "audio.wav"), info.get("title", "")