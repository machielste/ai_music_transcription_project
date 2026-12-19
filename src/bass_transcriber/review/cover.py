"""A cover video given as a link, such as a YouTube video, downloaded for one Astra pass.

yt-dlp chooses the stream: the highest frame rate at up to 1080p, H.264 with AAC where
it exists, merged by FFmpeg into one file. YouTube needs a JavaScript runtime for that;
Deno or Node.js on the PATH will do. YouTube changes often, so a download that used to
work may need a newer yt-dlp: ``uv lock --upgrade-package yt-dlp`` and ``uv sync``.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from bass_transcriber.review.jobs import Cancelled

MAX_MINUTES = 30  # A song's cover; a longer video is more likely the wrong link.
_LINK = re.compile(r"https?://\S+")
_FORMATS = {
    "format": "bv*+ba/b",
    "format_sort": ["res:1080", "fps", "vcodec:h264", "acodec:aac"],
    "merge_output_format": "mp4",
    "noplaylist": True,
    "quiet": True,
    "no_warnings": True,
    "noprogress": True,
    "js_runtimes": {"deno": {"path": None}, "node": {"path": None}},
}


def is_link(text: str) -> bool:
    return bool(_LINK.fullmatch(text.strip()))


def check(url: str) -> str:
    """The video's title, after making sure that it can be downloaded. Downloads nothing."""
    import yt_dlp  # type: ignore[import-untyped]  # Only passes with a link need it.

    try:
        with yt_dlp.YoutubeDL(_FORMATS) as downloader:
            return _checked(downloader.extract_info(url, download=False))
    except yt_dlp.utils.DownloadError as error:
        raise ValueError(_failure(error)) from None


def download(url: str, folder: Path, progress: Callable[[str], None],
             stopping: Callable[[], bool] = lambda: False) -> Path:
    """Download the video into ``folder`` as ``cover.<ext>``. Nothing is left on failure."""
    import yt_dlp

    reported, checked = -1, 0.0

    def hook(state: dict[str, Any]) -> None:
        nonlocal reported, checked
        if time.monotonic() - checked > 0.5:
            checked = time.monotonic()
            if stopping():
                raise yt_dlp.utils.DownloadCancelled()
        total = state.get("total_bytes") or state.get("total_bytes_estimate")
        if state.get("status") == "downloading" and total:
            percent = int(100 * state.get("downloaded_bytes", 0) / total) // 10 * 10
            if percent != reported:
                reported = percent
                progress(f"Downloading the cover video ({percent}%)")

    options = {**_FORMATS, "outtmpl": str(folder / "cover.%(ext)s"), "progress_hooks": [hook]}
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(url, download=False)
            progress(f"Downloading the cover video: {_checked(info)}")
            downloader.process_ie_result(info, download=True)
    except yt_dlp.utils.DownloadCancelled:
        _remove(folder)
        raise Cancelled() from None
    except yt_dlp.utils.DownloadError as error:
        _remove(folder)
        raise ValueError(_failure(error)) from None
    except BaseException:
        _remove(folder)
        raise
    videos = [path for path in folder.glob("cover.*") if path.suffix not in (".part", ".ytdl")]
    if len(videos) != 1:
        _remove(folder)
        raise ValueError("the cover video could not be downloaded as one file")
    return videos[0]


def _checked(info: dict[str, Any] | None) -> str:
    if not info or info.get("_type") == "playlist" or "entries" in info:
        raise ValueError("give a link to one video, not a playlist or channel")
    if info.get("is_live"):
        raise ValueError("a live stream cannot be used as a cover video")
    if (info.get("duration") or 0) > MAX_MINUTES * 60:
        raise ValueError(f"the cover video is longer than {MAX_MINUTES} minutes")
    return str(info.get("title") or "untitled")


def _failure(error: Exception) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", str(error)).removeprefix("ERROR: ").strip()
    return f"the cover video could not be downloaded: {text}"


def _remove(folder: Path) -> None:
    """Delete a download's partial or finished files."""
    for path in folder.glob("cover.*"):
        path.unlink(missing_ok=True)
