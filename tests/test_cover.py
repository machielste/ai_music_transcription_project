"""A cover video given as a link, with yt-dlp replaced: no test reaches the network."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_native_review import project  # noqa: F401

from bass_transcriber.review import __main__ as review_main
from bass_transcriber.review import cover, whole_song
from bass_transcriber.review.jobs import Cancelled
from bass_transcriber.review.native_session import NativeSession
from bass_transcriber.review.session import load_session, open_session

LINK = "https://www.youtube.com/watch?v=cover123"


class Downloader:
    """Stands in for ``yt_dlp``: answers ``info`` and writes ``files`` for a download."""

    def __init__(self, info: dict[str, Any] | None = None, files: tuple[str, ...] = ("cover.mp4",),
                 fail: str = "", stop_after: int = 0) -> None:
        self.info = info or {"title": "Stay (bass cover)", "duration": 230}
        self.files, self.fail, self.stop_after = files, fail, stop_after
        self.options: list[dict[str, Any]] = []
        self.utils = SimpleNamespace(**{name: type(name, (Exception,), {})
                                        for name in ("DownloadError", "DownloadCancelled")})
        outer = self

        class YoutubeDL:
            def __init__(self, options: dict[str, Any]) -> None:
                self.options = options
                outer.options.append(options)

            def __enter__(self) -> YoutubeDL:
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def extract_info(self, url: str, download: bool = False) -> dict[str, Any]:
                if outer.fail:
                    raise outer.utils.DownloadError(f"ERROR: \x1b[0;31m{outer.fail}\x1b[0m")
                return outer.info

            def process_ie_result(self, info: dict[str, Any], download: bool = True) -> None:
                folder = Path(self.options["outtmpl"]).parent
                (folder / "cover.f137.mp4.part").write_bytes(b"half")
                for step in range(1, 11):
                    if outer.stop_after and step > outer.stop_after:
                        time.sleep(0.6)  # Long enough for the download to ask whether to stop.
                    for hook in self.options["progress_hooks"]:
                        hook({"status": "downloading", "downloaded_bytes": step * 10,
                              "total_bytes": 100})
                (folder / "cover.f137.mp4.part").unlink()
                for name in outer.files:
                    (folder / name).write_bytes(b"frames")

        self.YoutubeDL = YoutubeDL


@pytest.fixture
def downloader(monkeypatch: pytest.MonkeyPatch) -> Downloader:
    fake = Downloader()
    monkeypatch.setitem(sys.modules, "yt_dlp", fake)
    return fake


def native(song: Path) -> NativeSession:
    session = open_session(song)
    assert isinstance(session, NativeSession)
    return session


def test_links_and_files_are_told_apart() -> None:
    assert cover.is_link(LINK) and cover.is_link(" http://example.com/v.mp4 ")
    assert not cover.is_link("C:\\Videos\\cover.mp4") and not cover.is_link("youtube.com/x")
    assert whole_song.video_argument(f" {LINK} ") == LINK
    assert whole_song.video_argument(' "C:\\Videos\\cover.mp4" ') == Path("C:\\Videos\\cover.mp4")
    assert whole_song.video_argument("") is None and whole_song.video_argument(None) is None


def test_a_download_asks_for_high_frame_rates_and_leaves_one_file(
    downloader: Downloader, tmp_path: Path,
) -> None:
    messages: list[str] = []
    video = cover.download(LINK, tmp_path, messages.append)
    assert video == tmp_path / "cover.mp4" and sorted(p.name for p in tmp_path.iterdir()) == [
        "cover.mp4"]
    options = downloader.options[0]
    assert options["format_sort"][:2] == ["res:1080", "fps"]  # Frame rate right after size.
    assert options["merge_output_format"] == "mp4" and options["noplaylist"]
    assert "node" in options["js_runtimes"] and "deno" in options["js_runtimes"]
    assert messages[0] == "Downloading the cover video: Stay (bass cover)"
    assert messages[-1] == "Downloading the cover video (100%)" and len(messages) == 11


@pytest.mark.parametrize(("info", "fail", "reason"), [
    ({"_type": "playlist", "entries": []}, "", "one video"),
    ({"title": "Live", "is_live": True}, "", "live stream"),
    ({"title": "Concert", "duration": 2 * 60 * 60}, "", "longer than 30 minutes"),
    (None, "[youtube] cover123: Video unavailable", "could not be downloaded: \\[youtube\\]"),
])
def test_a_link_that_cannot_be_a_cover_is_refused_and_leaves_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, info: dict[str, Any] | None, fail: str,
    reason: str,
) -> None:
    monkeypatch.setitem(sys.modules, "yt_dlp", Downloader(info, fail=fail))
    with pytest.raises(ValueError, match=reason):
        cover.check(LINK)
    with pytest.raises(ValueError, match=reason):
        cover.download(LINK, tmp_path, lambda message: None)
    assert not any(tmp_path.iterdir())


def test_a_download_stops_when_asked_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setitem(sys.modules, "yt_dlp", Downloader(stop_after=3))
    stop = {"now": False}
    messages: list[str] = []

    def report(message: str) -> None:
        messages.append(message)
        stop["now"] = message.endswith("(30%)")

    with pytest.raises(Cancelled):
        cover.download(LINK, tmp_path, report, lambda: stop["now"])
    assert not any(tmp_path.iterdir()) and "Downloading the cover video (100%)" not in messages


def test_astra_gets_a_linked_video_in_its_folder_and_it_is_deleted_after(
    project: Path, downloader: Downloader,  # noqa: F811
) -> None:
    session = native(project)

    def fake(folder: Path, instructions: str, progress: Any) -> dict[str, Any]:
        assert (folder / "cover.mp4").read_bytes() == b"frames"
        assert "cover.mp4 is a video of someone playing this part" in instructions
        assert "- cover.mp4 in this folder: a cover" in (folder / "prompt.txt").read_text(
            encoding="utf-8")
        return {"summary": "Nothing to do"}

    messages: list[str] = []
    assert whole_song.overhaul(session, 1, agent="astra", runner=fake, video=LINK,
                               progress=messages.append)["state"] == "no_changes"
    assert "Downloading the cover video: Stay (bass cover)" in messages
    folder = next((session.root / "jobs").iterdir())
    assert not list(folder.glob("cover.*"))


def test_a_failed_download_fails_the_pass_before_astra_starts(
    project: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    monkeypatch.setitem(sys.modules, "yt_dlp", Downloader(fail="Private video"))
    session = native(project)
    with pytest.raises(ValueError, match="Private video"):
        whole_song.overhaul(session, 1, agent="astra", video=LINK,
                            runner=lambda *_: pytest.fail("Astra must not start"))
    assert load_session(session.root).status()["versions"][-1]["number"] == 1


def test_a_prepared_folder_passes_a_link_on(project: Path) -> None:  # noqa: F811
    folder = whole_song.prepare(native(project), 1, video=LINK)
    assert f"- {LINK}: a cover video online" in (folder / "prompt.txt").read_text(encoding="utf-8")
    assert not list(folder.glob("cover.*"))


def test_a_new_transcription_checks_its_link_before_transcribing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording = tmp_path / "Take.mp3"
    recording.write_bytes(b"not decoded here")
    monkeypatch.setitem(sys.modules, "yt_dlp", Downloader(fail="Video unavailable"))
    monkeypatch.setattr("bass_transcriber.pipeline.process_song",
                        lambda *_, **__: pytest.fail("must not transcribe"))
    code = review_main.main(["transcribe", str(recording), "--output-root", str(tmp_path / "out"),
                             "--overhaul", "astra", "--video", LINK])
    answer = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert code != 0 and "Video unavailable" in answer["error"]
    code = review_main.main(["transcribe", str(recording), "--output-root", str(tmp_path / "out"),
                             "--overhaul", "claude", "--video", LINK])
    assert code != 0 and "only Astra" in json.loads(capsys.readouterr().out)["error"]
