"""Astra (GPT-6.3 through the Codex CLI) as a whole-song runner, and transcribing a new song.

Codex itself is never called: a small script stands in for it, writing a session
file the way Codex does, so that the runner's watch, checks and clean-up are real.
"""

from __future__ import annotations

import base64
import io
import json
import sys
import wave
from pathlib import Path
from typing import Any

import pytest
from test_native_review import (  # noqa: F401
    BEATS,
    EADG,
    RIFF,
    _cli,
    _private_guidance,
    project,
)

from bass_transcriber.export.basstab import read_recording, write_basstab
from bass_transcriber.native_score import NativeScore
from bass_transcriber.review import __main__ as review_main
from bass_transcriber.review import astra, whole_song
from bass_transcriber.review.jobs import Cancelled
from bass_transcriber.review.native_session import NativeSession
from bass_transcriber.review.session import load_session, open_session
from bass_transcriber.tab import FINGERING_PROFILES, TUNINGS


def native(song: Path) -> NativeSession:
    session = open_session(song)
    assert isinstance(session, NativeSession)
    return session


def clip_url(seconds: float = 0.5, rate: int = 8000) -> str:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes(b"\0\0" * int(seconds * rate))
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode()


# The pass itself, with Astra replaced


def test_astra_works_on_files_and_its_score_becomes_the_next_version(project: Path) -> None:  # noqa: F811
    (project.parent / "Stay.bass.stem.wav").write_bytes(b"the stem")
    session = native(project)
    seen: dict[str, Any] = {}

    def fake(folder: Path, instructions: str, progress: Any) -> dict[str, Any]:
        seen.update(instructions=instructions, files=sorted(p.name for p in folder.iterdir()),
                    prompt=(folder / "prompt.txt").read_text(encoding="utf-8"),
                    stem=(folder / "bass.wav").read_bytes())
        progress("I hear a muted note at 0:02.")
        score = folder / "score.txt"
        score.write_text(score.read_text(encoding="utf-8").replace("2@A:4/1#n3", "2@A:4/1[SX]#n3"),
                         encoding="utf-8")
        (folder / "work" / "listen").mkdir(parents=True)
        (folder / "work" / "listen" / "clip-left.wav").write_bytes(b"RIFF")  # A stopped listen().
        (folder / "work" / "cache.npy").write_bytes(b"0" * 10)
        (folder / "work" / "measure.py").write_text("print(1)", encoding="utf-8")
        (folder / "runner.json").write_text(json.dumps(
            {"runner": "Codex", "model": "gpt-6.3-astra", "codex_session": "abc",
             "usage": {"duration_ms": 420000, "audio_clips": 3}}), encoding="utf-8")
        return {"summary": "A slapped ghost", "media": "mix.flac and bass.wav, heard",
                "report": [{"where": "bar 1", "what": "Slapped ghost"}],
                "uncertain": [{"time": "0:01-0:02.5", "note": "Busy"},
                              {"time": "0:03 and 0:04", "note": "Twice"}]}

    messages: list[str] = []
    result = whole_song.overhaul(session, 1, "Mind the slaps", agent="astra", runner=fake,
                                 progress=messages.append)
    assert result["state"] == "done" and result["version"] == 2
    assert result["uncertain"] == [{"time": 1.0, "note": "(0:01 to 0:02.5) Busy"},
                                   {"time": 3.0, "note": "Twice"}, {"time": 4.0, "note": "Twice"}]
    assert "I hear a muted note at 0:02." in messages
    assert {"mix.flac", "bass.wav", "score.txt", "reference.txt", "beats.txt", "prompt.txt",
            "listen.js"} <= set(seen["files"])
    assert "await listen('bass', '1:32.5', 6" in seen["instructions"]
    assert "sandbox_permissions" in seen["instructions"]
    assert seen["stem"] == b"the stem"
    assert "- bass.wav in this folder: the bass" in seen["prompt"]
    assert "> Mind the slaps" in seen["prompt"] and "made by MuScriptor" in seen["prompt"]
    assert sys.executable in seen["instructions"]
    assert "both mix.flac and bass.wav" in seen["instructions"]
    assert "under about ten minutes of audio" in seen["instructions"]
    assert 'optional "feedback" string' in seen["instructions"]

    folder = next((session.root / "jobs").iterdir())
    assert not any(folder.rglob("*.flac")) and not any(folder.rglob("*.wav"))
    assert not (folder / "work" / "cache.npy").exists()
    assert (folder / "work" / "measure.py").is_file() and (folder / "task.txt").is_file()
    assert (project.parent / "Stay.bass.stem.wav").read_bytes() == b"the stem"

    version = load_session(session.root).status()["versions"][1]
    assert (version["runner"], version["model"], version["codex_session"]) == (
        "Codex", "gpt-6.3-astra", "abc")
    assert version["usage"]["duration_ms"] == 420000
    assert [i["kind"] for i in version["inputs"] if i["sent"]] == ["score", "mix", "stem"]


def test_astra_without_a_stem_hears_only_the_recording(project: Path) -> None:  # noqa: F811
    session = native(project)

    def fake(folder: Path, instructions: str, progress: Any) -> dict[str, Any]:
        assert not (folder / "bass.wav").exists()
        assert "excerpts from mix.flac." in instructions
        assert "listen('mix'" in instructions and "listen('bass'" not in instructions
        assert "bass.wav" not in (folder / "prompt.txt").read_text(encoding="utf-8")
        return {"summary": "Nothing to do"}

    assert whole_song.overhaul(session, 1, agent="astra", runner=fake)["state"] == "no_changes"


def test_a_bar_astra_wrote_wrongly_stays_and_the_rest_is_published(project: Path) -> None:  # noqa: F811
    session = native(project)

    def fake(folder: Path, instructions: str, progress: Any) -> dict[str, Any]:
        assert "also when you empty one" in (folder / "prompt.txt").read_text(encoding="utf-8")
        score = folder / "score.txt"
        lines = score.read_text(encoding="utf-8").replace(
            "2@A:4/1#n3", "2@A:4/1[SX]#n3").splitlines()
        last = max(i for i, text in enumerate(lines) if not text.endswith("| -"))
        assert "#n3" not in lines[last]
        lines[last] = lines[last].partition("|")[0] + "|"  # Emptied, but without the "-".
        score.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"summary": "A slapped ghost, and the last bar emptied"}

    result = whole_song.overhaul(session, 1, agent="astra", runner=fake)
    assert result["state"] == "done" and result["version"] == 2
    assert result["kinds"] == {"technique": 1}
    assert len(result["rejected_lines"]) == 1
    assert result["rejected_lines"][0].endswith('write "-" for an empty bar')
    assert len(session.version_score(2).notes) == len(session.version_score(1).notes)


def test_astra_can_look_at_a_cover_video_and_only_astra(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],  # noqa: F811
) -> None:
    session = native(project)
    video = tmp_path / "My Cover.MP4"
    video.write_bytes(b"frames")

    def fake(folder: Path, instructions: str, progress: Any) -> dict[str, Any]:
        assert (folder / "cover.mp4").read_bytes() == b"frames"
        assert "cover.mp4 is a video of someone playing this part" in instructions
        assert "- cover.mp4 in this folder: a cover" in (folder / "prompt.txt").read_text(
            encoding="utf-8")
        return {"summary": "Nothing to do"}

    assert whole_song.overhaul(session, 1, agent="astra", runner=fake, video=video)[
        "state"] == "no_changes"
    folder = next((session.root / "jobs").iterdir())
    assert not (folder / "cover.mp4").exists() and video.read_bytes() == b"frames"
    assert "cover" not in astra.task("python", True)
    assert [i["kind"] for i in astra.astra_inputs(True, video=True) if i["sent"]] == [
        "score", "mix", "stem", "video"]
    with pytest.raises(ValueError, match="only Astra"):
        whole_song.overhaul(session, 1, agent="claude", video=video)
    with pytest.raises(ValueError, match="does not exist"):
        whole_song.overhaul(session, 1, agent="astra", video=tmp_path / "gone.mp4")
    assert [a["watches"] for a in whole_song.agents_of(None)] == [True, False]
    code = review_main.main(["overhaul", "run", str(project), "--version", "1",
                             "--agent", "claude", "--video", str(video)])
    assert code != 0 and "only Astra" in json.loads(capsys.readouterr().out)["error"]


def test_a_failed_astra_pass_changes_nothing_and_cleans_up(project: Path) -> None:  # noqa: F811
    session = native(project)

    def broken(folder: Path, instructions: str, progress: Any) -> dict[str, Any]:
        raise RuntimeError("No audio reached Astra, so nothing was published.")

    with pytest.raises(RuntimeError, match="No audio"):
        whole_song.overhaul(session, 1, agent="astra", runner=broken)
    assert session.version_numbers() == [1] and session.job()["state"] == "failed"
    assert not any((session.root / "jobs").rglob("*.flac"))
    with pytest.raises(ValueError, match="unknown agent"):
        whole_song.overhaul(session, 1, agent="gemini")


def test_media_copies_go_when_staging_fails(
    project: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    (project.parent / "Stay.bass.stem.wav").write_bytes(b"the stem")
    session = native(project)

    def fail(folder: Path) -> None:
        assert (folder / "mix.flac").is_file() and (folder / "bass.wav").is_file()
        raise OSError("disk full")

    monkeypatch.setattr(astra, "stage_listener", fail)
    with pytest.raises(OSError, match="disk full"):
        whole_song.overhaul(session, 1, agent="astra", runner=lambda *args: {})
    assert session.job()["state"] == "failed" and session.version_numbers() == [1]
    assert not any((session.root / "jobs").rglob("*.flac"))
    assert not any((session.root / "jobs").rglob("*.wav"))
    assert (project.parent / "Stay.bass.stem.wav").read_bytes() == b"the stem"


def test_the_staged_helper_is_the_packaged_one_and_plain_ascii(tmp_path: Path) -> None:
    astra.stage_listener(tmp_path)
    helper = (tmp_path / "listen.js").read_bytes()
    assert helper == Path(astra.__file__).with_name("listen.js").read_bytes()
    assert helper.isascii()  # Windows PowerShell reads a file without a BOM as ANSI.
    assert b"mix.flac" in helper and b"bass.wav" in helper


# The runner, with Codex replaced by a script that writes a session file

FAKE_CODEX = r'''
import json, sys, time, uuid
from pathlib import Path
folder, home, mode, url = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
task = sys.stdin.read()
day = home / "sessions" / time.strftime("%Y/%m/%d")
day.mkdir(parents=True, exist_ok=True)
me, other = str(uuid.uuid4()), str(uuid.uuid4())
def write(name, records):
    with open(day / name, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
write(f"rollout-x-{other}.jsonl", [{"type": "session_meta", "payload": {
    "id": other, "cwd": str(folder), "parent_thread_id": me}}])
mine = f"rollout-x-{me}.jsonl"
write(mine, [{"type": "session_meta", "payload": {"id": me, "cwd": str(folder)}},
             {"type": "response_item", "payload": {"type": "message", "role": "assistant",
              "content": [{"type": "output_text", "text": "Listening to   the intro."}]}}])
if mode != "deaf":
    write(mine, [{"type": "response_item", "payload": {"type": "custom_tool_call_output",
                  "output": [{"type": "input_audio", "audio_url": url}]}}] * 2)
write(mine, [{"type": "token_usage_record", "payload": {"model": "gpt-6.3-astra", "thread_id": me,
              "thread_token_usage": {"input_tokens": 1000, "cached_input_tokens": 900,
                                     "output_tokens": 50}}}])
if mode == "compact":
    write(mine, [{"type": "compacted", "payload": {"message": ""}}])
    time.sleep(60)
if mode == "fail":
    print(json.dumps({"type": "error", "message": "You've hit your usage limit."}))
    sys.exit(1)
time.sleep(0.3)
(folder / "report.json").write_text(json.dumps({"summary": "Heard it", "task": task[:20]}))
(folder / "last-message.txt").write_text("Done.")
'''


@pytest.fixture
def codex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    script = tmp_path / "fake_codex.py"
    script.write_text(FAKE_CODEX, encoding="utf-8")
    home = tmp_path / "codex-home"
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setattr(astra, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(astra, "find_codex", lambda: "codex")

    def use(mode: str) -> Path:
        monkeypatch.setattr(astra, "command", lambda executable, folder: [
            sys.executable, str(script), str(folder), str(home), mode, clip_url()])
        folder = tmp_path / f"pass-{mode}"
        folder.mkdir()
        return folder
    return use


def test_the_runner_follows_the_session_and_returns_the_report(codex: Any) -> None:
    folder = codex("ok")
    (folder / "work").mkdir()
    (folder / "work" / "listen-log.jsonl").write_text("\n".join([
        '{"status": "handed_to_audio", "clip_seconds": 6}', '{"status": "failed", "error": "x"}',
        "not json"]), encoding="utf-8-sig")
    messages: list[str] = []
    report = astra.run_astra(folder, "Work only in this folder.", messages.append)
    assert report == {"summary": "Heard it", "task": "Work only in this fo"}
    assert messages == ["Listening to the intro."]
    details = json.loads((folder / "runner.json").read_text(encoding="utf-8"))
    assert details["runner"] == "Codex" and details["model"] == "gpt-6.3-astra"
    assert details["codex_session"] and details["usage"]["audio_clips"] == 1
    assert details["usage"]["audio_seconds"] == 0.5 and details["usage"]["charged_tokens"] == 150
    # Requests are kept apart from the clips the session shows reached the model.
    assert details["listen_helper"] == {"requests": 2, "handed_to_audio": 1, "silent": 0,
                                        "failed": 1, "seconds_handed_to_audio": 6.0}


@pytest.mark.parametrize(("mode", "error"), [
    ("compact", "began to compact"), ("deaf", "No audio reached Astra"),
    ("fail", "usage limit")])
def test_the_runner_stops_or_refuses(codex: Any, mode: str, error: str) -> None:
    folder = codex(mode)
    with pytest.raises(RuntimeError, match=error):
        astra.run_astra(folder, "task", lambda message: None, timeout=30)
    assert "listen_helper" not in json.loads((folder / "runner.json").read_text(encoding="utf-8"))


def test_the_runner_stops_when_cancelled(codex: Any) -> None:
    folder = codex("compact")

    def progress(message: str) -> None:
        raise Cancelled

    with pytest.raises(Cancelled):
        astra.run_astra(folder, "task", progress)


def test_a_clip_length_comes_from_its_bytes() -> None:
    assert astra.clip_seconds(clip_url(1.5)) == 1.5
    assert astra.clip_seconds("data:audio/wav;base64,!!") == 0.0


# Choosing an agent, and the command line


def test_the_agents_say_what_they_get_and_whether_they_can_run(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    monkeypatch.setattr(astra, "find_codex", lambda: None)
    agents = _cli(capsys, "overhaul", "inputs", project)["agents"]
    assert [a["id"] for a in agents] == ["astra", "claude"]
    assert not agents[0]["available"] and "Codex" in agents[0]["reason"]
    assert agents[0]["hears"] and not agents[1]["hears"]
    monkeypatch.setattr(astra, "find_codex", lambda: "codex")
    assert _cli(capsys, "overhaul", "inputs", project)["agents"][0]["available"]
    fresh = _cli(capsys, "overhaul", "inputs")["agents"]  # For a song about to be transcribed.
    assert fresh[0]["available"]
    assert [i["sent"] for i in fresh[0]["inputs"] if i["kind"] == "stem"] == [True]


def test_the_command_line_offers_the_real_agents_and_styles() -> None:
    assert review_main.AGENTS == whole_song.AGENTS
    assert tuple(FINGERING_PROFILES) == review_main.FINGERING_PROFILES
    assert tuple(TUNINGS) == review_main.TUNINGS


def test_a_recording_becomes_version_1_and_then_version_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording = tmp_path / "Take.mp3"
    recording.write_bytes(b"not decoded here")
    calls: dict[str, Any] = {}

    def process_song(source: Path, destination: Path, **options: Any) -> Any:
        calls.update(source=source, destination=destination, **options)
        print("[muscriptor] chatter")  # Must not reach the player's stdout.
        options["progress"](0.5, "Separating bass")
        song = destination / "Take.basstab"
        import numpy as np
        import soundfile
        audio = tmp_path / "take.flac"
        soundfile.write(audio, np.zeros(8000 * 12, dtype="int16"), 8000)
        write_basstab(song, NativeScore(EADG, RIFF, BEATS), read_recording(audio), title="Take",
                      source={"kind": "transcription", "fingering_profile": "combined"})
        return type("Result", (), {"basstab": song, "note_count": 5, "bpm": 120.0,
                                   "warnings": ()})()

    passes: list[dict[str, Any]] = []

    def overhaul(session: Any, version: int, request: str = "", **options: Any) -> dict[str, Any]:
        passes.append({"version": version, "agent": options["agent"], "request": request})
        return {"state": "done", "version": 2}

    monkeypatch.setattr("bass_transcriber.pipeline.process_song", process_song)
    monkeypatch.setattr(whole_song, "overhaul", overhaul)
    code = review_main.main(["transcribe", str(recording), "--output-root", str(tmp_path / "out"),
                             "--overhaul", "astra"])
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert code == 0
    assert calls["five_string"] is False and calls["fingering_profile"] == "combined"
    assert calls["destination"].name == "Take.4-string.combined"
    assert {"event": "progress", "message": "Separating bass (50%)"} in lines
    project_event = next(line for line in lines if line.get("event") == "project")
    final = lines[-1]
    assert final["ok"] and final["project"] == project_event["path"]
    assert final["result"] == {"state": "done", "version": 2} and passes == [
        {"version": 1, "agent": "astra", "request": ""}]

    def failing(*_: Any, **__: Any) -> dict[str, Any]:
        raise RuntimeError("Codex stopped with an error: usage limit")

    monkeypatch.setattr(whole_song, "overhaul", failing)
    code = review_main.main(["transcribe", str(recording), "--output-root", str(tmp_path / "out"),
                             "--strings", "5", "--fingering-profile", "balanced",
                             "--overhaul", "astra"])
    final = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert code == 0 and final["result"] is None and "usage limit" in final["overhaul_error"]
    assert calls["destination"].name == "Take.5-string.balanced"
    assert Path(final["project"]).is_file()

    code = review_main.main(["transcribe", str(recording), "--output-root", str(tmp_path / "out"),
                             "--tuning", "DADG"])
    final = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert code == 0 and final["ok"]
    assert (calls["five_string"], calls["tuning"]) == (False, "DADG")
    assert calls["destination"].name == "Take.4-string-DADG.combined"
    with pytest.raises(SystemExit):  # One or the other.
        review_main.build_parser().parse_args(
            ["transcribe", str(recording), "--output-root", "x", "--strings", "5",
             "--tuning", "DADG"])

    # The player's request steers the pass that makes version 2.
    monkeypatch.setattr(whole_song, "overhaul", overhaul)
    code = review_main.main(["transcribe", str(recording), "--output-root", str(tmp_path / "out"),
                             "--overhaul", "claude", "--request= The intro is slapped. "])
    assert code == 0 and json.loads(capsys.readouterr().out.splitlines()[-1])["ok"]
    assert passes[-1] == {"version": 1, "agent": "claude", "request": "The intro is slapped."}
    video = tmp_path / "cover.mp4"
    video.write_bytes(b"frames")
    seen_video: list[Any] = []
    monkeypatch.setattr(whole_song, "overhaul",
                        lambda *a, **k: seen_video.append(k["video"]) or {"state": "done"})
    code = review_main.main(["transcribe", str(recording), "--output-root", str(tmp_path / "out"),
                             "--overhaul", "astra", "--video", str(video)])
    assert code == 0 and seen_video == [video]
    capsys.readouterr()
    # A request that cannot be used is refused before minutes of transcribing.
    calls.clear()
    for refused, reason in ((["--request=Slapped."], "--overhaul"),
                            (["--overhaul", "astra", "--request=" + "x" * 4001], "under 4000"),
                            (["--video", str(video)], "--overhaul"),
                            (["--overhaul", "claude", "--video", str(video)], "only Astra"),
                            (["--overhaul", "astra", "--video", str(tmp_path / "gone.mp4")],
                             "does not exist")):
        code = review_main.main(["transcribe", str(recording), "--output-root",
                                 str(tmp_path / "out"), *refused])
        answer = json.loads(capsys.readouterr().out.splitlines()[-1])
        assert code != 0 and not answer["ok"] and reason in answer["error"]
    assert not calls
