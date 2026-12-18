"""Personal native copies: imported charts and converted ToneLib review histories."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile

from bass_transcriber.export.basstab import read_basstab
from bass_transcriber.review import agent, importing
from bass_transcriber.review.__main__ import main as review_cli
from bass_transcriber.review.native_session import NativeSession
from bass_transcriber.review.session import ReviewSession, open_session

sys.path.insert(0, str(Path(__file__).parent))
from test_review import make_song  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs FFmpeg")
CHART: dict[str, Any] = {
    "title": "Authored", "artist": "Band", "format": "Rocksmith 2014", "arrangement": "Bass",
    "tuning": [26, 33, 38, 43], "duration": 4.0,
    "beats": [{"time": 0.5, "bar": True}, {"time": 1.0333, "bar": False},
              {"time": 1.0333, "bar": False}, {"time": 1.61, "bar": True}],
    "notes": [
        {"time": 0.5, "end": 0.5, "string": 0, "fret": 33},
        {"time": 1.017, "end": 2.4, "string": 1, "fret": 5, "techniques": ["slap", "palm_mute"],
         "slide_to": 0},
        {"time": 1.017, "end": 1.9, "string": 2, "fret": 7, "techniques": ["pop"],
         "slide_unpitched_to": 3},
        {"time": 2.2, "end": 2.9, "string": 1, "fret": 4},
    ],
}


@pytest.fixture(autouse=True)
def _private_guidance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BASS_REVIEW_GUIDANCE", str(tmp_path / "settings" / "guidance.md"))


def _audio(path: Path, seconds: float = 4.0) -> Path:
    noise = np.random.default_rng(3).integers(-8000, 8000, int(8000 * seconds), dtype="int16")
    soundfile.write(path, noise, 8000)
    return path


def _run(capsys: pytest.CaptureFixture[str], *arguments: object) -> dict[str, Any]:
    review_cli([str(a) for a in arguments])
    result: dict[str, Any] = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    return result


@needs_ffmpeg
def test_an_authored_chart_becomes_version_one_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    request = tmp_path / "request.json"
    request.write_text(json.dumps({
        "chart": CHART, "album": "Record", "year": 1999,
        "source": {"kind": "rocksmith", "file": "pack_p.psarc", "selector": "bass2"}}))
    output = tmp_path / "copies" / "Authored.basstab"
    result = _run(capsys, "import", request, "--audio", _audio(tmp_path / "audio.wav"),
                  "--output", output)
    assert result["ok"] and result["notes"] == 4
    assert result["warnings"] == ["1 beat markers were out of order and left out"]

    project = read_basstab(output)
    assert (project.title, project.artist, project.album, project.year) == (
        "Authored", "Band", "Record", 1999)
    assert project.source["selector"] == "bass2" and project.duration == 4.0
    stored = [{key: value for key, value in (
        ("time", n.time), ("end", n.end), ("string", n.string), ("fret", n.fret),
        ("techniques", list(n.techniques)), ("slide_to", n.slide_to),
        ("slide_unpitched_to", n.slide_unpitched_to)) if value not in ([], None)}
        for n in project.score.notes]
    assert stored == CHART["notes"]
    samples, _ = soundfile.read(tmp_path / "audio.wav", dtype="int16")
    with zipfile.ZipFile(output) as archive, archive.open(project.audio_entry) as audio:
        assert np.array_equal(soundfile.read(audio, dtype="int16")[0], samples)

    # Authored placements stay put, and notes may ring over others.
    session = open_session(output)
    score = session.version_score(1)
    assert all(note.kept for note in score.notes) and not score.monophonic  # type: ignore[attr-defined]
    edits = tmp_path / "edits.json"
    edits.write_text(json.dumps([{"op": "change", "note": "n4", "techniques": ["ghost"]}]))
    assert _run(capsys, "apply", output, "--version", 1, "--edits", edits)["result"]["version"] == 2
    changed = open_session(output).version_score(2)
    assert [n for n in changed.notes if n.id != "n4"] == [n for n in score.notes if n.id != "n4"]


def test_a_bad_chart_leaves_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"chart": {**CHART, "notes": []}, "source": {"kind": "x"}}))
    output = tmp_path / "copies" / "Bad.basstab"
    result = _run(capsys, "import", request, "--audio", _audio(tmp_path / "a.flac"),
                  "--output", output)
    assert not result["ok"] and "no notes" in result["error"]
    assert not output.exists() and not output.parent.exists()


# A song with a history


@pytest.fixture
def reviewed(tmp_path: Path) -> Path:
    """A generated song with two branches from V1, a pin, an own fix and an open comment."""
    folder = tmp_path / "Example.4-string.combined"
    folder.mkdir()
    plain = make_song(tmp_path / "plain.song", tempos=(120, 93, 94, 120, 61, 120))
    audio = _audio(tmp_path / "backing.flac", 13.0).read_bytes()
    song = folder / "Example.bass.song"
    with zipfile.ZipFile(plain) as source, zipfile.ZipFile(song, "w") as target:
        for info in source.infolist():
            target.writestr(info, audio if info.filename == "audio/abc.snd" else source.read(info))
    (folder / "Example.bass.stem.wav").write_bytes(b"stem")
    (folder / "Example.bass.raw.notes.json").write_bytes(b"{}")
    session = ReviewSession.open(song)
    comment = session.add_comment(1, 2.9, "open A here")
    agent.revise(session, 1, runner=lambda *_: {
        "summary": "Open string", "own_fixes": [{"where": "bar 4", "what": "same"}],
        "replies": [{"comment": comment["id"], "status": "done", "reply": "Done."}],
        "edits": [
            {"op": "change", "note": "n5", "string": "A", "fret": 0, "origin": "requested"},
            {"op": "change", "note": "n13", "string": "A", "fret": 0, "origin": "own"}]})
    edits = tmp_path / "edits.json"
    edits.write_text(json.dumps([{"op": "add", "pitch": 40, "start_slot": 20, "end_slot": 24}]))
    agent.apply_manual_edits(session, 1, edits)
    session.add_comment(2, 5.0, "and this?")
    return song


def _tree(folder: Path) -> dict[str, str]:
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def test_a_reviewed_song_keeps_its_whole_history(
    reviewed: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    before = _tree(reviewed.parent)
    output = tmp_path / "projects" / "Example.basstab"
    result = _run(capsys, "migrate", reviewed, "--output", output)
    assert result["ok"], result
    assert result["versions"] == [1, 2, 3]
    assert _tree(reviewed.parent) == before  # Only read, down to the last byte.

    old, new = ReviewSession.open(reviewed), open_session(output)
    assert isinstance(new, NativeSession)
    for number in (1, 2, 3):
        left, right = old.version_score(number), new.version_score(number)
        assert [(n.id, n.string, n.fret, n.pinned, n.kept) for n in left.notes] == [
            (n.id, n.string, n.fret, n.pinned, n.kept) for n in right.notes]
        for a, b in zip(left.notes, right.notes, strict=True):
            assert b.start == pytest.approx(left.seconds_at(a.start), abs=1e-6)
            assert b.end == pytest.approx(left.seconds_at(a.end), abs=1e-6)
    status = new.status()
    assert [(v["number"], v["parent"]) for v in status["versions"]] == [(1, None), (2, 1), (3, 1)]
    assert status["versions"][1]["replies"][0]["reply"] == "Done."
    assert status["versions"][1]["own_fixes"] == [{"where": "bar 4", "what": "same"}]
    assert {c["text"]: c["status"] for c in status["comments"]} == {
        "open A here": "addressed", "and this?": "pending"}
    assert new.stem_audio() == reviewed.with_name("Example.bass.stem.wav")
    assert new.raw_notes() is not None and new.profile == "combined"
    assert new.meta["migrated_from"] == str(old.root)
    # Work goes on from a converted version, and its pins still hold.
    edits = tmp_path / "next.json"
    edits.write_text(json.dumps([
        {"op": "change", "note": "n5", "techniques": ["pop"], "origin": "own"},
        {"op": "change", "note": "n9", "techniques": ["slap"], "origin": "own"}]))
    outcome = _run(capsys, "apply", output, "--version", 2, "--edits", edits)["result"]
    assert outcome["version"] == 4 and outcome["failed_edits"][0]["edit"] == 1


def test_a_failed_conversion_leaves_the_old_review_in_use(
    reviewed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = _tree(reviewed.parent)

    def fail(*_: object) -> None:
        raise ValueError("the converted version 2 differs from the original")

    monkeypatch.setattr(importing, "_check_migration", fail)
    output = tmp_path / "projects" / "Example.basstab"
    result = _run(capsys, "migrate", reviewed, "--output", output)
    assert not result["ok"] and "version 2" in result["error"]
    assert list(output.parent.iterdir()) == [] and _tree(reviewed.parent) == before
    assert len(ReviewSession.open(reviewed).status()["versions"]) == 3


def test_a_song_without_history_or_with_a_running_pass_is_not_converted(
    reviewed: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "projects" / "Example.basstab"
    session = ReviewSession.open(reviewed)
    job = session.begin_job(1, [])
    assert "still running" in _run(capsys, "migrate", reviewed, "--output", output)["error"]
    session.update_job(job, state="done")
    fresh = tmp_path / "fresh.song"
    shutil.copy(reviewed, fresh)
    assert "no review session" in _run(capsys, "migrate", fresh, "--output", output)["error"]
    assert not output.exists()
