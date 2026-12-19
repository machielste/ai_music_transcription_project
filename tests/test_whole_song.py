"""Whole-song passes: rewriting bars as text, protected notes, reports and prepared folders."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_native_review import (  # noqa: F401
    BEATS,
    RIFF,
    _cli,
    _private_guidance,
    at,
    edit,
    line,
    note,
    project,
    song_score,
)

from bass_transcriber.native_score import NativeBeat, NativeNote
from bass_transcriber.review.guidance import DEFAULT_OVERHAUL_GUIDANCE, MAX_GUIDANCE_CHARS
from bass_transcriber.review.jobs import Cancelled
from bass_transcriber.review.native import view
from bass_transcriber.review.native_session import NativeSession
from bass_transcriber.review.rewrite import Rewrite, RewriteError, read_rewrite
from bass_transcriber.review.session import load_session, open_session
from bass_transcriber.review.tools import ReviewTools
from bass_transcriber.review.whole_song import _opening, overhaul, prepare, publish


def rewrite(score: Any, *lines: str, **options: Any) -> Rewrite:
    return read_rewrite(score, lines, new_id_prefix="v2-", **options)


def bar(score: Any, number: int) -> str:
    return next(text for text in view(score).splitlines() if text.startswith(f"b{number} "))


# Text and exact notes


@pytest.mark.parametrize("beats", [BEATS, tuple(replace(b, bar=False) for b in BEATS), ()],
                         ids=["bars", "beats only", "no beats"])
def test_reading_the_view_back_changes_nothing(beats: Any) -> None:
    odd = (*RIFF[:5], NativeNote("off", 4.1234567, 4.2000001, 2, 9, ("slap", "ghost"), None, 3),
           NativeNote("zero", 4.3, 4.3, 3, 1), NativeNote("both", 5.0, 5.5, 3, 4, (), 0, 7),
           NativeNote("chord", 5.0, 6.75, 0, 3, ("slap", "pop")))
    score = song_score(odd, monophonic=False, beats=beats)
    result = rewrite(score, *view(score).splitlines(), complete=True)
    assert {n.id: n for n in result.score.notes} == {n.id: n for n in score.notes}
    assert result.changes == ()
    assert not result.rejected and not result.trimmed


def test_a_rewritten_bar_keeps_whatever_still_reads_the_same() -> None:
    score = song_score()
    result = rewrite(score, "b2 | 1@E:5/1[X]#n6 2.5@A:4/0.5#n7 3@A:7/1[S]>9#n8 4@G:0/1#n9")
    assert note(result.score, "n6") == replace(note(score, "n6"), techniques=("ghost",))
    moved = note(result.score, "n7")
    assert (moved.start, moved.end) == (pytest.approx(at(2, 2.5), abs=1e-6),
                                        pytest.approx(at(2, 3), abs=1e-6))
    slid = note(result.score, "n8")
    assert (slid.start, slid.end, slid.slide_to) == (*(getattr(note(score, "n8"), k)
                                                       for k in ("start", "end")), 9)
    placed = note(result.score, "n9")
    assert (placed.string, placed.fret, placed.pitch, placed.kept) == (1, 0, 43, True)
    assert [n for n in result.score.notes if n.id not in ("n6", "n7", "n8", "n9")] == [
        n for n in score.notes if n.id not in ("n6", "n7", "n8", "n9")]
    assert {c.kind for c in result.changes} == {"technique", "changed", "refingered"}
    assert all(c.origin == "own" for c in result.changes)


@pytest.mark.parametrize("beats_per_bar", [2, 4])
def test_rewrite_keeps_an_attack_just_inside_its_bar(beats_per_bar: int) -> None:
    # At 580 ms per beat, .996 is only 2.32 ms short of the next downbeat.
    beats = tuple(NativeBeat(round(i * 0.58, 2), i % beats_per_bar == 0)
                  for i in range(2 * beats_per_bar + 1))
    boundary = beats[beats_per_bar].time
    score = song_score((NativeNote("a", 0.0, 0.29, 0, 3),
                        NativeNote("b", boundary, boundary + 0.29, 1, 4)), beats=beats)
    first = f"b1 | 1@E:3/0.5[S]#a {beats_per_bar}.996@D:5/0.25[P]"
    result = rewrite(score, first, bar(score, 2), complete=True)
    assert not result.rejected
    assert note(result.score, "a").techniques == ("slap",)
    assert note(result.score, "b") == note(score, "b")
    added = note(result.score, "v2-1")
    assert added.start == round(boundary - 0.00232, 6)
    assert added.end > boundary
    assert not rewrite(result.score, *view(result.score).splitlines(), complete=True).changes

    for outside in (str(beats_per_bar + 1), f"{beats_per_bar + 1}.004"):
        invalid = rewrite(score, f"b1 | {outside}@E:5/1")
        assert invalid.rejected and not invalid.changes


def test_rewrite_still_snaps_to_attacks_inside_the_bar() -> None:
    score = song_score(line((1, 2.5, 1, 0, 3)))
    result = rewrite(score, bar(score, 1) + " 2.504@G:5/0.5")
    assert note(result.score, "v2-1").start == note(score, "n1").start


def test_notes_are_added_removed_and_moved_between_bars() -> None:
    score = song_score()
    first, second = bar(score, 1), bar(score, 2)
    result = rewrite(score, first.replace(" 4@D:5/1#n5", ""),
                     second + " 4.5@D:7/0.5[P]", "b3 | -")
    ids = {n.id for n in result.score.notes}
    assert not ids & {"n5", "n10", "n11", "n12", "n13"}
    new = note(result.score, "v2-1")
    assert (new.techniques, new.kept, new.pinned) == (("pop",), True, False)
    assert note(result.score, "n9").end == new.start  # One note at a time on the D string.
    assert result.trimmed == ("n9 ends at v2-1",)
    # A note that turns up in another bar moved there, even if its old bar is not returned.
    moved = rewrite(score, "b4 | 1@D:5/1#n5")
    assert note(moved.score, "n5").start == pytest.approx(at(4, 1), abs=1e-6)
    assert len(moved.score.notes) == len(score.notes)


def test_a_note_may_ring_over_other_strings() -> None:
    score = song_score()
    result = rewrite(score, bar(score, 1).replace("1@E:5/1#n2", "1@E:5/4#n2"))
    assert note(result.score, "n2").end == pytest.approx(at(2, 1), abs=1e-6)
    assert untouched_notes(result, score, "n2")


def untouched_notes(result: Rewrite, before: Any, *changed: str) -> bool:
    return [n for n in result.score.notes if n.id not in changed] == [
        n for n in before.notes if n.id not in changed]


def test_a_bad_line_leaves_its_bar_alone_but_many_refuse_the_answer() -> None:
    score = song_score()
    good = bar(score, 1).replace("1@E:5/1#n2", "1@E:5/1[S]#n2")
    for bad in ("b2 | 1@E:5#n6", "b2 | 1@H:5/1#n6", "b2 | 1@E:25/1", "b2 | 1@E:5/1[SP]",
                "b2 | 1@E:5/1[Q]", "b2 | 1@E:5/1#n99", "b2 | 1@E:5/1#n6 2@E:5/1#n6",
                "b2 | 1@E:5/0#n6", "b2 | 9@E:5/1#n6", "b2 | 0.5@E:5/1", "b2 | 1@E:5/1>5",
                "b2 | 1@E:5/1>7~3", "b2 |", "b2 1@E:5/1"):
        result = rewrite(score, good, bad)
        assert len(result.rejected) == 1, bad
        assert untouched_notes(result, score, "n2")
    with pytest.raises(RewriteError) as error:
        rewrite(score, good, "b2 | ?", "b3 | ?")
    assert len(error.value.problems) == 2
    one_note = song_score(line((1, 1, 1, 0, 5)))
    for lines in ([], ["nonsense", "more nonsense"], ["b-1 to b9 | -"]):
        with pytest.raises(RewriteError):
            rewrite(one_note, *lines)


def test_a_truncated_file_is_refused() -> None:
    score = song_score()
    with pytest.raises(RewriteError, match="2 bars with notes are missing"):
        rewrite(score, *view(score).splitlines()[:2], complete=True)


def test_an_unreadable_bar_of_a_complete_score_stays_as_it_was() -> None:
    score = song_score()
    lines = [text.partition("|")[0] + "|" if text.startswith("b2 ") else text
             for text in view(score).splitlines()]
    result = rewrite(score, *lines, complete=True)
    assert len(result.rejected) == 1
    assert result.rejected[0].startswith("b2 ")
    assert result.rejected[0].endswith('write "-" for an empty bar')
    assert result.changes == () and untouched_notes(result, score)
    with pytest.raises(RewriteError, match="1 bars with notes are missing"):
        rewrite(score, *(text for text in lines if not text.startswith("b2 ")), complete=True)


def test_what_the_player_asked_for_is_put_back() -> None:
    score = edit(song_score(), {"op": "change", "note": "n3", "techniques": ["pop"]}).score
    result = rewrite(score, "b1 | 1@E:5/1#n2 2@A:4/0.5#n3 2.5@A:5/0.5 3@A:7/1#n4")
    assert note(result.score, "n3") == note(score, "n3")
    assert "n5" not in {n.id for n in result.score.notes}
    assert any("n3" in text and "player asked" in text for text in result.protected)
    assert any("made way for n3" in text for text in result.protected)
    gone = rewrite(score, "b1 | -")
    assert [n.id for n in gone.score.notes if n.id in ("n2", "n3", "n4", "n5")] == ["n3"]


# Passes


def _answer(*lines: str, **more: Any) -> Any:
    def runner(folder: Path, prompt: str, tools: dict[str, Any], progress: Any) -> dict[str, Any]:
        (folder / "seen.txt").write_text(prompt, encoding="utf-8")
        assert "--whole-song" in tools["mcpServers"]["review"]["args"]
        return {"summary": "Muted the riff", "lines": list(lines), "media": "the score",
                "missing": "the sound", "report": [{"where": "bar 1 (0:01)", "what": "Ghosts"}],
                "uncertain": [{"time": "0:05.5", "note": "Is this a slide?"},
                              {"time": "never", "note": "ignored"}, {"time": 9999, "note": "late"}],
                **more}
    return runner


def test_an_overhaul_branches_reports_and_leaves_comments_open(
    project: Path,  # noqa: F811
) -> None:
    session = open_session(project)
    assert isinstance(session, NativeSession)
    session.add_comment(1, 2, "still open")
    base = session.version_score(1)
    ghosted = bar(base, 1).replace("2@A:4/1#", "2@A:4/1[X]#")
    result = overhaul(session, 1, "Check the riff", runner=_answer(ghosted, "b2 | junk",
                                                                  *[bar(base, b) for b in (3,)]))
    assert result["state"] == "done" and result["version"] == 2
    assert result["kinds"] == {"technique": 1} and len(result["rejected_lines"]) == 1
    assert result["uncertain"] == [{"time": 5.5, "note": "Is this a slide?"}]
    again = overhaul(session, 1, runner=_answer(bar(base, 3).replace("/1#", "/1[S]#", 1)))
    assert again["version"] == 3
    record = load_session(session.root).status()["versions"]
    assert [(v["number"], v["parent"]) for v in record] == [(1, None), (2, 1), (3, 1)]
    assert record[1]["mode"] == "overhaul" and record[1]["request"] == "Check the riff"
    assert record[1]["own_fixes"] == record[1]["report"] == [
        {"where": "bar 1 (0:01)", "what": "Ghosts"}]
    assert record[1]["missing"] == "the sound" and record[1]["inputs"][0]["sent"]
    assert session.comments()[0]["status"] == "pending"
    prompt = next(text for file in (session.root / "jobs").glob("*/seen.txt")
                  if "> Check the riff" in (text := file.read_text(encoding="utf-8")))
    assert "> Improve this whole bass transcription" in prompt
    assert bar(base, 2) in prompt and "cannot hear" in prompt
    assert "Return each changed bar" in prompt and "Edit score.txt" not in prompt
    assert DEFAULT_OVERHAUL_GUIDANCE.split(".")[0] in prompt


def test_an_overhaul_without_changes_or_with_a_bad_answer_saves_nothing(
    project: Path,  # noqa: F811
) -> None:
    session = open_session(project)
    assert isinstance(session, NativeSession)
    same = overhaul(session, 1, runner=_answer(*view(session.version_score(1)).splitlines()))
    assert same["state"] == "no_changes" and same["uncertain"]
    assert overhaul(session, 1, runner=_answer())["state"] == "no_changes"
    with pytest.raises(RewriteError):
        overhaul(session, 1, runner=_answer("I could not", "do this"))
    assert session.job()["state"] == "failed" and session.version_numbers() == [1]
    folder = max((session.root / "jobs").iterdir(), key=lambda p: p.stat().st_mtime)
    assert json.loads((folder / "problems.json").read_text())["problems"]
    assert (folder / "answer.json").is_file()  # What the pass said is never lost.

    def cancelled(*_: Any) -> dict[str, Any]:
        session.cancel_job()
        return _answer(bar(session.version_score(1), 1).replace("[", ""))(folder, "", {
            "mcpServers": {"review": {"args": ["--whole-song"]}}}, None)

    with pytest.raises(Cancelled):
        overhaul(session, 1, runner=cancelled)
    assert session.job()["state"] == "cancelled" and session.version_numbers() == [1]


def test_lines_can_be_checked_before_answering(project: Path) -> None:  # noqa: F811
    tools = ReviewTools(open_session(project), 1, whole_song=True)
    assert {t["name"] for t in tools.descriptions} == {
        "notes_in_range", "audio_evidence", "model_notes", "check_lines"}
    with pytest.raises(ValueError, match="unknown tool"):
        tools.call("check_edits", {"edits": []})
    report = tools.call("check_lines", {"lines": ["b1 | 1@E:5/1#n2", "b2 | ?"]})
    assert report["changes"] == {"removed": 3} and len(report["removed"]) == 3
    assert report["unreadable_lines"][0].startswith("b2 | ?")


def test_the_prompt_says_whether_version_1_was_transcribed_or_imported(
    project: Path,  # noqa: F811
) -> None:
    session = open_session(project)
    assert isinstance(session, NativeSession)
    score = session.version_score(1)
    transcribed = "\n".join(_opening(session, score, 1, "", "Be careful."))
    imported = "\n".join(_opening(session, replace(score, monophonic=False), 1, "", "Be careful."))
    assert "Version 1 is an automatic transcription." in transcribed
    assert "MuScriptor" in transcribed and "independent confirmation" not in transcribed
    assert "Version 1 is an imported chart, not an automatic transcription." in imported
    assert "MuScriptor" not in imported and "MuScriptor" not in DEFAULT_OVERHAUL_GUIDANCE
    assert len(DEFAULT_OVERHAUL_GUIDANCE) < MAX_GUIDANCE_CHARS


def test_a_prepared_folder_goes_to_another_agent_and_back(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],  # noqa: F811
) -> None:
    video = tmp_path / "cover.mp4"
    video.touch()
    (project.parent / "Stay.bass.stem.wav").write_bytes(b"stem")
    answer = _cli(capsys, "overhaul", "prepare", project, "--version", 1, "--request", "The solo",
                  "--video", video)
    folder = Path(answer["folder"])
    prompt = (folder / "prompt.txt").read_text(encoding="utf-8")
    assert str(video) in prompt and "> The solo" in prompt and "Stay.bass.stem.wav" in prompt
    assert "Version 1 is an automatic transcription." in prompt and "made by MuScriptor" in prompt
    assert "independent confirmation" in prompt
    assert "Keep the complete score" in prompt and "Return each changed bar" not in prompt
    assert (folder / "mix.flac").read_bytes() == (tmp_path / "take.flac").read_bytes()
    score = folder / "score.txt"
    assert score.read_text() == (folder / "reference.txt").read_text()
    assert "beats.txt lists when every beat falls" in prompt
    assert (folder / "beats.txt").read_text(encoding="utf-8").splitlines()[2].startswith("b1 ")
    assert _cli(capsys, "overhaul", "publish", folder)["result"]["state"] == "no_changes"

    score.write_text(score.read_text().replace("2@A:4/1#n3", "2@A:4/1[SX]#n3"), encoding="utf-8")
    (folder / "report.json").write_text(json.dumps({"summary": "One slap", "uncertain": [
        {"time": 2, "note": "hm"}], "media": "mix.flac", "report": []}))
    published = _cli(capsys, "overhaul", "publish", folder)
    assert published["result"]["version"] == 2
    version = published["status"]["versions"][1]
    assert (version["summary"], version["media"], version["runner"]) == (
        "One slap", "mix.flac", "Prepared folder")
    assert note(open_session(project).version_score(2), "n3").techniques == (  # type: ignore[arg-type]
        "slap", "ghost")
    score.write_text("\n".join(score.read_text().splitlines()[:2]), encoding="utf-8")
    with pytest.raises(RewriteError, match="missing"):
        publish(folder)
    with pytest.raises(ValueError, match="video"):
        session = open_session(project)
        assert isinstance(session, NativeSession)
        prepare(session, 1, video=tmp_path / "gone.mp4")


def test_asking_what_a_pass_gets_creates_nothing(
    project: Path, capsys: pytest.CaptureFixture[str],  # noqa: F811
) -> None:
    def stem_sentence() -> str:
        items = _cli(capsys, "overhaul", "inputs", project)["inputs"]
        assert [i["kind"] for i in items if i["sent"]] == ["score", "measurements"]
        return next(str(i["detail"]) for i in items if i["kind"] == "measurements")

    before = sorted(project.parent.iterdir())
    assert "full recording" in stem_sentence() and sorted(project.parent.iterdir()) == before
    (project.parent / "Stay.bass.stem.wav").write_bytes(b"stem")
    assert "bass stem" in stem_sentence()
    open_session(project)
    assert "bass stem" in stem_sentence()


def test_overhaul_instructions_are_separate(
    capsys: pytest.CaptureFixture[str],
) -> None:
    shown = _cli(capsys, "guidance", "--mode", "overhaul", "show")
    assert shown["is_default"] and "whole bass transcription" in shown["guidance"]
    _cli(capsys, "guidance", "--mode", "overhaul", "set", "--text=Leave the solo alone.")
    assert _cli(capsys, "guidance", "show")["is_default"]
    assert _cli(capsys, "guidance", "--mode", "overhaul", "show")["guidance"] == (
        "Leave the solo alone.")
