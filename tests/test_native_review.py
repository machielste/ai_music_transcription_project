"""Reviewing native .basstab projects: exact times, techniques, versions and passes."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile

from bass_transcriber.export.basstab import read_basstab, read_recording, write_basstab
from bass_transcriber.native_score import NativeBeat, NativeNote, NativeScore
from bass_transcriber.review import agent
from bass_transcriber.review.__main__ import main as review_cli
from bass_transcriber.review.edits import Edit, RevisionResult, apply_edits, parse_edits
from bass_transcriber.review.jobs import Cancelled
from bass_transcriber.review.native import (
    BeatGrid,
    NativeSongScore,
    beat_table,
    line_text,
    token,
    view,
)
from bass_transcriber.review.native_session import NativeSession
from bass_transcriber.review.score import ScoreNote
from bass_transcriber.review.session import exclusive, load_session, open_session
from bass_transcriber.review.tools import ReviewTools, tools_for

EADG = (28, 33, 38, 43)
# Two beats of pickup, then four bars of 4/4 whose beats rush and drag.
SWAY = np.random.default_rng(5).uniform(-0.03, 0.03, 19)
TIMES = [round(0.4 + i * 0.6 + float(SWAY[i]), 6) for i in range(19)]
BEATS = tuple(NativeBeat(time, i >= 2 and (i - 2) % 4 == 0) for i, time in enumerate(TIMES))


def at(bar: int, beat: float) -> float:
    return float(np.interp((bar - 1) * 4 + beat + 1, range(len(TIMES)), TIMES))


def line(*cues: tuple[int, float, float, int, int], **first: Any) -> tuple[NativeNote, ...]:
    """Notes from (bar, beat, beats long, lane, fret); ``first`` adds to the first one."""
    return tuple(
        NativeNote(f"n{i}", at(bar, beat), at(bar, beat + length), lane, fret,
                   **(first if i == 1 else {}))
        for i, (bar, beat, length, lane, fret) in enumerate(cues, start=1)
    )


# Pickup, then the same riff in bars 1-3: A1 on E:5, C#2 on A:4, E2 on A:7, G2 on D:5.
RIFF = line((0, 4, 1, 0, 3), *[
    (bar, beat, 1, lane, fret) for bar in (1, 2, 3)
    for beat, lane, fret in ((1, 0, 5), (2, 1, 4), (3, 1, 7), (4, 2, 5))
])


def song_score(notes: tuple[NativeNote, ...] = RIFF, *, monophonic: bool = True,
               beats: tuple[NativeBeat, ...] = BEATS) -> NativeSongScore:
    return NativeSongScore.of(NativeScore(EADG, notes, beats), title="Riff",
                              recording_seconds=12.0, monophonic=monophonic)


def edit(score: NativeSongScore, *edits: Edit | dict[str, Any], prefix: str = "x",
         ) -> RevisionResult:
    parsed = [e if isinstance(e, Edit) else
              parse_edits([{"origin": "requested", **e}], score.string_numbers, native=True)[0]
              for e in edits]
    return apply_edits(score, parsed, profile="balanced", new_id_prefix=prefix)


def note(result: RevisionResult | NativeSongScore, note_id: str) -> ScoreNote:
    score = result.score if isinstance(result, RevisionResult) else result
    return next(n for n in score.notes if n.id == note_id)


def untouched(result: RevisionResult, before: NativeSongScore, *changed: str) -> bool:
    """Whether every other note is the identical object value, down to the last digit."""
    return [n for n in result.score.notes if n.id not in changed] == [
        n for n in before.notes if n.id not in changed]


# Beats as a ruler


def test_positions_and_seconds_are_inverse_everywhere() -> None:
    grid = BeatGrid.of(BEATS)
    for bar in range(-1, 8):  # Also before the first and after the last detected bar.
        for beat in (1, 1.5, 2.25, 4.875):
            index = grid.bar_start(bar) + beat - 1
            assert grid.bar_at(grid.beat_at(grid.seconds_at(index))) == (bar, pytest.approx(beat))
    assert grid.seconds_at(2) == TIMES[2]
    score = song_score()
    assert score.position(TIMES[2]) == "bar 1 beat 1" and score.position(TIMES[0]) == "bar 0 beat 3"
    assert score.position(at(2, 2.5)) == "bar 2 beat 2.5"


def test_the_view_reads_like_tablature_and_marks_techniques() -> None:
    notes = list(RIFF)
    notes[1] = replace(notes[1], techniques=("slap", "ghost"))
    notes[4] = replace(notes[4], slide_to=9)
    notes[5] = replace(notes[5], slide_unpitched_to=0, techniques=("pop",))
    score = song_score(tuple(notes))
    score = score.with_notes(replace(n, pinned=True) if n.id == "n3" else n for n in score.notes)
    lines = view(score).splitlines()
    assert lines[0] == "b0 0:00.000 | 4@E:3/1#n1"
    assert lines[1] == (f"b1 0:0{TIMES[2]:.3f} | 1@E:5/1[SX]#n2 2@A:4/1*#n3 3@A:7/1#n4 "
                        "4@D:5/1>9#n5")
    assert "1@E:5/1[P]~0#n6" in lines[2]
    assert lines[4].startswith("b4 to b5 ") and lines[4].endswith(" | -")


def test_the_beat_table_times_every_beat_of_every_line() -> None:
    score = song_score()
    table = beat_table(score)
    assert table is not None
    rows = {row.split()[0]: row for row in table.splitlines()[1:]}
    # Every bar, also the ones that the view joins into "b4 to b5".
    assert list(rows) == ["b0", "b1", "b2", "b3", "b4", "b5"]
    assert rows["b1"] == " ".join(["b1", *(f"{t:.3f}" for t in TIMES[2:6]), "|", f"{TIMES[6]:.3f}"])
    assert rows["b4"].startswith(f"b4 {TIMES[14]:.3f} ")
    for name, row in rows.items():
        starts, end = row.split(" | ")
        times = [float(t) for t in starts.split()[1:]]
        assert len(times) == 4 and times == sorted(times) and float(end) > times[-1]
        for beat, seconds in enumerate(times, start=1):  # The view's beats, timed by the table.
            if seconds > 0:
                assert score.seconds_of(f"{name}:{beat}") == pytest.approx(seconds, abs=0.0006)
    beats_only = song_score(beats=tuple(replace(b, bar=False) for b in BEATS))
    table = beat_table(beats_only)
    assert table is not None and table.splitlines()[1].startswith(f"beats1 {TIMES[0]:.3f} ")
    assert beat_table(song_score(beats=())) is None


def test_songs_without_bars_or_beats_are_still_readable() -> None:
    beats_only = song_score(beats=tuple(replace(b, bar=False) for b in BEATS))
    assert view(beats_only).splitlines()[0].startswith("beats1 0:00")
    assert beats_only.position(TIMES[6]) == "beat 7"
    assert beats_only.seconds_of("beat 7.5") == pytest.approx((TIMES[6] + TIMES[7]) / 2)
    with pytest.raises(ValueError, match="no bars"):
        beats_only.seconds_of("b2:1")
    plain = song_score(beats=())
    assert view(plain).startswith("s0 0:00.000 | ")
    assert plain.position(1.25) == "0:01.250"
    result = edit(plain, {"op": "change", "note": "n3", "techniques": ["pop"]},
                  {"op": "add", "string": "G", "fret": 2, "start": 10.5, "end": 11})
    assert result.applied_count == 2
    with pytest.raises(ValueError, match="no beats"):
        plain.seconds_of("beat 3")


def test_strings_that_share_a_letter_get_distinct_names() -> None:
    drop_d = NativeSongScore.of(
        NativeScore((26, 33, 38, 43), (NativeNote("a", 1, 2, 0, 0),), BEATS),
        title="", recording_seconds=12, monophonic=True)
    assert drop_d.string_numbers == {"G": 1, "D2": 2, "A": 3, "D1": 4}
    assert "@D1:0/" in view(drop_d)
    assert drop_d.tuning_name == "D1 A D2 G"
    flat = NativeSongScore.of(
        NativeScore((27, 32, 37, 42), (NativeNote("a", 1, 2, 0, 0),), BEATS),
        title="", recording_seconds=12, monophonic=True)
    assert parse_edits([{"op": "change", "note": "a", "string": "eb", "fret": 1}],
                       flat.string_numbers, native=True)[0].string == 4


# What an edit means


def test_techniques_change_nothing_else() -> None:
    score = song_score()
    result = edit(score, {"op": "change", "note": "n3", "techniques": ["ghost", "slap"]})
    before, after = note(score, "n3"), note(result, "n3")
    assert after == replace(before, techniques=("slap", "ghost"), pinned=True)
    assert untouched(result, score, "n3")
    assert [(c.kind, c.automatic) for c in result.changes] == [("technique", False)]


def test_omitted_null_and_empty_techniques_differ() -> None:
    score = song_score(line((1, 1, 1, 0, 5), (1, 2, 1, 0, 7), techniques=("slap",)))
    keep = edit(score, {"op": "change", "note": "n1", "end": "b1:1.5"})
    null = edit(score, {"op": "change", "note": "n1", "end": "b1:1.5", "techniques": None})
    clear = edit(score, {"op": "change", "note": "n1", "techniques": []})
    assert note(keep, "n1").techniques == note(null, "n1").techniques == ("slap",)
    assert note(clear, "n1").techniques == ()


def test_contradictory_or_unknown_gestures_are_refused() -> None:
    score = song_score()
    result = edit(
        score,
        {"op": "change", "note": "n2", "techniques": ["slap", "pop"]},
        {"op": "change", "note": "n2", "slide_to": 7, "slide_unpitched_to": 3},
        {"op": "change", "note": "n2", "slide_to": 5},
        {"op": "change", "note": "n2", "slide_to": 30},
        {"op": "change", "note": "n2", "slide_to": 7, "clear_slide": True},
    )
    assert result.applied_count == 0 and result.changes == ()
    for bad in ({"techniques": ["wobble"]}, {"clear_slide": "yes"}, {"start": True},
                {"start_slot": 4}):
        with pytest.raises(ValueError):
            parse_edits([{"op": "change", "note": "n2", **bad}], native=True)
    with pytest.raises(ValueError, match="unknown fields"):
        parse_edits([{"op": "change", "note": "n2", "techniques": []}])  # A ToneLib score.


def test_slides_are_added_moved_with_their_note_and_cleared() -> None:
    score = song_score()
    slid = edit(score, {"op": "change", "note": "n3", "slide_to": 0}).score
    assert note(slid, "n3").slide_to == 0
    to_pitchless = edit(slid, {"op": "change", "note": "n3", "slide_unpitched_to": 9})
    assert (note(to_pitchless, "n3").slide_to, note(to_pitchless, "n3").slide_unpitched_to) == (
        None, 9)
    # Re-fingering C#2 from A:4 to E:9 keeps the size of the gesture.
    up = edit(score, {"op": "change", "note": "n3", "slide_to": 6}).score
    moved = edit(up, {"op": "change", "note": "n3", "string": "E", "fret": 9})
    assert (note(moved, "n3").fret, note(moved, "n3").slide_to) == (9, 11)
    stuck = edit(slid, {"op": "change", "note": "n3", "string": "E", "fret": 9})
    assert note(stuck, "n3").slide_to == 5
    off = edit(slid, {"op": "change", "note": "n3", "pitch": 35})
    assert not off.outcomes[0].applied or note(off, "n3").slide_to is not None
    assert note(edit(slid, {"op": "change", "note": "n3", "clear_slide": True}), "n3").slide_to \
        is None


def test_moving_keeps_the_length_and_changing_the_end_keeps_the_start() -> None:
    score = song_score(line((1, 1, 0.5, 0, 5), (2, 1, 1, 0, 7)))
    old = note(score, "n1")
    moved = note(edit(score, {"op": "change", "note": "n1", "start": "b1:2.5"}), "n1")
    assert moved.start == pytest.approx(at(1, 2.5), abs=1e-6)
    assert moved.end - moved.start == pytest.approx(old.end - old.start, abs=2e-6)
    longer = edit(score, {"op": "change", "note": "n1", "end": "b1:4"})
    assert note(longer, "n1").start == old.start
    assert note(longer, "n1").end == TIMES[5]
    # A sustain may cross a bar line up to the next note on its string.
    crossing = edit(score, {"op": "change", "note": "n1", "end": "b2:3"})
    assert note(crossing, "n1").end == note(score, "n2").start
    exact = edit(score, {"op": "change", "note": "n1", "start": 1.7312, "end": 1.9})
    assert (note(exact, "n1").start, note(exact, "n1").end) == (1.7312, 1.9)


def test_pitch_changes_keep_exact_times_and_choose_a_placement() -> None:
    score = song_score()
    result = edit(score, {"op": "change", "note": "n3", "pitch": 38})
    before, after = note(score, "n3"), note(result, "n3")
    assert (after.start, after.end, after.pitch) == (before.start, before.end, 38)
    assert dict(score.strings)[after.string] + after.fret == 38


def test_rounded_times_mean_the_exact_ones_they_were_read_from() -> None:
    score = song_score(line((1, 1.333, 1, 0, 5), (2, 1, 1, 2, 7)), monophonic=False)
    partner = round(note(score, "n1").start, 3)
    result = edit(score, {"op": "add", "string": "D", "fret": 7, "start": partner, "end": "b1:3"})
    assert note(result, "x1").start == note(score, "n1").start  # A chord, not a near miss.


def test_a_new_attack_ends_only_what_it_runs_into() -> None:
    held = line((1, 1, 4, 0, 5), (2, 1, 1, 1, 7), (3, 1, 2, 0, 5))
    added = {"op": "add", "string": "D", "fret": 5, "start": "b1:3", "end": "b1:4"}
    # A transcribed line plays one note at a time; an authored chart may let notes ring.
    transcribed, imported = song_score(held), song_score(held, monophonic=False)
    assert note(edit(transcribed, added), "n1").end == TIMES[4]
    assert note(edit(imported, added), "n1").end == note(imported, "n1").end
    same_string = {**added, "string": "E"}
    assert note(edit(imported, same_string), "n1").end == TIMES[4]
    effects = {c.after.id: c for c in edit(transcribed, added).changes if c.automatic and c.after}
    assert effects["n1"].kind == "changed" and "n3" not in effects


def test_a_note_can_be_told_to_ring_over_others_and_keeps_doing_so() -> None:
    score = song_score()
    ringing = edit(score, {"op": "change", "note": "n2", "end": "b1:4"}).score
    assert note(ringing, "n2").end == TIMES[5]  # Over the A string notes after it.
    later = edit(ringing, {"op": "add", "string": "G", "fret": 2, "start": "b1:2.5",
                           "end": "b1:3"})
    assert note(later, "n2").end == TIMES[5]


def test_refingering_is_local_and_leaves_slides_ghosts_and_imports_alone() -> None:
    score = song_score()
    fixed = edit(score, {"op": "change", "note": "n7", "slide_to": 6, "origin": "own"},
                 {"op": "change", "note": "n9", "techniques": ["ghost"], "origin": "own"}).score
    result = edit(fixed, {"op": "change", "note": "n6", "pitch": 35, "origin": "own"})
    assert note(result, "n7") == note(fixed, "n7")  # The slide.
    assert note(result, "n8") == note(fixed, "n8") or note(result, "n8").pitch == 40
    assert note(result, "n9") == note(fixed, "n9")  # The ghost.
    assert [n for n in result.score.notes if n.start > at(3, 2.5)] == [
        n for n in fixed.notes if n.start > at(3, 2.5)]
    imported = song_score(monophonic=False)
    assert all(n.kept for n in imported.notes)
    result = edit(imported, {"op": "delete", "note": "n6"})
    assert untouched(result, imported, "n6") and len(result.changes) == 1


def test_a_ghosts_meaningless_pitch_never_pulls_the_hand() -> None:
    cues = [(1, 1, 1, 0, 5), (1, 2, 1, 1, 5), (1, 3, 1, 1, 7), (1, 4, 1, 1, 5)]
    quiet = song_score(line(*cues))
    high = song_score((*line(*cues), NativeNote("g", at(1, 2.5), at(1, 2.75), 3, 22, ("ghost",))))
    change = {"op": "change", "note": "n3", "pitch": 41}
    without, with_ghost = edit(quiet, change), edit(high, change)
    for name in ("n1", "n2", "n3", "n4"):
        assert (note(without, name).string, note(without, name).fret) == (
            note(with_ghost, name).string, note(with_ghost, name).fret)


def test_imported_edge_cases_survive_unrelated_edits() -> None:
    odd = (
        NativeNote("zero", 1.0, 1.0, 1, 33), NativeNote("both", 2.0, 3.5, 1, 4, (), 0, 7),
        NativeNote("over", 2.5, 3.0, 1, 4), NativeNote("sp", 4.0, 4.5, 0, 3, ("slap", "pop")),
        NativeNote("far", 9.1234567, 9.2, 2, 3),
    )
    score = song_score(odd, monophonic=False)
    result = edit(score, {"op": "change", "note": "sp", "end": 4.25},
                  {"op": "change", "note": "both", "techniques": ["palm_mute"]},
                  {"op": "change", "note": "zero", "techniques": ["harmonic"]})
    assert result.applied_count == 3
    assert untouched(result, score, "sp", "both", "zero")
    assert (note(result, "both").slide_to, note(result, "both").slide_unpitched_to) == (0, 7)
    assert note(result, "sp").techniques == ("slap", "pop")
    assert note(result, "zero").start == note(result, "zero").end == 1.0


def test_own_edits_cannot_undo_what_the_player_asked_for() -> None:
    asked = edit(song_score(), {"op": "change", "note": "n3", "techniques": ["slap"]}).score
    own = edit(asked, {"op": "change", "note": "n3", "techniques": [], "origin": "own"},
               {"op": "delete", "note": "n3", "origin": "own"})
    assert own.applied_count == 0 and "player's request" in own.outcomes[0].message
    assert edit(asked, {"op": "change", "note": "n3", "techniques": []}).applied_count == 1


# Sessions


@pytest.fixture
def project(tmp_path: Path) -> Path:
    audio = tmp_path / "take.flac"
    noise = np.random.default_rng(2).integers(-8000, 8000, 8000 * 12, dtype="int16")
    soundfile.write(audio, noise, 8000)
    folder = tmp_path / "music"
    write_basstab(folder / "Stay.basstab", NativeScore(EADG, RIFF, BEATS), read_recording(audio),
                  title="Stay", artist="Somebody",
                  source={"kind": "transcription", "fingering_profile": "combined"})
    return folder / "Stay.basstab"


@pytest.fixture(autouse=True)
def _private_guidance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BASS_REVIEW_GUIDANCE", str(tmp_path / "settings" / "guidance.md"))


def _cli(capsys: pytest.CaptureFixture[str], *arguments: object) -> dict[str, Any]:
    code = review_cli([str(a) for a in arguments])
    output: dict[str, Any] = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert (code == 0) == output["ok"], output
    return output


def _answer(comment: str | None, *edits: dict[str, Any], **more: Any) -> Any:
    replies = [{"comment": comment, "status": "done", "reply": "Done."}] if comment else []

    def runner(folder: Path, prompt: str, tools: dict[str, Any], progress: Any) -> dict[str, Any]:
        (folder / "seen.txt").write_text(prompt, encoding="utf-8")
        return {"summary": "Changed it", "replies": replies, "own_fixes": [],
                "edits": [{"origin": "requested", "comment": comment, "reason": "asked", **e}
                          for e in edits], **more}
    return runner


def test_branches_from_v1_keep_their_own_changes(project: Path) -> None:
    digest = hashlib.sha256(project.read_bytes()).hexdigest()
    session = open_session(project)
    assert session.root.name == "Stay.basstab.review"
    base = session.version_score(1)
    first = session.add_comment(1, at(1, 2.2), "that should be a muted slap")
    assert first["position"].startswith("bar 1 beat 2")
    result = agent.revise(session, 1, runner=_answer(
        first["id"], {"op": "change", "note": "n3", "techniques": ["slap", "ghost"]}))
    assert result["version"] == 2
    second = session.add_comment(1, at(2, 1), "slide up here")
    agent.revise(session, 1, runner=_answer(
        second["id"], {"op": "change", "note": "n7", "slide_to": 7}))

    reopened = load_session(session.root)  # As after a restart.
    assert isinstance(reopened, NativeSession)
    v2, v3 = reopened.version_score(2), reopened.version_score(3)
    assert note(v2, "n3").techniques == ("slap", "ghost") and note(v2, "n7").slide_to is None
    assert note(v3, "n3").techniques == () and note(v3, "n7").slide_to == 7
    assert {n for n in v2.notes if n.id != "n3"} == {n for n in base.notes if n.id != "n3"}
    status = reopened.status()
    assert [(v["number"], v["parent"]) for v in status["versions"]] == [(1, None), (2, 1), (3, 1)]
    assert status["versions"][0]["snapshot"] is None
    change = status["versions"][1]["changes"][0]
    assert (change["kind"], change["after"]["id"]) == ("technique", "n3")
    assert change["after"]["techniques"] == ["slap", "ghost"]
    assert [c["status"] for c in status["comments"]] == ["addressed", "addressed"]
    assert hashlib.sha256(project.read_bytes()).hexdigest() == digest
    media = [p for p in session.root.rglob("*") if p.suffix in (".flac", ".basstab", ".song")]
    assert media == []  # One recording, in the project itself.


def test_the_prompt_explains_native_edits(project: Path) -> None:
    session = open_session(project)
    comment = session.add_comment(1, at(2, 1), "ghost that")
    agent.revise(session, 1, runner=_answer(
        comment["id"], {"op": "change", "note": "n6", "techniques": ["ghost"]}))
    prompt = next((session.root / "jobs").glob("*/seen.txt")).read_text(encoding="utf-8")
    assert "1@E:5/1#n6" in prompt and "clear_slide" in prompt and "start_slot" not in prompt
    assert "4 detected bar lines" in prompt or "5 detected bar lines" in prompt
    fields = agent.result_schema(session.version_score(1))["properties"]["edits"]["items"]
    assert "techniques" in fields["properties"] and "start_slot" not in fields["properties"]
    assert "start_slot" in agent.RESULT_SCHEMA["properties"]["edits"]["items"]["properties"]


def test_invalid_edits_are_reported_and_do_not_block_the_others(project: Path) -> None:
    session = open_session(project)
    comment = session.add_comment(1, 2, "fix")
    result = agent.revise(session, 1, runner=_answer(
        comment["id"], {"op": "change", "note": "n99", "techniques": ["slap"]},
        {"op": "change", "note": "n4", "techniques": ["pop"]}))
    assert result["failed_edits"][0]["edit"] == 1 and result["changes"] == 1


def test_a_pass_that_changes_nothing_creates_no_version(project: Path) -> None:
    session = open_session(project)
    comment = session.add_comment(1, 2, "hm")
    result = agent.revise(session, 1, runner=_answer(comment["id"]))
    assert result["state"] == "no_changes" and session.version_numbers() == [1]
    assert session.comments()[0]["status"] == "pending"


def test_cancelling_saves_nothing_and_frees_the_song(project: Path) -> None:
    session = open_session(project)
    comment = session.add_comment(1, 2, "long job")

    def slow(*_: Any) -> dict[str, Any]:
        assert load_session(session.root).cancel_job()  # From another process.
        time.sleep(0.2)
        return {"summary": "", "replies": [], "edits": [{"op": "delete", "note": "n4"}]}

    with pytest.raises(Cancelled):
        agent.revise(session, 1, runner=slow)
    assert session.version_numbers() == [1] and session.comments()[0]["status"] == "pending"
    assert not session.cancel_job()  # Nothing runs any more.
    agent.revise(session, 1, runner=_answer(comment["id"], {"op": "delete", "note": "n4"}))
    assert session.version_numbers() == [1, 2]


def test_a_dead_pass_is_recovered_and_cannot_publish_later(project: Path) -> None:
    session = open_session(project)
    dead = session.begin_job(1, [])
    with pytest.raises(ValueError, match="already running"):
        session.begin_job(1, [])
    stale = json.loads((session.root / "job.json").read_text())
    stale["heartbeat"] = time.time() - 500
    (session.root / "job.json").write_text(json.dumps(stale))
    assert session.job()["state"] == "failed"
    alive = session.begin_job(1, [])
    result = edit(session.version_score(1), {"op": "delete", "note": "n4"})
    details: dict[str, Any] = {"comments": [], "replies": [], "summary": ""}
    with pytest.raises(ValueError, match="took over"):
        session.write_version(1, result, job=dead["id"], **details)
    session.update_job(dead, state="failed")  # Says nothing about the new pass.
    assert session.job()["id"] == alive["id"] and session.job()["state"] == "running"
    # Publishing twice for the same job gives the same version.
    once = session.write_version(1, result, job=alive["id"], **details)
    again = session.write_version(1, result, job=alive["id"], **details)
    assert once["number"] == again["number"] == 2 and session.version_numbers() == [1, 2]


def test_only_one_process_can_start_a_pass(project: Path) -> None:
    session = open_session(project)
    script = (
        "import sys\nfrom pathlib import Path\n"
        "from bass_transcriber.review.session import load_session\n"
        "try:\n    load_session(Path(sys.argv[1])).begin_job(1, [])\n    print('started')\n"
        "except ValueError as error:\n    print('busy')\n"
    )
    with exclusive(session.root / "session.lock"):  # Both wait here, then race.
        racers = [subprocess.Popen([sys.executable, "-c", script, str(session.root)],
                                   stdout=subprocess.PIPE, text=True) for _ in range(3)]
        time.sleep(0.5)
    answers = sorted(racer.communicate(timeout=60)[0].strip() for racer in racers)
    assert answers == ["busy", "busy", "started"]


def test_a_status_file_that_is_being_read_does_not_stop_a_pass(project: Path) -> None:
    session = open_session(project)
    job = session.begin_job(1, [])
    reader = (session.root / "job.json").open()  # Windows refuses to replace it meanwhile.
    threading.Timer(0.4, reader.close).start()
    session.update_job(job, message="still going")
    assert session.job()["message"] == "still going"


def test_an_error_caused_by_cancelling_counts_as_cancelled(project: Path) -> None:
    session = open_session(project)
    session.add_comment(1, 2, "x")

    def broken(*_: Any) -> dict[str, Any]:
        session.cancel_job()
        time.sleep(1.2)
        raise BrokenPipeError("the runner is gone")

    with pytest.raises(Cancelled):
        agent.revise(session, 1, runner=broken)
    assert session.job()["state"] == "cancelled"


def test_a_pass_outlives_the_player_that_started_it(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    session = open_session(project)
    comment = session.add_comment(1, 2, "pop it")
    monkeypatch.setattr(agent, "run_claude", lambda folder, prompt, tools, progress, **_: _answer(
        comment["id"], {"op": "change", "note": "n4", "techniques": ["pop"]})(
            folder, prompt, tools, progress))

    class ClosedPipe:
        def write(self, text: str) -> int:
            raise OSError("the pipe is closed")

        def flush(self) -> None: ...

    monkeypatch.setattr(sys, "stdout", ClosedPipe())
    with pytest.raises(OSError, match="closed"):  # Only the final answer has nowhere to go.
        review_cli(["revise", str(project), "--version", "1"])
    assert session.version_numbers() == [1, 2] and session.job()["state"] == "done"


def test_exporting_an_unedited_project_creates_no_session(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _cli(capsys, "export", project, "--version", 1, "--output", tmp_path / "copy.basstab")
    assert [path.name for path in project.parent.iterdir()] == ["Stay.basstab"]
    assert read_basstab(tmp_path / "copy.basstab").score == read_basstab(project).score


def test_a_replaced_project_is_noticed_but_a_copy_is_fine(project: Path, tmp_path: Path) -> None:
    session = open_session(project)
    data = project.read_bytes()
    project.write_bytes(data)  # Same content, new modification time.
    assert not session.original_changed()
    result = edit(session.version_score(1), {"op": "delete", "note": "n4"})
    take = read_recording(tmp_path / "take.flac")
    other = write_basstab(tmp_path / "other.basstab", NativeScore(EADG, RIFF[:3], BEATS), take,
                          title="Stay", source={"kind": "transcription"})
    project.write_bytes(other.output.read_bytes())
    assert session.original_changed()
    with pytest.raises(ValueError, match="changed"):
        session.write_version(1, result, comments=[], replies=[], summary="", job=None)


def test_the_command_line_serves_native_projects(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert _cli(capsys, "status", project)["status"] is None
    assert not (project.parent / "Stay.basstab.review").exists()
    added = _cli(capsys, "comment", "add", project, "--version", 1, "--time", 2.5, "--text", "hm")
    assert added["status"]["format"] == "basstab"
    _cli(capsys, "comment", "delete", project, added["comment"]["id"])
    edits = tmp_path / "edits.json"
    edits.write_text(json.dumps([
        {"op": "change", "note": "n3", "techniques": ["pop"], "slide_unpitched_to": 1},
        {"op": "add", "string": "G", "fret": 2, "start": "b4:1", "end": "b4:2"}]))
    applied = _cli(capsys, "apply", project, "--version", 1, "--edits", edits)
    assert applied["result"]["version"] == 2
    assert not _cli(capsys, "cancel", project)["cancelled"]

    output = tmp_path / "shared" / "Stay v2.basstab"
    exported = _cli(capsys, "export", project, "--version", 2, "--output", output)
    copy, original = read_basstab(output), read_basstab(project)
    assert exported["project_id"] == copy.project_id != original.project_id
    assert copy.source["revision_of"] == original.project_id and copy.source["version"] == 2
    assert next(n for n in copy.score.notes if n.id == "n3").slide_unpitched_to == 1
    assert len(copy.score.notes) == len(RIFF) + 1
    assert copy.source["audio_sha256"] == original.source["audio_sha256"]
    refused = review_cli(["export", str(project), "--version", "2", "--output", str(output)])
    assert refused == 1 and "already exists" in capsys.readouterr().out


def test_the_stem_and_raw_notes_beside_a_project_are_found(project: Path) -> None:
    for name in ("Stay.bass.stem.wav", "Stay.bass.raw.notes.json"):
        (project.parent / name).write_bytes(b"x")
    session = open_session(project)
    assert session.stem_audio() == project.parent / "Stay.bass.stem.wav"
    assert session.raw_notes() == project.parent / "Stay.bass.raw.notes.json"
    assert session.profile == "combined"


def test_tools_speak_the_native_format(project: Path) -> None:
    session = open_session(project)
    tools = ReviewTools(session, 1)
    rows = tools.call("notes_in_range", {"start_seconds": 1.7, "end_seconds": "0:02"})["notes"]
    assert rows[0]["position"] == "bar 1 beat 1" and "start_slot" not in rows[0]
    report = tools.call("check_edits", {"edits": [
        {"op": "change", "note": "n3", "techniques": ["slap"], "start": None, "origin": "own"},
        {"op": "add", "string": "D", "fret": 4, "start": "b1:3.5", "end": "b1:4", "origin": "own"},
        {"op": "change", "note": "n2", "start": "b9", "origin": "own"}]})
    assert report["applied"] == 2 and "not a time" in report["edits"][2]
    assert any("length 1 -> 0.5 beats" in effect for effect in report["side_effects"])
    assert any("2@A:4/1[S]#n3" in text for text in report["bars_after"])
    evidence = tools.call("audio_evidence", {"start_seconds": 1, "end_seconds": 3})
    assert "full mix" in evidence["source"] and evidence["notes"]
    schema = next(t for t in tools_for(tools.score) if t["name"] == "check_edits")["inputSchema"]
    assert "techniques" in schema["properties"]["edits"]["items"]["properties"]
    score = session.version_score(1)
    assert line_text(score, 1, list(score.notes[1:2])).endswith(token(score, score.notes[1]))


def test_cancelling_kills_the_claude_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancelled, started = threading.Event(), time.monotonic()
    real = subprocess.Popen

    def sleeper(command: list[str], **options: Any) -> Any:
        return real([sys.executable, "-c", "import time; time.sleep(60)"], **options)

    monkeypatch.setattr(agent.subprocess, "Popen", sleeper)
    monkeypatch.setenv("BASS_REVIEW_CLAUDE", "claude-test")
    threading.Timer(0.3, cancelled.set).start()
    with pytest.raises(Cancelled):
        agent.run_claude(tmp_path, "p", {"mcpServers": {}}, lambda m: None, cancelled=cancelled)
    assert time.monotonic() - started < 20


def test_a_missing_engine_explains_itself(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BASS_REVIEW_CLAUDE", raising=False)
    monkeypatch.setattr(agent.shutil, "which", lambda name: None)
    session = open_session(project)
    session.add_comment(1, 2, "fix")
    with pytest.raises(RuntimeError, match="not on PATH"):
        agent.revise(session, 1)
    assert session.job()["state"] == "failed" and session.version_numbers() == [1]
