"""Timed slides that end without a target pitch: hold or reach frets, then trail off.

The shapes repeat what Astra wrote in the 2026-12-20 ALL IS VANITY trial, on a
synthetic grid: E7 held, then trailing down towards 1, and E7 held, slid down
to 2, then trailing up towards 3.
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile
from test_native_review import (  # noqa: F401
    EADG,
    _cli,
    _private_guidance,
    edit,
    note,
    project,
    song_score,
)
from test_precheck import lines_with, snapshot

from bass_transcriber.export.basstab import read_basstab, read_recording, write_basstab
from bass_transcriber.native_score import (
    NativeBeat,
    NativeNote,
    NativeScore,
    check_new_notes,
    landing_fret,
    parse_score,
    schema_version_for,
    score_payload,
    trail_start,
)
from bass_transcriber.review import precheck
from bass_transcriber.review.edits import describe_shape
from bass_transcriber.review.native import (
    LEGEND,
    NativeSongScore,
    decode_notes,
    encode_notes,
    token,
    view,
)
from bass_transcriber.review.native_session import NativeSession
from bass_transcriber.review.precheck import OK, check_lines
from bass_transcriber.review.rewrite import read_rewrite
from bass_transcriber.review.session import open_session

G, D, A, E = 3, 2, 1, 0  # Lanes of EADG.
GRID = tuple(NativeBeat(i * 0.5, i % 4 == 0) for i in range(17))  # Bars of 2 s from 0 s.

# Hold E7 for 0.6 of its 1.5 beats, then trail down towards 1.
HOLD = NativeNote("t1", 2.0, 2.75, E, 7, slide_unpitched_to=1, slide_path=((0.4, 7),))
# Hold E7, slide down to 2, then trail up towards 3: the last step sets the direction.
TURN = NativeNote("t2", 3.0, 3.75, E, 7, slide_unpitched_to=3,
                  slide_path=((0.25, 7), (0.7, 2)))
# A hammer-on that holds, then trails off: one attack for the whole gesture.
SOURCE = NativeNote("t3", 4.0, 4.25, A, 5)
HAMMER = NativeNote("t4", 4.25, 5.0, A, 7, ("hammer_on",), slide_unpitched_to=3,
                    slide_path=((0.5, 7),))
TRAILS = (HOLD, TURN, SOURCE, HAMMER)
TOKENS = ["1@E:7/1.5>7@0.6~1#t1", "3@E:7/1.5>7@0.375>2@1.05~3#t2", "1@A:5/0.5#t3",
          "h1.5@A:7/1.5>7@0.75~3#t4"]


def trails(notes: tuple[NativeNote, ...] = TRAILS) -> NativeSongScore:
    return song_score(notes, beats=GRID)


def plain() -> NativeSongScore:
    """The same notes before anyone marked their slides."""
    return trails(tuple(replace(n, techniques=(), slide_unpitched_to=None, slide_path=())
                        for n in TRAILS))


# The format


def test_new_notes_may_hold_or_move_before_trailing_off(tmp_path: Path) -> None:
    check_new_notes(TRAILS)
    assert schema_version_for(NativeScore(EADG, TRAILS, ())) == 2
    assert [trail_start(n.fret, n.slide_path) for n in (HOLD, TURN)] == [7, 2]
    audio = tmp_path / "take.flac"
    soundfile.write(audio, np.zeros(8000 * 6, dtype="int16"), 8000)
    written = write_basstab(tmp_path / "Trails.basstab", NativeScore(EADG, TRAILS, GRID),
                            read_recording(audio), title="Trails", source={"kind": "synthetic"})
    with zipfile.ZipFile(written.output) as archive:
        assert json.loads(archive.read("manifest.json"))["schema_version"] == 2
    read_back = read_basstab(written.output)
    assert read_back.score.notes == NativeScore(EADG, TRAILS, ()).notes
    payload = score_payload(read_back.score)
    assert {"id": "t2", "time": 3.0, "end": 3.75, "string": E, "fret": 7,
            "slide_unpitched_to": 3,
            "slide_path": [{"at": 0.25, "fret": 7}, {"at": 0.7, "fret": 2}]} in payload["notes"]
    with pytest.raises(ValueError, match="schema_version 2"):
        parse_score(payload, EADG, 1)


@pytest.mark.parametrize(("notes", "problem"), [
    ((replace(HOLD, slide_unpitched_to=7),), "where its last slide point already is"),
    ((replace(TURN, slide_unpitched_to=2),), "must move up or down"),
    ((replace(HOLD, slide_to=3),), "one kind of slide"),
    ((replace(HOLD, slide_unpitched_to=None),), "slide points but no slide target"),
    ((replace(HOLD, slide_path=((0.4, 25),)),), "above fret 24"),
    ((replace(HOLD, slide_path=()), replace(TURN, slide_path=(), slide_unpitched_to=7)),
     "slides to the fret it starts on"),
    # A trail has no pitch to leave, so the next note cannot be hammered from it.
    ((HOLD, NativeNote("x", 2.75, 2.9, E, 9, ("hammer_on",))), "no pitch to leave"),
])
def test_trails_that_go_nowhere_or_contradict_are_refused(
        notes: tuple[NativeNote, ...], problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        check_new_notes(notes)


def test_readers_take_points_before_a_trail_but_not_without_a_slide() -> None:
    rows = [{"id": "a", "time": 1.0, "end": 2.0, "string": 0, "fret": 7,
             "slide_unpitched_to": 1, "slide_path": [{"at": 0.4, "fret": 7}]}]
    assert parse_score({"beats": [], "notes": rows}, EADG).notes[0].slide_path == ((0.4, 7),)
    del rows[0]["slide_unpitched_to"]
    with pytest.raises(ValueError, match="needs a slide_to or slide_unpitched_to"):
        parse_score({"beats": [], "notes": rows}, EADG)


def test_older_projects_and_plain_trails_read_as_before(tmp_path: Path) -> None:
    old = (NativeNote("a", 1.0, 2.0, E, 7, slide_unpitched_to=1),
           NativeNote("b", 2.5, 3.0, A, 5, slide_to=7))
    assert schema_version_for(NativeScore(EADG, old, ())) == 1
    audio = tmp_path / "take.flac"
    soundfile.write(audio, np.zeros(8000 * 4, dtype="int16"), 8000)
    written = write_basstab(tmp_path / "Old.basstab", NativeScore(EADG, old, ()),
                            read_recording(audio), title="Old", source={"kind": "synthetic"})
    with zipfile.ZipFile(written.output) as archive:
        assert json.loads(archive.read("manifest.json"))["schema_version"] == 1
    assert read_basstab(written.output).score.notes == old
    assert landing_fret(old[0]) is None
    score = song_score(old, beats=GRID)
    assert [token(score, n) for n in score.notes] == ["3@E:7/2~1#a", "2@A:5/1>7#b"]
    assert read_rewrite(score, view(score).splitlines(), new_id_prefix="v2-").changes == ()


def test_an_imported_note_with_both_kinds_of_slide_keeps_them_when_retimed() -> None:
    both = NativeNote("both", 2.0, 2.5, E, 3, slide_to=0, slide_unpitched_to=7)
    base = song_score((both,), beats=GRID)
    assert token(base, note(base, "both")) == "1@E:3/1>0~7#both"
    retimed = read_rewrite(base, lines_with(base, "b2 0:02.000 | 1@E:3/0.5>0~7#both"),
                           new_id_prefix="v2-")
    kept = note(retimed.score, "both")
    assert retimed.rejected == () and (kept.end, kept.slide_to, kept.slide_unpitched_to) == (
        2.25, 0, 7)
    # A new note cannot be written that way: it is ambiguous.
    added = read_rewrite(base, lines_with(base, "b2 0:02.000 | 1@E:3/1>0~7#both 3@A:3/1>0~7"),
                         new_id_prefix="v2-")
    assert added.rejected and "a pitched slide and a trail at once" in added.rejected[0]


# The score notation


def test_the_view_writes_points_then_the_trail_and_reads_them_back() -> None:
    score = trails()
    assert [token(score, n) for n in score.notes] == TOKENS
    rewrite = read_rewrite(score, view(score).splitlines(), new_id_prefix="v2-", complete=True)
    assert rewrite.score == score and rewrite.changes == ()
    assert ">7@0.5~1" in LEGEND and "trails up towards 3" in LEGEND


def test_written_trails_become_timed_unpitched_slides() -> None:
    base = plain()
    lines = lines_with(base, f"b2 0:02.000 | {TOKENS[0]} {TOKENS[1]}",
                       f"b3 0:04.000 | {TOKENS[2]} {TOKENS[3]}")
    rewrite = read_rewrite(base, lines, new_id_prefix="v2-", complete=True)
    assert rewrite.rejected == () and rewrite.unlinked == ()
    assert {n.id: n for n in rewrite.score.notes} == {n.id: n for n in trails().notes}
    turn = note(rewrite.score, "t2")
    assert turn.slide_unpitched_to > trail_start(turn.fret, turn.slide_path)  # Upwards.
    assert [c.kind for c in rewrite.changes] == ["technique"] * 3
    assert check_lines(snapshot(base), lines).status == OK


def test_astras_trial_spelling_reads_on_an_uneven_grid() -> None:
    # A bar of 1.4333 beats' worth of E7 as in the trial's n806, over bars of 2 and 1 beats.
    beats = tuple(NativeBeat(t, bar) for t, bar in (
        (0.0, True), (0.6, False), (1.2, True), (2.0, True), (2.6, False), (3.2, True)))
    base = song_score((NativeNote("n806", 0.3, 1.16, E, 7, ("slap",)),), beats=beats)
    line = "b1 0:00.000 | 1.5@E:7/1.4333[S]>7@0.375>2@1.0333~3#n806"
    rewrite = read_rewrite(base, lines_with(base, line), new_id_prefix="v2-")
    turn = note(rewrite.score, "n806")
    assert rewrite.rejected == ()
    assert (turn.slide_to, turn.slide_unpitched_to, [f for _, f in turn.slide_path]) == (
        None, 3, [7, 2])
    assert 0 < turn.slide_path[0][0] < turn.slide_path[1][0] < 1
    assert token(rewrite.score, turn).endswith(">7@0.375>2@1.033~3#n806")


@pytest.mark.parametrize(("slide", "problem"), [
    (">7~1", "needs @ and its beats"),
    ("~1@0.5", "takes no @"),
    ("~1>7@0.5", "comes last"),
    ("~1~3", "comes last"),
    (">7@0.6~7", "must move up or down"),
    (">7@1.5~1", "before the note ends"),
    (">7@2~1", "before the note ends"),
    (">9@0.6>7@0.3~1", "follow each other"),
    (">7@0.6~37", "above fret"),
])
def test_ambiguous_or_motionless_trails_reject_their_line_and_say_why(
        slide: str, problem: str) -> None:
    base = plain()
    lines = lines_with(base, f"b2 0:02.000 | 1@E:7/1.5{slide}#t1 3@E:7/1.5#t2")
    rewrite = read_rewrite(base, lines, new_id_prefix="v2-")
    assert len(rewrite.rejected) == 1 and problem in rewrite.rejected[0], rewrite.rejected
    assert note(rewrite.score, "t1") == note(base, "t1")


def test_a_retimed_trail_keeps_its_exact_points_only_while_its_text_and_time_hold() -> None:
    base = trails((replace(HOLD, slide_path=((0.123457, 7),)),))
    unchanged = read_rewrite(base, view(base).splitlines(), new_id_prefix="v2-")
    assert note(unchanged.score, "t1").slide_path == ((0.123457, 7),)
    longer = read_rewrite(base, lines_with(base, "b2 0:02.000 | 1@E:7/2>7@0.5~1#t1"),
                          new_id_prefix="v2-")
    assert note(longer.score, "t1").slide_path == ((0.25, 7),)


# Review edits, snapshots and publishing


def test_edits_shape_trails_and_refuse_ones_that_go_nowhere() -> None:
    score = plain()
    shaped = edit(score, {"op": "change", "note": "t1", "slide_unpitched_to": 1,
                          "slide_path": [{"at": "b2:1.6", "fret": 7}]})
    t1 = note(shaped, "t1")
    assert (t1.slide_to, t1.slide_unpitched_to, t1.slide_path) == (None, 1, ((0.4, 7),))
    assert describe_shape(t1) == ", slide via 7 at 40%, then unpitched towards 1"
    retimed = edit(shaped.score, {"op": "change", "note": "t1", "end": "b2:3"})
    assert note(retimed, "t1").slide_path == ((0.4, 7),)
    cleared = edit(shaped.score, {"op": "change", "note": "t1", "slide_path": []})
    assert (note(cleared, "t1").slide_unpitched_to, note(cleared, "t1").slide_path) == (1, ())
    failed = edit(score, {"op": "change", "note": "t1", "slide_unpitched_to": 7,
                          "slide_path": [{"at": "b2:1.6", "fret": 7}]},
                  {"op": "change", "note": "t1", "slide_path": [{"at": "b2:1.6", "fret": 7}]},
                  {"op": "change", "note": "t1", "slide_unpitched_to": 1, "slide_to": 3})
    assert [o.applied for o in failed.outcomes] == [False, False, False]
    assert "must move up or down" in failed.outcomes[0].message
    assert "slide_unpitched_to" in failed.outcomes[1].message


def test_a_refingered_trail_moves_with_its_note() -> None:
    rising = replace(HOLD, slide_unpitched_to=12)
    moved = edit(trails((rising,)), {"op": "change", "note": "t1", "string": "A", "fret": 2})
    t1 = note(moved, "t1")
    assert moved.outcomes[0].applied
    assert (moved.score.lane(t1.string), t1.fret, t1.slide_path, t1.slide_unpitched_to) == (
        A, 2, ((0.4, 2),), 7)
    # Towards 1 from A2 would leave the neck, so that move is refused.
    falling = edit(trails((HOLD,)), {"op": "change", "note": "t1", "string": "A", "fret": 2})
    assert not falling.outcomes[0].applied and "leave the neck" in falling.outcomes[0].message


def test_versions_and_the_check_snapshot_keep_trails(tmp_path: Path) -> None:
    score = trails()
    assert decode_notes(json.loads(json.dumps(encode_notes(score))), score) == score
    precheck.write_snapshot(tmp_path, score, 1, "v2-")
    assert precheck.read_snapshot(tmp_path).score == score


def test_a_prepared_folder_publishes_trails_and_exports_them(
        project: Path, capsys: pytest.CaptureFixture[str], tmp_path: Path,  # noqa: F811
) -> None:
    folder = Path(_cli(capsys, "overhaul", "prepare", project, "--version", 1)["folder"])
    score = folder / "score.txt"
    text = score.read_text(encoding="utf-8")
    for old, new in (("1@E:5/1#n2", "1@E:5/1>5@0.5~1#n2"),
                     ("1@E:5/1#n10", "1@E:5/1>5@0.25>9@0.6~7#n10")):
        assert old in text
        text = text.replace(old, new)
    score.write_text(text, encoding="utf-8")
    published = _cli(capsys, "overhaul", "publish", folder)["result"]
    assert published["version"] == 2 and not published["rejected_lines"]
    session = open_session(project)
    assert isinstance(session, NativeSession)
    v2 = session.version_score(2)
    n2, n10 = note(v2, "n2"), note(v2, "n10")
    assert (n2.slide_to, n2.slide_unpitched_to, [f for _, f in n2.slide_path]) == (None, 1, [5])
    assert (n10.slide_unpitched_to, [f for _, f in n10.slide_path]) == (7, [5, 9])
    again = read_rewrite(v2, view(v2).splitlines(), new_id_prefix="v3-", complete=True)
    assert again.changes == ()
    exported = session.export_version(2, tmp_path / "Exported.basstab")
    with zipfile.ZipFile(exported.output) as archive:
        assert json.loads(archive.read("manifest.json"))["schema_version"] == 2
    rows: dict[str, Any] = {n.id: n for n in read_basstab(exported.output).score.notes}
    assert (rows["n2"].slide_path, rows["n2"].slide_unpitched_to) == (n2.slide_path, 1)
    assert rows["n10"].slide_path == n10.slide_path
