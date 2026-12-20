"""Hammer-ons, pull-offs and slides with a path, from the file format to review passes."""

from __future__ import annotations

import json
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile
from test_native_review import EADG, edit, note, song_score  # noqa: F401
from test_precheck import lines_with, section, snapshot

from bass_transcriber.export.basstab import read_basstab, read_recording, write_basstab
from bass_transcriber.native_score import (
    NativeBeat,
    NativeNote,
    NativeScore,
    check_new_notes,
    parse_score,
    schema_version_for,
    score_payload,
)
from bass_transcriber.review import precheck
from bass_transcriber.review.edits import repair_legato
from bass_transcriber.review.native import (
    LEGEND,
    NativeSongScore,
    decode_notes,
    encode_notes,
    token,
    view,
)
from bass_transcriber.review.precheck import NOT_CLEAN, OK, check_lines
from bass_transcriber.review.rewrite import read_rewrite

G, D, A, E = 3, 2, 1, 0  # Lanes of EADG.

# The ALL IS VANITY excerpt from 19.44 s, with the beat grid saved for its
# X/Y comparison: bars of 1, 2, 4, 2, 1, 1, 2 and 1 beats, then the next bar.
VANITY_BARS = [
    [19.44], [20.06, 20.38], [20.66, 20.96, 21.26, 21.58], [21.86, 22.16], [22.46], [22.76],
    [23.06, 23.36], [23.66], [23.96],
]
VANITY_BEATS = tuple(NativeBeat(time, index == 0) for bar in VANITY_BARS
                     for index, time in enumerate(bar)) + (NativeBeat(24.24, True),)
# Both versions start the fill with a pop on G7 at 23.645 s. Y then plays G9 at
# 23.740 s and holds it to 23.840 s; the bassist hears that as a hammer-on.
# Earlier, both keep a real slide from G9 to G11 at about 19.75 s.
VANITY = (
    NativeNote("n765", 19.595, 19.735, G, 7, ("pop",)),
    NativeNote("n766", 19.75, 19.95, G, 9, ("pop",), slide_to=11),
    NativeNote("n785", 23.645, 23.74, G, 7, ("pop",)),
    NativeNote("n786", 23.74, 23.84, G, 9),
    NativeNote("n787", 23.84, 23.945, D, 0, ("slap",)),
)


def vanity(notes: tuple[NativeNote, ...] = VANITY) -> NativeSongScore:
    return song_score(notes, beats=VANITY_BEATS)


def recording(tmp_path: Path) -> Path:
    audio = tmp_path / "take.flac"
    soundfile.write(audio, np.zeros(8000 * 4, dtype="int16"), 8000)
    return audio


# The format


CHAIN = (
    NativeNote("a", 0.5, 0.6, G, 7, ("pop",)),
    NativeNote("b", 0.6, 0.7, G, 9, ("hammer_on",)),
    NativeNote("c", 0.7, 0.9, G, 7, ("pull_off",), slide_to=5),
    NativeNote("d", 1.0, 1.1, A, 0),
    NativeNote("e", 1.1, 1.2, A, 2, ("palm_mute", "hammer_on")),
    NativeNote("f", 1.2, 1.3, A, 0, ("pull_off",)),
    NativeNote("g", 1.5, 2.0, D, 7, slide_to=7, slide_path=((0.25, 9), (0.5, 7))),
    NativeNote("h", 2.0, 2.5, D, 5, slide_to=9, slide_path=((0.5, 5),)),
    NativeNote("i", 2.5, 3.0, D, 5, slide_to=7, slide_path=((0.3, 7),)),
)


def test_new_notes_may_chain_legato_and_shaped_slides() -> None:
    check_new_notes(CHAIN)
    assert schema_version_for(NativeScore(EADG, CHAIN, ())) == 2
    assert schema_version_for(NativeScore(EADG, (CHAIN[0], CHAIN[3]), ())) == 1


@pytest.mark.parametrize(("notes", "problem"), [
    ((CHAIN[0], replace(CHAIN[1], fret=5)), "not above fret 7"),
    ((CHAIN[0], replace(CHAIN[1], techniques=("pull_off",))), "not below fret 7"),
    ((CHAIN[1],), "without an earlier note"),
    ((CHAIN[0], replace(CHAIN[1], time=0.75, end=0.8)), "stops 0.150s earlier"),
    ((CHAIN[0], replace(CHAIN[1], techniques=("pop", "hammer_on"))), "cannot also be pop"),
    ((CHAIN[0], replace(CHAIN[1], techniques=("hammer_on", "pull_off"))), "at once"),
    ((replace(CHAIN[0], techniques=("ghost",)), CHAIN[1]), "no pitch to leave"),
    ((replace(CHAIN[0], slide_unpitched_to=3), CHAIN[1]), "no pitch to leave"),
    # The note before slides to 11, so going to 9 is a pull-off.
    ((replace(CHAIN[0], slide_to=11), CHAIN[1]), "not above fret 11"),
    ((replace(CHAIN[6], slide_path=((0.5, 7),)),), "slides to the fret it starts on"),
    ((replace(CHAIN[6], slide_path=((0.5, 25),)),), "above fret 24"),
])
def test_unsound_legato_and_slides_are_refused_for_new_notes(
        notes: tuple[NativeNote, ...], problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        check_new_notes(notes)


def test_projects_use_the_oldest_schema_that_holds_them(tmp_path: Path) -> None:
    audio = read_recording(recording(tmp_path))
    plain = write_basstab(tmp_path / "plain.basstab", NativeScore(EADG, CHAIN[:1], ()), audio,
                          title="Plain", source={"kind": "synthetic"})
    rich = write_basstab(tmp_path / "rich.basstab", NativeScore(EADG, CHAIN, ()), audio,
                         title="Rich", source={"kind": "synthetic"})
    for path, version in ((plain.output, 1), (rich.output, 2)):
        with zipfile.ZipFile(path) as archive:
            assert json.loads(archive.read("manifest.json"))["schema_version"] == version
    assert read_basstab(rich.output).score.notes == NativeScore(EADG, CHAIN, ()).notes
    payload = score_payload(read_basstab(rich.output).score)
    assert {"id": "g", "time": 1.5, "end": 2.0, "string": D, "fret": 7, "slide_to": 7,
            "slide_path": [{"at": 0.25, "fret": 9}, {"at": 0.5, "fret": 7}]} in payload["notes"]
    with pytest.raises(ValueError, match="schema_version 2"):
        parse_score(payload, EADG, 1)


# The score notation


def test_the_view_writes_legato_before_the_beat_and_slide_points_in_beats() -> None:
    beats = tuple(NativeBeat(i * 0.5, i % 4 == 0) for i in range(17))
    score = song_score(CHAIN, beats=beats)
    tokens = [token(score, n) for n in score.notes]
    assert tokens == [
        "2@G:7/0.2[P]#a", "h2.2@G:9/0.2#b", "p2.4@G:7/0.4>5#c", "3@A:0/0.2#d",
        "h3.2@A:2/0.2[M]#e", "p3.4@A:0/0.2#f", "4@D:7/1>9@0.25>7@0.5#g",
        "1@D:5/1>5@0.5>9#h", "2@D:5/1>7@0.3#i",
    ]
    # Read back as written, every note is the same note.
    rewrite = read_rewrite(score, view(score).splitlines(), new_id_prefix="v2-")
    assert rewrite.score == score and rewrite.changes == ()
    assert "h or p before the beat" in LEGEND and ">5@0.5>7" in LEGEND


def test_vanity_fill_takes_ys_timing_as_a_hammer_on() -> None:
    base = vanity()
    assert "b8 0:23.660 | 1.267@G:9/0.333#n786 1.6@D:0/0.35[S]#n787" in view(base).splitlines()
    # Y's own text with one letter more: the hammer-on keeps its exact times.
    hammered = "b8 0:23.660 | h1.267@G:9/0.333#n786 1.6@D:0/0.35[S]#n787"
    rewrite = read_rewrite(base, lines_with(base, hammered), new_id_prefix="v2-", complete=True)
    hammer = note(rewrite.score, "n786")
    assert (hammer.start, hammer.end, hammer.fret, hammer.techniques) == (
        23.74, 23.84, 9, ("hammer_on",))
    assert note(rewrite.score, "n785") == note(base, "n785")  # Still popped, once.
    assert [(c.kind, c.after.id if c.after else None) for c in rewrite.changes] == [
        ("technique", "n786")]
    # The slide from 9 to 11 stays one gesture with one attack.
    slide = note(rewrite.score, "n766")
    assert (slide.slide_to, slide.slide_path, slide.techniques) == (11, (), ("pop",))
    assert rewrite.unlinked == () and rewrite.rejected == ()
    assert check_lines(snapshot(base), lines_with(base, hammered)).status == OK


def test_vanity_x_style_slide_still_means_one_slide_landing_at_its_end() -> None:
    base = vanity((*VANITY[:2], VANITY[2], VANITY[4]))
    lines = lines_with(base, "b7 0:23.060 | 2.95@G:7/0.683[P]>9#n785")
    slid = note(read_rewrite(base, lines, new_id_prefix="v2-").score, "n785")
    assert (slid.slide_to, slid.slide_path, round(slid.end, 3)) == (9, (), 23.85)


def test_a_new_hammer_on_crosses_the_bar_line_from_its_source() -> None:
    base = vanity(tuple(n for n in VANITY if n.id != "n786"))
    rewrite = read_rewrite(base, lines_with(base, "b8 0:23.660 | h1.267@G:9/0.333"),
                           new_id_prefix="v2-")
    added = note(rewrite.score, "v2-1")
    assert added.techniques == ("hammer_on",) and abs(added.start - 23.74) < 0.0005
    assert rewrite.unlinked == ()


@pytest.mark.parametrize(("text", "kept"), [
    ("p1.267@G:9/0.333#n786", ()),  # Going up is no pull-off.
    ("h1.4@G:9/0.2#n786", ()),  # 23.78 s: the pop rang only to 23.74, but within 0.1 s.
])
def test_an_unsound_link_loses_only_its_mark(text: str, kept: tuple[str, ...]) -> None:
    base = vanity()
    lines = lines_with(base, f"b8 0:23.660 | {text}")
    rewrite = read_rewrite(base, lines, new_id_prefix="v2-")
    if text.startswith("p"):
        assert note(rewrite.score, "n786").techniques == kept
        assert rewrite.unlinked and "not below fret 7" in rewrite.unlinked[0]
        outcome = check_lines(snapshot(base), lines)
        assert outcome.status == NOT_CLEAN
        assert section(outcome, "Hammer-on and pull-off marks")
    else:
        assert note(rewrite.score, "n786").techniques == ("hammer_on",)


def test_contradictory_marks_reject_the_line() -> None:
    base = vanity()
    for text in ("h1.267@G:9/0.333[P]#n786", "h1.267@G:9/0.333[X]#n786"):
        rewrite = read_rewrite(base, lines_with(base, f"b8 0:23.660 | {text}"),
                               new_id_prefix="v2-")
        assert rewrite.rejected and "fretting hand alone" in rewrite.rejected[0]
        assert note(rewrite.score, "n786") == note(base, "n786")


def test_slide_paths_read_from_text() -> None:
    base = vanity()
    rewrite = read_rewrite(base, lines_with(
        base, "b1 0:19.440 | 1.25@G:7/0.226[P]#n765",
        "b2 0:20.060 | 1@G:9/1>9@0.5>12#n766"), new_id_prefix="v2-")
    assert rewrite.rejected == ()
    held = note(rewrite.score, "n766")
    assert (held.start, held.slide_to, held.slide_path) == (20.06, 12, ((0.5, 9),))
    scoop = read_rewrite(base, lines_with(base, "b1 0:19.440 | 1.25@G:7/0.226[P]#n765",
                                          "b2 0:20.060 | 1@G:9/1>11@0.25>9@0.5#n766"),
                         new_id_prefix="v2-")
    assert scoop.rejected == ()
    assert note(scoop.score, "n766").slide_path == ((0.25, 11), (0.5, 9))
    assert note(scoop.score, "n766").slide_to == 9
    for bad in ("1@G:9/1>11>9#n766", "1@G:9/1>11@0.5>9@0.25#n766", "1@G:9/1>9@0.5#n766",
                "1@G:9/1>11@2#n766"):
        rejected = read_rewrite(base, lines_with(base, "b1 0:19.440 | 1.25@G:7/0.226[P]#n765",
                                                 f"b2 0:20.060 | {bad}"),
                                new_id_prefix="v2-").rejected
        assert rejected, bad


def test_a_retimed_slide_keeps_its_exact_points_only_while_its_text_and_time_hold() -> None:
    notes = (NativeNote("s", 20.06, 20.66, G, 9, slide_to=12, slide_path=((0.123457, 9),)),)
    base = vanity(notes)
    unchanged = read_rewrite(base, view(base).splitlines(), new_id_prefix="v2-")
    assert note(unchanged.score, "s").slide_path == ((0.123457, 9),)
    longer = read_rewrite(base, lines_with(base, "b2 0:20.060 | 1@G:9/1.5>9@0.247>12#s"),
                          new_id_prefix="v2-")
    assert note(longer.score, "s").slide_path[0][1] == 9
    assert note(longer.score, "s").slide_path != ((0.123457, 9),)


# Review edits


def legato_score() -> NativeSongScore:
    beats = tuple(NativeBeat(i * 0.5, i % 4 == 0) for i in range(17))
    return song_score(CHAIN[:6] + (NativeNote("z", 3.0, 3.5, E, 3),), beats=beats)


def test_edits_mark_legato_and_refuse_contradictions() -> None:
    score = legato_score()
    marked = edit(score, {"op": "change", "note": "z", "techniques": ["pull_off"]},
                  {"op": "change", "note": "f", "techniques": ["pull_off", "slap"]},
                  {"op": "change", "note": "e", "techniques": ["hammer_on", "pull_off"]})
    assert [o.applied for o in marked.outcomes] == [True, False, False]
    # z has no note before it on its string, so its new mark is dropped and said so.
    assert note(marked, "z").techniques == ()
    assert "without an earlier note" in marked.outcomes[0].message


def test_moving_the_source_unlinks_its_hammer_on_and_says_why() -> None:
    score = legato_score()
    result = edit(score, {"op": "change", "note": "a", "string": "D", "fret": 12})
    assert result.outcomes[0].applied
    assert note(result, "b").techniques == ()
    assert "b at" in result.outcomes[0].message and "without an earlier note" in \
        result.outcomes[0].message
    # Moving both, source first, keeps the gesture.
    both = edit(score, {"op": "change", "note": "a", "string": "D", "fret": 12},
                {"op": "change", "note": "b", "string": "D", "fret": 14},
                {"op": "change", "note": "c", "string": "D", "fret": 12})
    assert note(both, "b").techniques == ("hammer_on",)
    assert note(both, "c").techniques == ("pull_off",)


def test_refingering_leaves_both_ends_of_a_legato_note_in_place() -> None:
    score = legato_score()
    assert not any(score.may_refinger(n) for n in score.notes if n.id in "abcdef")
    result = edit(score, {"op": "change", "note": "z", "pitch": 33, "origin": "own"})
    assert [n for n in result.score.notes if n.id != "z"] == [
        n for n in score.notes if n.id != "z"]


def test_pins_and_imported_rule_breaks_survive() -> None:
    score = legato_score()
    broken = replace(note(score, "b"), fret=5)  # An import's hammer-on downwards.
    imported = score.with_notes(broken if n.id == "b" else n for n in score.notes)
    kept, dropped = repair_legato(imported, list(imported.notes))
    assert dropped == [] and kept == list(imported.notes)
    pinned = score.with_notes(replace(n, pinned=True) if n.id == "b" else n for n in score.notes)
    moved = [replace(n, string=2) if n.id == "a" else n for n in pinned.notes]
    after, dropped = repair_legato(pinned, moved)
    assert dropped == [] and next(n for n in after if n.id == "b").techniques == ("hammer_on",)


def test_slide_paths_by_edit_follow_the_note() -> None:
    score = legato_score()
    shaped = edit(score, {"op": "change", "note": "z", "slide_to": 5,
                          "slide_path": [{"at": "b2:3.5", "fret": 3}]})
    z = note(shaped, "z")
    assert (z.slide_to, z.slide_path) == (5, ((0.5, 3),))
    retimed = edit(shaped.score, {"op": "change", "note": "z", "end": "b2:4.5"})
    assert note(retimed, "z").slide_path == ((0.5, 3),)
    moved = edit(shaped.score, {"op": "change", "note": "z", "string": "A", "fret": 1,
                                "pitch": 34})
    assert (note(moved, "z").slide_to, note(moved, "z").slide_path) == (3, ((0.5, 1),))
    replaced = edit(shaped.score, {"op": "change", "note": "z", "slide_to": 7})
    assert (note(replaced, "z").slide_to, note(replaced, "z").slide_path) == (7, ())
    cleared = edit(shaped.score, {"op": "change", "note": "z", "slide_path": []})
    assert (note(cleared, "z").slide_to, note(cleared, "z").slide_path) == (5, ())
    scoop = edit(score, {"op": "change", "note": "z", "slide_to": 3,
                         "slide_path": [{"at": 3.125, "fret": 5}, {"at": 3.25, "fret": 3}]})
    assert note(scoop, "z").slide_path == ((0.25, 5), (0.5, 3))
    failed = edit(score, {"op": "change", "note": "z", "slide_to": 5,
                          "slide_path": [{"at": 3.6, "fret": 4}]},
                  {"op": "change", "note": "z", "slide_path": [{"at": 3.2, "fret": 4}]},
                  {"op": "change", "note": "z", "slide_to": 3, "slide_path": []})
    assert [o.applied for o in failed.outcomes] == [False, False, False]


# Versions, snapshots and the check


def test_versions_and_the_check_snapshot_keep_every_detail(tmp_path: Path) -> None:
    beats = tuple(NativeBeat(i * 0.5, i % 4 == 0) for i in range(17))
    score = song_score(CHAIN, beats=beats)
    rows = encode_notes(score)
    assert decode_notes(json.loads(json.dumps(rows)), score) == score
    precheck.write_snapshot(tmp_path, score, 1, "v2-")
    assert precheck.read_snapshot(tmp_path).score == score
    # A snapshot written before slide paths still reads.
    document = json.loads((tmp_path / precheck.SNAPSHOT).read_text(encoding="utf-8"))
    document["notes"] = [row[:11] for row in document["notes"]]
    (tmp_path / precheck.SNAPSHOT).write_text(json.dumps(document), encoding="utf-8")
    old = precheck.read_snapshot(tmp_path).score
    assert note(old, "g").slide_path == () and note(old, "b").techniques == ("hammer_on",)
