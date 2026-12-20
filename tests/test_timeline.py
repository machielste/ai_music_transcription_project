"""Astra's read-only timeline lookups over the score's own beat grid.

The main grid copies ALL IS VANITY's beats around its one-beat bars 118
(242.540-243.160 s) and 125 (246.760-247.060 s) at their real times and bar
numbers, after 116 plain bars and a two-beat pickup.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_native_review import EADG, _private_guidance  # noqa: F401
from test_precheck import (  # noqa: F401
    REPAIRED,
    VANITY_118,
    lines_with,
    odd_project,
    odd_score,
    snapshot,
    tree,
)

from bass_transcriber.native_score import NativeBeat, NativeNote, NativeScore, sort_notes
from bass_transcriber.review import astra, precheck, timeline, whole_song
from bass_transcriber.review.native import NativeSongScore, view
from bass_transcriber.review.native_session import NativeSession
from bass_transcriber.review.precheck import OK, check_lines
from bass_transcriber.review.session import open_session
from bass_transcriber.review.timeline import Timeline

VANITY_BARS = (  # Bars 117 to 128 of the whole song, as detected.
    (241.38, 241.66, 241.96, 242.26), (242.54,), (243.16, 243.48),
    (243.76, 244.06, 244.36, 244.68), (244.96, 245.26), (245.56,), (245.86,),
    (246.16, 246.46), (246.76,), (247.06,), (247.34,), (247.64,),
)


def vanity_beats() -> tuple[NativeBeat, ...]:
    pickup = [NativeBeat(8.38, False), NativeBeat(8.88, False)]
    plain = [NativeBeat(round(9.38 + i * 0.5, 6), i % 4 == 0) for i in range(116 * 4)]
    real = [NativeBeat(t, i == 0) for bar in VANITY_BARS for i, t in enumerate(bar)]
    return tuple(pickup + plain + real + [NativeBeat(247.94, True), NativeBeat(248.24, False)])


VANITY_NOTES = (
    NativeNote("p1", 8.5, 8.8, 0, 0),  # A pickup, before bar 1.
    NativeNote("n764", 242.398326, 242.739636, 1, 7),  # Still ringing at 242.5.
    NativeNote("n765", 242.739636, 242.87616, 2, 12),
    NativeNote("n766", 242.87616, 243.149208, 3, 11),
    NativeNote("n767", 243.149208, 243.353994, 2, 12),
    NativeNote("n768", 243.353994, 243.490518, 2, 9),
    NativeNote("n769", 243.490518, 243.695304, 2, 12),
    NativeNote("s1", 246.76, 246.91, 2, 7, ("slap",), 9),
    NativeNote("c1", 247.06, 247.3, 0, 3), NativeNote("c2", 247.06, 247.3, 1, 5),
)


def vanity(beats: tuple[NativeBeat, ...] | None = None) -> NativeSongScore:
    return NativeSongScore.of(
        NativeScore(EADG, sort_notes(VANITY_NOTES), vanity_beats() if beats is None else beats),
        title="Vanity", recording_seconds=250.0, monophonic=True, flags={"s1": (True, True)})


@pytest.fixture
def song() -> Timeline:
    return Timeline(vanity(), 1)


# Seconds to score positions and back


def test_a_time_after_a_one_beat_bar_is_in_the_next_bar(song: Timeline) -> None:
    where = song.position_at(243.25)
    assert (where.bar, where.bar_beats, where.written) == (119, 2, "b119:1.281")
    assert where.beat_in_bar == pytest.approx(1.28125, abs=1e-12)
    assert where.beat == pytest.approx(472.28125)
    span = song.duration_between(242.54, 243.25)
    assert span.beats == pytest.approx(1.28125, abs=1e-12) and span.bar_lines == 1
    assert span.seconds == pytest.approx(0.71, abs=1e-12)
    assert song.describe_span(span) == (
        "242.540000 -> 243.250000 s: 0.710000 s = 1.28125 beats "
        "(b118:1 -> b119:1.281, 1 bar line crossed)")


@pytest.mark.parametrize("bar, beat, real", [(118, 2.28, "b119:1.28"), (125, 2.06, "b126:1.06"),
                                             (125, 2.32, "b126:1.32")])
def test_a_beat_past_a_one_beat_bar_is_outside_and_never_moved_in(
    song: Timeline, bar: int, beat: float, real: str,
) -> None:
    place = song.time_at(bar, beat)
    assert not place.inside and place.bar_beats == 1
    assert place.position.written == real and place.position.bar != bar
    assert place.reader_seconds is None and "rejected" in place.reader_note
    text = song.describe_point(f"b{bar}:{beat}")
    assert text.startswith(f"b{bar}:{beat} is OUTSIDE b{bar}: b{bar} has 1 beat, so its attacks "
                           "are from 1 to below 2")
    assert text.endswith(f"Write it in its own bar as {real}.")


def test_the_vanity_bars_in_detail(song: Timeline) -> None:
    assert song.time_at(118, 2.28).seconds == pytest.approx(243.2496, abs=1e-9)
    assert song.time_at(119, 1.28).seconds == pytest.approx(243.2496, abs=1e-9)
    assert song.time_at(125, 1.5).seconds == pytest.approx(246.91, abs=1e-9)
    assert song.duration_between(246.76, 247.06).beats == pytest.approx(1.0)
    assert song.duration_between(246.76, 247.34).bar_lines == 2
    rows = song.describe_bars(118, 119)
    assert rows == [
        "b118: beat 471 to 472 (1 beat), 242.540000 to 243.160000 s; beats start at 242.540000",
        "b119: beat 472 to 474 (2 beats), 243.160000 to 243.760000 s; beats start at "
        "243.160000 243.480000"]


@pytest.mark.parametrize("seconds, written", [
    (242.54, "b118:1"), (243.16, "b119:1"), (246.76, "b125:1"), (247.06, "b126:1"),
    (9.38, "b1:1"), (247.94, "b129:1")])
def test_exact_downbeats_are_beat_one_of_their_bar(
    song: Timeline, seconds: float, written: str,
) -> None:
    where = song.position_at(seconds)
    assert where.written == written and where.beat_in_bar == pytest.approx(1, abs=1e-12)
    bar = int(written[1:].split(":")[0])
    assert song.time_at(bar, 1).seconds == pytest.approx(seconds, abs=1e-9)
    assert song.time_at(bar - 1, song.time_at(bar - 1, 1).bar_beats + 1).inside is False


def test_round_trips_are_exact_across_uneven_beats(song: Timeline) -> None:
    rng = np.random.default_rng(11)
    for seconds in [*rng.uniform(8.0, 249.9, 400), *rng.uniform(241.3, 248.3, 400)]:
        where = song.position_at(float(seconds))
        assert where.bar is not None and where.beat_in_bar is not None and where.beat is not None
        back = song.time_at(where.bar, max(1.0, where.beat_in_bar))
        if where.beat_in_bar >= 1:
            assert back.seconds == pytest.approx(seconds, abs=1e-9) and back.inside
        assert song.seconds_of(f"beat{where.beat!r}") == pytest.approx(seconds, abs=1e-9)
        # The beats between any two times are the same however the bars fall.
        span = song.duration_between(241.5, max(241.5, float(seconds)))
        if seconds >= 241.5:
            assert span.beats == pytest.approx(where.beat - song.position_at(241.5).beat)


def test_sub_beat_positions_follow_each_beat_on_its_own(song: Timeline) -> None:
    # b119's beats last 0.32 and 0.28 s.
    assert song.time_at(119, 1.5).seconds == pytest.approx(243.32)
    assert song.time_at(119, 2.5).seconds == pytest.approx(243.62)
    assert song.duration_between(song.time_at(119, 1.5).seconds,
                                 song.time_at(119, 2.5).seconds).beats == pytest.approx(1.0)


def test_a_length_in_the_score_is_the_continuous_beat_difference(song: Timeline) -> None:
    score = song.score
    for note in score.notes:
        shown = view(score).split(f"#{note.id}")[0].rsplit(" ", 1)[1]
        length = float(shown.split("/")[1].split("[")[0].split(">")[0].rstrip("*"))
        beats = song.duration_between(note.start, note.end).beats
        assert beats is not None and round(beats, 3) == pytest.approx(length)


# What the score reader would do with a written position


def lines_with_bar(score: NativeSongScore, bar: int, extra: str) -> list[str]:
    return [f"{text} {extra}" if text.startswith(f"b{bar} ") else text
            for text in view(score).splitlines()]


def test_an_attack_near_an_existing_one_is_read_onto_it(song: Timeline) -> None:
    place = song.time_at(119, 1.6)  # 2 ms before n768's attack.
    assert place.inside and place.seconds == pytest.approx(243.352)
    assert place.reader_seconds == 243.353994 and place.reader_note == "the attack of #n768"
    assert "read as 243.353994 s, the attack of #n768 within 5 ms" in song.describe_point(
        "b119:1.6")
    outcome = check_lines(snapshot(song.score), lines_with_bar(song.score, 119, "1.6@G:5/0.25"))
    assert outcome.status == OK and outcome.rewrite is not None
    [new] = [n for n in outcome.rewrite.score.notes if n.id == "v2-1"]
    assert new.start == place.reader_seconds


def test_an_attack_in_the_open_keeps_its_exact_time(song: Timeline) -> None:
    place = song.time_at(119, 1.28)
    assert place.reader_seconds == pytest.approx(243.2496, abs=1e-9) and not place.reader_note
    outcome = check_lines(snapshot(song.score), lines_with_bar(song.score, 119, "1.28@G:5/0.2"))
    assert outcome.rewrite is not None
    [new] = [n for n in outcome.rewrite.score.notes if n.id == "v2-1"]
    assert new.start == pytest.approx(place.seconds, abs=1e-6)


def test_premonitions_late_attack_stays_in_its_bar() -> None:
    # Premonition of Summer's bars 253 and 254 (539.840, 541.000 s), here bars 2 and 3.
    times = (538.68, 539.26, 539.84, 540.42, 541.0, 541.58, 542.16, 542.74, 543.32)
    beats = tuple(NativeBeat(t, i % 2 == 0) for i, t in enumerate(times))
    notes = (NativeNote("a", 539.84, 540.2, 0, 3), NativeNote("b", 541.0, 541.4, 1, 5))
    song = Timeline(NativeSongScore.of(NativeScore(EADG, notes, beats), title="P",
                                       recording_seconds=545.0, monophonic=True))
    late = song.time_at(2, 2.996)
    assert late.inside and late.seconds == pytest.approx(540.99768, abs=1e-9)
    assert late.reader_seconds == pytest.approx(540.99768, abs=1e-9) and not late.reader_note
    assert song.position_at(540.99768).written == "b2:2.996"
    rounded = song.time_at(2, 2.9995)  # Mathematically inside; score.txt rounds it to b3:1.
    assert rounded.inside and rounded.position.written == "b3:1"
    assert rounded.reader_seconds is None and "outside b2" in rounded.reader_note
    assert not song.time_at(2, 3).inside and song.time_at(2, 3).position.written == "b3:1"
    outcome = check_lines(snapshot(song.score), lines_with_bar(song.score, 2, "2.996@D:5/0.002"))
    assert outcome.status == OK


# Pickups, fallbacks and the ends of the recording


def test_pickup_bars_and_times_before_the_first_beat(song: Timeline) -> None:
    pickup = song.position_at(8.5)
    assert (pickup.bar, pickup.written, pickup.extrapolated) == (0, "b0:3.24", False)
    early = song.position_at(1.0)
    assert early.extrapolated and early.bar is not None and early.bar < 0
    assert "beyond the beat markers" in song.describe_position(early)
    before = song.time_at(-4, 1)  # Bars before the pickup continue at bar 1's length.
    assert before.seconds == pytest.approx(-0.62) and before.reader_seconds is None
    assert "before the recording starts" in song.describe_point("b-4:1")


def test_the_end_of_the_recording_and_past_it(song: Timeline) -> None:
    last = song.position_at(250.0)
    assert last.extrapolated and not last.after_end
    past = song.position_at(260.0)
    assert past.after_end and "after the end of the recording (250.000000 s)" in \
        song.describe_position(past)
    assert song.time_at(140, 1).reader_seconds is None


def test_beats_without_bar_lines_use_continuous_beats() -> None:
    song = Timeline(vanity(tuple(replace(b, bar=False) for b in vanity_beats())))
    where = song.position_at(243.25)
    assert where.bar is None and where.beat == pytest.approx(472.28125)
    assert where.written == "beat 472.281"
    assert song.seconds_of("beat472.28125") == pytest.approx(243.25)
    assert song.duration_between(242.54, 243.25).bar_lines is None
    with pytest.raises(ValueError, match="no bars; give seconds or a continuous beat"):
        song.seconds_of("b118:1")
    rows, ok = song.run(["bars", "118"])
    assert not ok and "no bars" in rows[0]


def test_without_beats_everything_is_seconds() -> None:
    song = Timeline(vanity(()))
    where = song.position_at(243.25)
    assert (where.beat, where.bar, where.written) == (None, None, "243.250")
    span = song.duration_between(242.54, 243.25)
    assert span.beats is None and song.describe_span(span) == (
        "242.540000 -> 243.250000 s: 0.710000 s")
    for point in ("b1:1", "beat3"):
        with pytest.raises(ValueError, match="no beats|no bars"):
            song.seconds_of(point)


# Notes


def test_notes_between_two_times_with_ringing_ones(song: Timeline) -> None:
    found = song.notes_between(242.5, 243.353994)
    assert [n.id for n in found.ringing] == ["n764"]
    assert [n.id for n in found.attacks] == ["n765", "n766", "n767"]  # The end is excluded.
    rows = song.describe_notes(found)
    assert rows[1] == ("  rings in: b117 4.494@A:7/0.828#n764  242.398326-242.739636 s "
                       "beat 470.494-471.322  E2")
    assert song.notes_between(243.353994, 243.353994).attacks == ()
    pinned = song.describe_notes(song.notes_between(246.7, 246.8))[1]
    assert pinned == "  b125 1@D:7/0.5[S]>9*#s1  246.760000-246.910000 s beat 484-484.5  A2"


def test_long_lists_stop_between_attacks_and_say_how_to_continue(song: Timeline) -> None:
    found = song.notes_between(0, 250, limit=8)
    assert [n.id for n in found.attacks][-1] == "s1"  # Not between c1 and c2.
    assert found.more == 2 and found.next_start == 247.06
    assert song.describe_notes(found)[-1] == (
        "  TRUNCATED: 2 more; for the rest ask: notes 247.060000 250.000000")
    rest = song.notes_between(247.06, 250, limit=8)
    assert [n.id for n in rest.attacks] == ["c1", "c2"] and not rest.more
    dense = Timeline(odd_score(tuple(NativeNote(f"d{i}", round(0.4 + i * 0.1, 6),
                                                round(0.45 + i * 0.1, 6), i % 4, 2)
                                     for i in range(100))))
    seen: list[str] = []
    start: float | None = 0.0
    while start is not None:
        part = dense.notes_between(start, 12.0)
        assert len(part.attacks) <= timeline.MAX_NOTES
        seen += [n.id for n in part.attacks]
        start = part.next_start
    assert seen == [f"d{i}" for i in range(100)]


def test_notes_near_a_time(song: Timeline) -> None:
    rows = song.describe_near("243.25")
    assert rows[0] == "near 243.25 (243.250000 s):"
    assert [row.split("#")[1].split()[0] for row in rows[1:]] == ["n766", "n767", "n768", "n769"]
    assert rows[2].startswith("  -100.8 ms sounding: b118 1.983@D:12/")
    far = song.describe_near("100")  # The nearest attacks, however far away.
    assert [row.split("#")[1].split()[0] for row in far[1:]] == ["p1", "n764", "n765"]
    assert Timeline(vanity()).describe_near("0")[1].startswith("  +8500.0 ms: b0 3.24@E:0/")


# Inputs and the command line


@pytest.mark.parametrize("point, seconds", [
    ("243.25", 243.25), ("243.25s", 243.25), ("4:03.25", 243.25), (243.25, 243.25),
    ("B119:1.28", 243.2496), ("beat 472.28", 243.2496), ("beat472.28", 243.2496)])
def test_points(song: Timeline, point: object, seconds: float) -> None:
    assert song.seconds_of(point) == pytest.approx(seconds, abs=1e-9)


@pytest.mark.parametrize("point, message", [
    ("abc", "is not a point"), ("-1", "is not a point"), ("nan", "is not a point"),
    (float("nan"), "is not a time"), (-0.5, "is not a time"), ("4:75", "below 60"),
    ("b12:0.5", "count from 1"), ("b12", "is not a point"), (True, "is not a point")])
def test_invalid_points(song: Timeline, point: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        song.seconds_of(point)


def test_one_command_answers_many_queries_and_reports_each_error(song: Timeline) -> None:
    rows, ok = song.run(["at", "243.25", "b118:2.28", "span", "242.54", "243.25", "246.76",
                         "247.06", "notes", "243", "242", "bars", "118", "124", "frob", "1",
                         "near", "243.25", "span", "1"])
    assert not ok
    assert rows[0].startswith("243.25 = 243.250000 s (4:03.250) = b119:1.281 (beat 1.28125 of "
                              "b119, which has 2 beats) = beat 472.28125")
    assert rows[1].startswith("b118:2.28 is OUTSIDE b118")
    assert rows[3].startswith("246.760000 -> 247.060000 s: 0.300000 s = 1 beats")
    assert "ERROR in notes 243 242: the end comes before the start" in rows
    assert sum(row.startswith("b1") and ": beat" in row for row in rows) == 7
    assert "ERROR in frob 1: unknown query; use at, bars, near, notes, span" in rows
    assert rows[-1] == "ERROR in span 1: give a start and an end, or several such pairs"
    assert any(row.startswith("near 243.25") for row in rows)
    assert song.run([]) == (["no query given; see --help"], False)
    assert not song.run(["bars", "1", "40"])[1]


def run_command(folder: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """As Astra runs it: isolated, in the job folder."""
    return subprocess.run([sys.executable, "-I", "-B", "-m", "bass_transcriber.review.timeline",
                           *arguments], cwd=folder, capture_output=True, text=True,
                          encoding="utf-8", timeout=120, check=False)


def test_the_command_reads_the_snapshot_and_changes_nothing(tmp_path: Path) -> None:
    precheck.write_snapshot(tmp_path, vanity(), 3, "v4-")
    (tmp_path / "score.txt").write_text("b118 | nonsense the lookups must not read\n",
                                        encoding="utf-8")
    (tmp_path / "math.py").write_text("raise SystemExit('the job folder was imported')\n",
                                      encoding="utf-8")
    before = tree(tmp_path)
    done = run_command(tmp_path, "at", "243.25", "b118:2.28", "span", "242.54", "243.25",
                       "notes", "242.5", "244", "near", "243.25", "bars", "117", "120")
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert lines[0].startswith("Starting score (check-base.json, version 3); your edits in "
                               "score.txt are not read.")
    assert "= b119:1.281" in lines[1] and "OUTSIDE b118" in lines[2]
    assert "1.28125 beats" in lines[3] and len(done.stdout) < 4000
    assert tree(tmp_path) == before
    assert str(tmp_path) not in done.stdout
    failed = run_command(tmp_path, "at", "b0:0")
    assert failed.returncode == 2 and "ERROR in at b0:0: beats in a bar count from 1" in \
        failed.stdout


def test_the_command_without_a_snapshot_help_and_another_folder(tmp_path: Path) -> None:
    missing = run_command(tmp_path, "at", "1")
    assert missing.returncode == 2 and missing.stdout.startswith("TIMELINE UNAVAILABLE")
    assert run_command(tmp_path, "--help").stdout.startswith("Read-only timeline lookups")
    job = tmp_path / "job"
    job.mkdir()
    precheck.write_snapshot(job, vanity(), 1, "v2-")
    other = run_command(tmp_path, "--folder", str(job), "at", "242.54")
    assert other.returncode == 0 and "b118:1" in other.stdout
    assert timeline.main(["--folder"]) == 2


def test_the_lookups_ship_inside_the_package() -> None:
    import importlib.util

    spec = importlib.util.find_spec("bass_transcriber.review.timeline")
    assert spec is not None and spec.origin is not None
    assert Path(spec.origin).parent == Path(whole_song.__file__).parent


def test_the_task_shows_a_command_that_works() -> None:
    instructions = astra.task(sys.executable, True)
    command = astra.timeline_command(sys.executable)
    assert command in instructions and "-I -B -m bass_transcriber.review.timeline" in command
    assert astra.check_command(sys.executable) in instructions
    assert "not proof of what is played" in instructions
    assert instructions.index(command) < instructions.index(astra.check_command(sys.executable))
    rows, ok = Timeline(vanity()).run(astra.TIMELINE_EXAMPLE.split())
    assert ok, rows


# A built-in job with a mocked Astra that uses the lookups, then the check


def test_a_mocked_pass_uses_the_lookups_then_the_check(odd_project: Path) -> None:  # noqa: F811
    session = open_session(odd_project)
    assert isinstance(session, NativeSession)
    before = tree(session.root.parent)
    seen: dict[str, Any] = {}

    def fake(folder: Path, instructions: str, progress: Any) -> dict[str, Any]:
        assert astra.timeline_command(sys.executable) in instructions
        files = tree(folder)
        # Bar 2 has one beat: the first answer's 2.28 is really bar 3, beat 1.28.
        lookup = run_command(folder, "at", "b2:2.28", "b3:1.28", "span", "2.8", "3.568")
        assert lookup.returncode == 0, lookup.stderr
        assert "Write it in its own bar as b3:1.28." in lookup.stdout
        assert "0.768000 s = 1.28 beats (b2:1 -> b3:1.28, 1 bar line crossed)" in lookup.stdout
        assert tree(folder) == files
        seen["seconds"] = float(lookup.stdout.splitlines()[2].split(" = ")[1].split()[0])
        b3 = next(t for t in view(session.version_score(1)).splitlines() if t.startswith("b3 "))
        (folder / "score.txt").write_text("\n".join(lines_with(
            session.version_score(1), f"{b3} 1.28@G:7/0.25")) + "\n", encoding="utf-8")
        check = subprocess.run([sys.executable, "-I", "-B", "-m",
                                "bass_transcriber.review.precheck"], cwd=folder,
                               capture_output=True, text=True, encoding="utf-8", timeout=120,
                               check=False)
        assert check.returncode == OK and check.stdout.startswith("CHECK OK"), check.stdout
        return {"summary": "Moved the late attack into its own bar"}

    result = whole_song.overhaul(session, 1, agent="astra", runner=fake)
    assert result["state"] == "done" and not result["rejected_lines"]
    [new] = [n for n in session.version_score(2).notes if n.id == "v2-1"]
    assert new.start == pytest.approx(seen["seconds"], abs=1e-6) == pytest.approx(3.568)
    after = tree(session.root.parent)
    assert {k: v for k, v in after.items() if k in before} == before
    job = next((session.root / "jobs").iterdir())
    assert json.loads((job / precheck.SNAPSHOT).read_text(encoding="utf-8"))["base_version"] == 1
    assert check_lines(snapshot(odd_score()), lines_with(odd_score(), VANITY_118)).status != OK
    assert check_lines(snapshot(odd_score()), lines_with(odd_score(), REPAIRED)).status == OK
