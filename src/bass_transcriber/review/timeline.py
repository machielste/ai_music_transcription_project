"""Read-only timeline lookups for an Astra pass: recording seconds and score positions.

Reads ``check-base.json``, the exact starting score of the job (see
:mod:`bass_transcriber.review.precheck`), and answers with the score's own beat
grid. It never reads ``score.txt``, writes nothing, takes no lock and calls
nothing. Run it in the job folder with any number of queries::

    python -I -B -m bass_transcriber.review.timeline [--folder DIR] QUERY [QUERY ...]

Queries:
  at POINT [POINT ...]   where each point falls: seconds, bar:beat, continuous beat
  span POINT POINT [...] seconds and beats from the first point to the second, per pair
  notes POINT POINT      notes attacked from the first point up to, not including,
                         the second, and notes still ringing at the first
  near POINT [POINT ...] notes sounding at a point and the attacks just around it
  bars BAR [BAR]         bars with their continuous beats and each beat's start

A POINT is seconds on the recording (243.25, 243.25s or 4:03.25), a bar position
(b119:1.28, beat 1.28 of bar 119) or a continuous beat (beat487.28).

Conventions:
- Seconds are times on the original recording from 0:00, printed to the
  microsecond, as the project stores them.
- The continuous beat counts beat markers across bars: beat 1 is the first
  detected beat marker of the recording and each marker adds one. Between two
  markers time runs evenly; before the first and after the last marker the
  first or last beat's length continues. A note's /length in score.txt is the
  difference of these beats, so "span" gives it across short or uneven bars.
- Bar 1 starts at the first downbeat; earlier pickup beats are bars 0, -1 ...
  Beat 1 is the bar line. A bar of k beats holds attacks from 1 to below k+1.
  A point in score.txt's spelling (b119:1.281) is the bar and its beat rounded
  to three decimals, so a time within 0.0005 beats before a bar line is named
  as beat 1 of the next bar, as score.txt does.
- "at bN:x" gives the exact time of that position. The score reader may then
  place a written attack on an existing attack or beat marker within 5 ms; the
  line says so when it would. A position past the end of its bar is reported as
  outside, with where it really falls, and is never moved into the bar.
- Lookups describe the starting score, not your edits. Detected beats and bar
  lines are fixed coordinates for writing positions, not proof of the music.
  The score check (precheck) decides what publishing would accept.
"""

from __future__ import annotations

import bisect
import math
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from bass_transcriber.native_score import MAX_SECONDS
from bass_transcriber.review import precheck
from bass_transcriber.review.native import NativeSongScore, label, token
from bass_transcriber.review.rewrite import _start_seconds
from bass_transcriber.review.score import ScoreNote, pitch_name

MAX_NOTES = 40  # Per "notes" query; the rest is one more query away.
MAX_BARS = 32
NEAR_ATTACKS = 2  # Attack times shown on each side of a "near" point.
_EXACT = 1e-6  # Below this, two times are the same (the project stores microseconds).
_BAR = re.compile(r"b(-?\d+):(\d+(?:\.\d+)?)")
_BEAT = re.compile(r"beat\s*(-?\d+(?:\.\d+)?)")
_SECONDS = re.compile(r"(\d+(?:\.\d+)?)s?")
_CLOCK = re.compile(r"(\d+):(\d{1,2}(?:\.\d+)?)")
_INTEGER = re.compile(r"-?\d+")
QUERIES = {"at", "span", "notes", "near", "bars"}


@dataclass(frozen=True)
class Position:
    """Where a time falls in the score's coordinates."""

    seconds: float
    beat: float | None  # Continuous beat, 1 at the first beat marker; None without beats.
    bar: int | None  # None without bar lines.
    beat_in_bar: float | None  # Exact, from 1 at the bar line.
    bar_beats: int | None
    written: str  # As score.txt spells an attack there: "b119:1.281", "beat 17.5" or "12.345".
    extrapolated: bool  # Before the first or after the last beat marker.
    after_end: bool  # After the end of the recording.


@dataclass(frozen=True)
class Placement:
    """The time of a bar position, and whether an attack written there stays in that bar."""

    bar: int
    beat: float
    seconds: float  # Exact, without any snapping.
    bar_beats: int
    bar_seconds: tuple[float, float]  # Where the bar starts and the next one starts.
    inside: bool  # 1 <= beat < bar_beats + 1.
    position: Position  # Where the exact time actually falls.
    reader_seconds: float | None  # Where the score reader would put such an attack.
    reader_note: str  # What it snaps to, or why it would refuse the attack.


@dataclass(frozen=True)
class Span:
    start: Position
    end: Position
    seconds: float
    beats: float | None
    bar_lines: int | None  # Downbeats after the start, up to and including the end.


@dataclass(frozen=True)
class NoteList:
    start: float
    end: float
    attacks: tuple[ScoreNote, ...]  # Attacked in [start, end), at most the limit.
    ringing: tuple[ScoreNote, ...]  # Attacked before start and still sounding at it.
    more: int  # Attacks left out after the limit.
    next_start: float | None  # Ask again from here for the rest.


class Timeline:
    """Lookups over one score's beat grid and notes. Nothing here changes anything."""

    def __init__(self, score: NativeSongScore, base_version: int | None = None) -> None:
        self.score = score
        self.grid = score.grid
        self.base_version = base_version
        self._notes = sorted(score.notes, key=lambda n: (n.start, n.pitch, n.string, n.id))
        self._starts = [note.start for note in self._notes]

    @classmethod
    def load(cls, folder: Path | str = ".") -> Timeline:
        """The starting score of an Astra job, from its ``check-base.json``."""
        snapshot = precheck.read_snapshot(Path(folder))
        return cls(snapshot.score, snapshot.base_version)

    # Points

    def seconds_of(self, point: object) -> float:
        """Exact seconds for seconds, ``"m:ss.s"``, ``"b119:1.28"`` or ``"beat487.28"``.

        A bar position past its bar keeps its real time; use :meth:`time_at` to see that.
        """
        if isinstance(point, int | float) and not isinstance(point, bool):
            return _checked_seconds(float(point))
        text = str(point).strip().lower()
        if match := _BAR.fullmatch(text):
            return self.time_at(int(match[1]), float(match[2])).seconds
        if match := _BEAT.fullmatch(text):
            if not self.grid.has_beats:
                raise ValueError("this song has no beats; give seconds")
            return self.grid.seconds_at(float(match[1]) - 1)
        if match := _SECONDS.fullmatch(text):
            return _checked_seconds(float(match[1]))
        if match := _CLOCK.fullmatch(text):
            if float(match[2]) >= 60:
                raise ValueError(f"{point!r}: seconds of a clock time stay below 60")
            return _checked_seconds(int(match[1]) * 60 + float(match[2]))
        raise ValueError(f"{point!r} is not a point; use seconds (243.25), m:ss (4:03.25), "
                         "a bar position (b119:1.28) or a continuous beat (beat487.28)")

    def position_at(self, seconds: float) -> Position:
        """Where a time on the recording falls in the score."""
        return self._position(_checked_seconds(seconds))

    def _position(self, seconds: float) -> Position:
        grid, after_end = self.grid, seconds > self.score.duration_seconds
        if not grid.has_beats:
            return Position(seconds, None, None, None, None, f"{seconds:.3f}", False, after_end)
        index = grid.beat_at(seconds)
        outside = not grid.times[0] <= seconds <= grid.times[-1]
        if not grid.has_bars:
            return Position(seconds, index + 1, None, None, None, f"beat {_short(index + 1)}",
                            outside, after_end)
        bar, shown = grid.bar_at(index)  # Rounded as score.txt rounds, so the same bar.
        first = grid.bar_start(bar)
        return Position(seconds, index + 1, bar, index - first + 1, grid.bar_start(bar + 1) - first,
                        f"b{bar}:{_short(shown)}", outside, after_end)

    def time_at(self, bar: int, beat: float) -> Placement:
        """The exact time of beat ``beat`` (from 1) in ``bar``, and what the reader makes of it."""
        grid = self.grid
        if not grid.has_bars:
            raise ValueError("this song has no bars; give seconds" + (
                " or a continuous beat such as beat17" if grid.has_beats else ""))
        if not math.isfinite(beat) or beat < 1:
            raise ValueError("beats in a bar count from 1")
        first, after = grid.bar_start(bar), grid.bar_start(bar + 1)
        seconds = grid.seconds_at(first + beat - 1)
        reader, why = self._reader(bar, beat, seconds)
        return Placement(bar, beat, seconds, after - first,
                         (grid.seconds_at(first), grid.seconds_at(after)),
                         beat < after - first + 1, self._position(seconds), reader, why)

    def _reader(self, bar: int, beat: float, seconds: float) -> tuple[float | None, str]:
        """Where the whole-song reader would put a new attack written as this position."""
        if seconds < 0:
            return None, "before the recording starts"
        start = _start_seconds(self.score, bar, repr(beat))
        if self.score.bar_of(start) != bar:
            return None, f"outside b{bar}, so the line would be rejected"
        if start > self.score.duration_seconds:
            return None, "after the end of the recording, so the line would be rejected"
        if abs(start - seconds) <= _EXACT:
            return start, ""
        index = bisect.bisect_left(self._starts, start - 1e-9)
        if index < len(self._starts) and abs(self._starts[index] - start) <= 1e-9:
            return start, f"the attack of #{self._notes[index].id}"
        return start, "a beat marker"

    # Durations and notes

    def duration_between(self, start: float, end: float) -> Span:
        """Seconds and continuous beats from ``start`` to ``end``, across any bar lines."""
        first, last = self._position(start), self._position(end)
        if end < start:
            raise ValueError("the end comes before the start")
        beats = None if first.beat is None or last.beat is None else last.beat - first.beat
        lines = None if first.bar is None or last.bar is None else last.bar - first.bar
        return Span(first, last, end - start, beats, lines)

    def notes_between(self, start: float, end: float, limit: int = MAX_NOTES) -> NoteList:
        """Notes attacked in [start, end), and notes attacked earlier still ringing at start."""
        if end < start:
            raise ValueError("the end comes before the start")
        low = bisect.bisect_left(self._starts, start)
        high = bisect.bisect_left(self._starts, end)
        ringing = tuple(n for n in self._notes[:low] if n.end > start)
        cut = high
        if high - low > limit:  # Never split notes that start together.
            cut = low + limit
            while cut > low + 1 and self._starts[cut] == self._starts[cut - 1]:
                cut -= 1
        attacks = tuple(self._notes[low:cut])
        return NoteList(start, end, attacks, ringing, high - cut,
                        self._starts[cut] if cut < high else None)

    def notes_near(self, seconds: float) -> tuple[ScoreNote, ...]:
        """Notes sounding at a time, and the attacks at the nearest times on each side."""
        index = bisect.bisect_left(self._starts, seconds)
        before = sorted(set(self._starts[:index]))[-NEAR_ATTACKS:]
        after = sorted(set(self._starts[index:index + 16]))[:NEAR_ATTACKS]
        times = set(before) | set(after)
        return tuple(n for n in self._notes
                     if n.start in times or n.start <= seconds < n.end)

    def bar_rows(self, first: int, last: int) -> list[tuple[int, list[float], float, float]]:
        """For each bar: its number, each beat's start, its end and its first continuous beat."""
        if not self.grid.has_bars:
            raise ValueError("this song has no bars; use at, span and notes with seconds or beats")
        if last < first:
            raise ValueError("the last bar comes before the first")
        if last - first >= MAX_BARS:
            raise ValueError(f"ask for at most {MAX_BARS} bars at a time")
        rows = []
        for bar in range(first, last + 1):
            start, after = self.grid.bar_start(bar), self.grid.bar_start(bar + 1)
            rows.append((bar, [self.grid.seconds_at(b) for b in range(start, after)],
                         self.grid.seconds_at(after), float(start + 1)))
        return rows

    # Text, as the command prints it

    def describe_point(self, point: str) -> str:
        text = point.strip().lower()
        if match := _BAR.fullmatch(text):
            return self.describe_placement(self.time_at(int(match[1]), float(match[2])), point)
        return f"{point} = {self.describe_position(self._position(self.seconds_of(point)))}"

    def describe_position(self, where: Position) -> str:
        parts = [f"{_seconds(where.seconds)} s ({_clock(where.seconds)})"]
        if where.bar is not None:
            assert where.beat_in_bar is not None and where.bar_beats is not None
            beats = f"{where.bar_beats} beat{'s' * (where.bar_beats != 1)}"
            parts.append(f"{where.written} (beat {_short(where.beat_in_bar, 6)} of b{where.bar}, "
                         f"which has {beats})")
        if where.beat is not None:
            parts.append(f"beat {_short(where.beat, 6)}")
        if where.bar is None:
            parts.append(f'written "{where.written}"')
        line = " = ".join(parts)
        if where.extrapolated:
            line += "; beyond the beat markers, where the nearest beat's length continues"
        if where.seconds < 0:
            line += "; before the recording starts"
        if where.after_end:
            line += f"; after the end of the recording ({_seconds(self.score.duration_seconds)} s)"
        return line

    def describe_placement(self, place: Placement, point: str) -> str:
        span = (f"b{place.bar} has {place.bar_beats} beat{'s' * (place.bar_beats != 1)}, so its "
                f"attacks are from 1 to below {place.bar_beats + 1} "
                f"({_seconds(place.bar_seconds[0])}-{_seconds(place.bar_seconds[1])} s)")
        where = self.describe_position(place.position)
        if not place.inside:
            return (f"{point} is OUTSIDE b{place.bar}: {span}. It falls at {where}. "
                    f"Write it in its own bar as {place.position.written}.")
        line = f"{point} = {where}"
        if place.reader_seconds is None:
            return f"{line}. The score reader would refuse an attack there: {place.reader_note}."
        if place.reader_note:
            line += (f". A new attack written there is read as {_seconds(place.reader_seconds)} s, "
                     f"{place.reader_note} within 5 ms")
        return line

    def describe_span(self, span: Span) -> str:
        line = (f"{_seconds(span.start.seconds)} -> {_seconds(span.end.seconds)} s: "
                f"{_seconds(span.seconds)} s")
        if span.beats is not None:
            line += f" = {_short(span.beats, 6)} beats"
        if span.bar_lines is not None:
            line += (f" ({span.start.written} -> {span.end.written}, {span.bar_lines} bar "
                     f"line{'s' * (span.bar_lines != 1)} crossed)")
        elif span.beats is not None:
            line += f" ({span.start.written} -> {span.end.written})"
        return line

    def describe_note(self, note: ScoreNote) -> str:
        times = f"{_seconds(note.start)}-{_seconds(note.end)} s"
        beats = ""
        if self.grid.has_beats:
            beats = (f" beat {_short(self.grid.beat_at(note.start) + 1, 4)}-"
                     f"{_short(self.grid.beat_at(note.end) + 1, 4)}")
        return (f"{label(self.score, self.score.bar_of(note.start))} {token(self.score, note)}  "
                f"{times}{beats}  {pitch_name(note.pitch)}")

    def describe_notes(self, found: NoteList) -> list[str]:
        head = (f"notes {_seconds(found.start)} to {_seconds(found.end)} s: "
                f"{len(found.attacks) + found.more} attack"
                f"{'s' * (len(found.attacks) + found.more != 1)} from the first time up to, not "
                "including, the second")
        rows = [head]
        rows += [f"  rings in: {self.describe_note(note)}" for note in found.ringing]
        rows += [f"  {self.describe_note(note)}" for note in found.attacks]
        if found.more:
            assert found.next_start is not None
            rows.append(f"  TRUNCATED: {found.more} more; for the rest ask: notes "
                        f"{_seconds(found.next_start)} {_seconds(found.end)}")
        return rows

    def describe_near(self, point: str) -> list[str]:
        seconds = self.seconds_of(point)
        rows = [f"near {point} ({_seconds(seconds)} s):"]
        for note in self.notes_near(seconds):
            offset = (note.start - seconds) * 1000
            sounding = " sounding" if note.start <= seconds < note.end else ""
            rows.append(f"  {offset:+.1f} ms{sounding}: {self.describe_note(note)}")
        return rows

    def describe_bars(self, first: int, last: int) -> list[str]:
        rows = []
        for bar, starts, end, beat in self.bar_rows(first, last):
            count = len(starts)
            rows.append(f"b{bar}: beat {_short(beat)} to {_short(beat + count)} ({count} beat"
                        f"{'s' * (count != 1)}), {_seconds(starts[0])} to {_seconds(end)} s; "
                        f"beats start at {' '.join(_seconds(t) for t in starts)}")
        return rows

    def run(self, arguments: Sequence[str]) -> tuple[list[str], bool]:
        """Answer every query in a command line; also the errors. Returns lines and success."""
        rows, ok, items = [], True, list(arguments)
        if not items:
            return ["no query given; see --help"], False
        while items:
            word = items.pop(0)
            taken = _take(word, items)
            try:
                rows += self._answer(word, taken)
            except ValueError as error:
                ok = False
                rows.append(f"ERROR in {' '.join([word, *taken])}: {error}")
        return rows, ok

    def _answer(self, word: str, values: list[str]) -> list[str]:
        if word not in QUERIES:
            raise ValueError(f"unknown query; use {', '.join(sorted(QUERIES))}")
        if word in ("at", "near"):
            if not values:
                raise ValueError("give at least one point")
            if word == "at":
                return [self.describe_point(value) for value in values]
            return [row for value in values for row in self.describe_near(value)]
        if word == "bars":
            if len(values) not in (1, 2):
                raise ValueError("give a bar, or a first and last bar")
            numbers = [int(value.lstrip("b")) for value in values]
            return self.describe_bars(numbers[0], numbers[-1])
        if word == "span":
            if not values or len(values) % 2:
                raise ValueError("give a start and an end, or several such pairs")
            times = [self.seconds_of(value) for value in values]
            return [self.describe_span(self.duration_between(start, end))
                    for start, end in zip(times[::2], times[1::2], strict=True)]
        if len(values) != 2:
            raise ValueError("give a start and an end")
        start, end = (self.seconds_of(value) for value in values)
        return self.describe_notes(self.notes_between(start, end))


def _take(word: str, items: list[str]) -> list[str]:
    """The arguments of one query: up to the next query word, at most two for notes and bars."""
    taken: list[str] = []
    limit = {"notes": 2, "bars": 2}.get(word)
    while items and items[0].lower() not in QUERIES and (limit is None or len(taken) < limit):
        if word == "bars" and not _INTEGER.fullmatch(items[0].lstrip("b")):
            break
        taken.append(items.pop(0))
    return taken


def _checked_seconds(seconds: float) -> float:
    if not math.isfinite(seconds) or not 0 <= seconds <= MAX_SECONDS:
        raise ValueError(f"{seconds!r} is not a time on the recording; give seconds from 0")
    return seconds


def _seconds(seconds: float) -> str:
    """Full precision: microseconds, or every digit when a time has more."""
    if abs(round(seconds, 6) - seconds) < 1e-9:
        return f"{round(seconds, 6) + 0.0:.6f}"
    return repr(seconds)


def _short(value: float, decimals: int = 3) -> str:
    return f"{round(value, decimals) + 0.0:.{decimals}f}".rstrip("0").rstrip(".")


def _clock(seconds: float) -> str:
    sign, seconds = ("-" if seconds < 0 else ""), abs(seconds)
    minutes, rest = divmod(round(seconds, 3), 60)
    return f"{sign}{int(minutes)}:{rest:06.3f}"


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if any(a in ("-h", "--help") for a in arguments):
        print(__doc__)
        return 0
    folder = Path(".")
    if arguments[:1] == ["--folder"]:
        if len(arguments) < 2:
            print("--folder needs a folder")
            return 2
        folder, arguments = Path(arguments[1]), arguments[2:]
    try:
        timeline = Timeline.load(folder)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"TIMELINE UNAVAILABLE - {precheck.SNAPSHOT} cannot be read ({error}).")
        return 2
    rows, ok = timeline.run(arguments)
    version = f", version {timeline.base_version}" if timeline.base_version else ""
    head = (f"Starting score ({precheck.SNAPSHOT}{version}); your edits in score.txt are not "
            "read. Seconds are recording time; beat N counts beats across bars from the first "
            "beat marker.")
    sys.stdout.write("\n".join([head, *rows]) + "\n")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
