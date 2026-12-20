"""Native ``.basstab`` scores as review passes see and edit them.

Note positions are seconds on the recording, so nothing is rounded to a grid.
Beats and bars are a way to talk about those seconds: the view shows them, and
an edit may name a position as ``b12:2.5`` (bar 12, halfway between beats 2 and
3). A field that an edit leaves out keeps its exact value.

Bar 1 starts at the first downbeat. Earlier notes are in bar 0, -1 and so on.
Without downbeats, positions are plain beat numbers; without beats, seconds.
"""

from __future__ import annotations

import bisect
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import groupby, pairwise
from typing import Any

from bass_transcriber.native_score import (
    LEGATO,
    LEGATO_GAP,
    MAX_FRET,
    MAX_SECONDS,
    TIME_DECIMALS,
    NativeBeat,
    NativeNote,
    NativeScore,
    parse_score,
    score_payload,
    sort_notes,
)
from bass_transcriber.review.score import NOTE_NAMES, ReviewScore, ScoreNote, pitch_name

BEATS_PER_LINE = 4  # Of the view, when the recording has beats but no downbeats.
SECONDS_PER_LINE = 5  # When it has no beats at all.
SLOTS_PER_BEAT = 8  # The fingering optimizer thinks in 32nd notes.
# A musical position this close to an existing attack or beat means that one.
SNAP_SECONDS = 0.005
# Seconds are shown with three decimals; a time read there means the exact one.
SHOWN_SECONDS = 0.0006
LANDING_SECONDS = 0.1
TECHNIQUE_MARKS = {
    "slap": "S", "pop": "P", "ghost": "X", "harmonic": "H",
    "pinch_harmonic": "A", "palm_mute": "M", "bend": "B",
}
# Hammer-ons and pull-offs come before a note's beat, as "h" and "p" between two
# frets do in tab, so H and P keep meaning harmonic and pop inside the brackets.
LEGATO_PREFIXES = {"hammer_on": "h", "pull_off": "p"}
_BAR_POSITION = re.compile(r"b(-?\d+):(\d+(?:\.\d+)?)")
_BEAT_POSITION = re.compile(r"beat\s*(\d+(?:\.\d+)?)")
_SECONDS = re.compile(r"(\d+(?:\.\d+)?)\s*s?")


@dataclass(frozen=True, slots=True)
class BeatGrid:
    """Beats as a ruler over the recording; it continues evenly past both ends."""

    times: tuple[float, ...]
    downbeats: tuple[int, ...]  # Indexes into ``times``.

    @classmethod
    def of(cls, beats: Sequence[NativeBeat]) -> BeatGrid:
        return cls(tuple(beat.time for beat in beats),
                   tuple(index for index, beat in enumerate(beats) if beat.bar))

    @property
    def has_beats(self) -> bool:
        return len(self.times) >= 2

    @property
    def has_bars(self) -> bool:
        return self.has_beats and bool(self.downbeats)

    def beat_at(self, seconds: float) -> float:
        """Fractional beat index at a time."""
        index = min(max(bisect.bisect_right(self.times, seconds) - 1, 0), len(self.times) - 2)
        start, end = self.times[index], self.times[index + 1]
        return index + (seconds - start) / (end - start)

    def seconds_at(self, beat: float) -> float:
        index = min(max(math.floor(beat), 0), len(self.times) - 2)
        start, end = self.times[index], self.times[index + 1]
        return start + (beat - index) * (end - start)

    def bar_start(self, bar: int) -> int:
        """Beat index where a bar begins, also for bars outside the detected ones."""
        first, last = self.downbeats[0], self.downbeats[-1]
        if bar < 1:
            return first - (1 - bar) * self._beats_between(0)
        if bar > len(self.downbeats):
            return last + (bar - len(self.downbeats)) * self._beats_between(-1)
        return self.downbeats[bar - 1]

    def bar_at(self, beat: float) -> tuple[int, float]:
        """The bar holding a beat index, and the beat within that bar, both from 1."""
        beat = round(beat, 3)
        first, last = self.downbeats[0], self.downbeats[-1]
        if beat < first:
            bar = 1 - math.ceil((first - beat) / self._beats_between(0))
        elif beat >= last:
            bar = len(self.downbeats) + math.floor((beat - last) / self._beats_between(-1))
        else:
            bar = bisect.bisect_right(self.downbeats, beat)
        return bar, beat - self.bar_start(bar) + 1

    def _beats_between(self, end: int) -> int:
        """Beats per bar at the start (0) or end (-1) of the recording."""
        if len(self.downbeats) < 2:
            return 4
        pair = self.downbeats[:2] if end == 0 else self.downbeats[-2:]
        return pair[1] - pair[0]


@dataclass(frozen=True)
class NativeSongScore(ReviewScore):
    """A native score in review: seconds for time, Guitar Pro numbers for strings.

    ``monophonic`` marks a transcribed bass line, where a new attack ends the
    note before it. Imported charts keep each string's own sustains.
    """

    title: str
    strings: tuple[tuple[int, int], ...]
    beats: tuple[NativeBeat, ...]
    recording_seconds: float
    monophonic: bool
    notes: tuple[ScoreNote, ...]
    grid: BeatGrid = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "grid", BeatGrid.of(self.beats))

    @classmethod
    def of(cls, score: NativeScore, *, title: str, recording_seconds: float, monophonic: bool,
           flags: Mapping[str, tuple[bool, bool]] | None = None) -> NativeSongScore:
        """``flags`` gives each note's pinned and kept marks; imports keep every placement."""
        count = len(score.tuning)
        strings = tuple((count - lane, pitch) for lane, pitch in enumerate(score.tuning))
        notes = []
        for note in score.notes:
            pinned, kept = (flags or {}).get(note.id, (False, not monophonic))
            notes.append(ScoreNote(
                note.id, score.tuning[note.string] + note.fret, note.time, note.end,
                count - note.string, note.fret, pinned, kept, note.techniques,
                note.slide_to, note.slide_unpitched_to, note.slide_path,
            ))
        return cls(title, tuple(sorted(strings)), score.beats, recording_seconds, monophonic,
                   tuple(notes))

    def native(self) -> NativeScore:
        """The same score as it is stored in a project."""
        tuning = tuple(pitch for _, pitch in sorted(self.strings, reverse=True))
        notes = (NativeNote(n.id, n.start, n.end, self.lane(n.string), n.fret, n.techniques,
                            n.slide_to, n.slide_unpitched_to, n.slide_path) for n in self.notes)
        return NativeScore(tuning, sort_notes(notes), self.beats)

    def with_notes(self, notes: Iterable[ScoreNote]) -> NativeSongScore:
        return replace(self, notes=tuple(notes))

    def string_name(self, string: int) -> str:
        """A note name, with its octave when two strings share it, as in drop D."""
        pitch = self.open_pitch(string)
        name = NOTE_NAMES[pitch % 12]
        shared = sum(NOTE_NAMES[other % 12] == name for _, other in self.strings) > 1
        return pitch_name(pitch) if shared else name

    # Time

    @property
    def duration_seconds(self) -> float:
        return max(self.recording_seconds, max(note.end for note in self.notes))

    def seconds_at(self, position: float) -> float:
        return position

    def position_at(self, seconds: float) -> float:
        return seconds

    def position(self, position: float) -> str:
        if self.grid.has_bars:
            bar, beat = self.grid.bar_at(self.grid.beat_at(position))
            return f"bar {bar} beat {_number(beat)}"
        if self.grid.has_beats:
            return f"beat {_number(self.grid.beat_at(position) + 1)}"
        return _clock(position)

    def bar_of(self, position: float) -> int:
        if self.grid.has_bars:
            return self.grid.bar_at(self.grid.beat_at(position))[0]
        if self.grid.has_beats:
            return math.floor(round(self.grid.beat_at(position), 3) / BEATS_PER_LINE)
        return int(position // SECONDS_PER_LINE)

    def bar_start_seconds(self, bar: int) -> float:
        if self.grid.has_bars:
            start = self.grid.seconds_at(self.grid.bar_start(bar))
        elif self.grid.has_beats:
            start = self.grid.seconds_at(bar * BEATS_PER_LINE)
        else:
            start = bar * SECONDS_PER_LINE
        return max(0.0, start)

    # Editing

    @property
    def refinger_margin(self) -> float:
        """About a bar, as for ToneLib scores."""
        if not self.grid.has_beats:
            return 2.0
        return 4 * (self.grid.times[-1] - self.grid.times[0]) / (len(self.grid.times) - 1)

    def edit_timing(self, start: object, end: object, target: ScoreNote | None,
                    ) -> tuple[float, float]:
        if target is None and (start is None or end is None):
            raise ValueError("give start and end")
        begin = target.start if start is None and target else self.seconds_of(start)
        if end is not None:
            finish = self.seconds_of(end)
        else:
            assert target is not None
            unmoved = begin == target.start
            finish = target.end if unmoved else round(
                begin + (target.end - target.start), TIME_DECIMALS)
        if target is not None and (begin, finish) == (target.start, target.end):
            return begin, finish  # Also an imported attack without a length.
        if not 0 <= begin < finish <= MAX_SECONDS:
            raise ValueError(f"the note would last from {begin:g}s to {finish:g}s; "
                             "end must come after start")
        if begin > self.duration_seconds:
            raise ValueError(f"{begin:g}s lies after the end of the recording")
        return begin, finish

    def seconds_of(self, value: object) -> float:
        """Seconds from an edit's time: a number, ``b12:2.5``, ``beat 17`` or ``"31.2s"``."""
        if isinstance(value, int | float) and not isinstance(value, bool):
            return self._nearby(float(value), SHOWN_SECONDS)
        text = str(value).strip().lower()
        if match := _BAR_POSITION.fullmatch(text):
            if not self.grid.has_bars:
                raise ValueError("this song has no bars; give seconds" + (
                    ' or a beat such as "beat 17"' if self.grid.has_beats else ""))
            beat = self.grid.bar_start(int(match[1])) + float(match[2]) - 1
            return self.snapped(self.grid.seconds_at(beat))
        if match := _BEAT_POSITION.fullmatch(text):
            if not self.grid.has_beats:
                raise ValueError("this song has no beats; give seconds")
            return self.snapped(self.grid.seconds_at(float(match[1]) - 1))
        if match := _SECONDS.fullmatch(text):
            return self._nearby(float(match[1]), SHOWN_SECONDS)
        raise ValueError(f"{value!r} is not a time; use seconds or a position such as \"b12:2.5\"")

    def snapped(self, seconds: float) -> float:
        """A musically computed time, on the exact attack or beat it stands for."""
        return self._nearby(max(0.0, seconds), SNAP_SECONDS)

    def _nearby(self, seconds: float, distance: float) -> float:
        """The exact attack or beat that a rounded or musical time stands for."""
        times = self._attacks_and_beats()
        index = bisect.bisect_left(times, seconds)
        nearest = min(times[max(0, index - 1):index + 1], default=seconds,
                      key=lambda time: abs(time - seconds))
        return nearest if abs(nearest - seconds) <= distance else round(seconds, TIME_DECIMALS)

    def _attacks_and_beats(self) -> list[float]:
        return sorted({n.start for n in self.notes} | set(self.grid.times))

    def settle(self, notes: list[ScoreNote], edited: Mapping[str, object],
               near_edit: Callable[[ScoreNote], bool], chosen_ends: set[str],
               ) -> list[ScoreNote]:
        """End only the sustains that an edited note runs into; never touch the rest.

        A string plays one note at a time. In a transcribed line a new attack
        also ends a note on another string, unless that note was already
        ringing over others or an edit chose its end.
        """
        before = {note.id: note for note in self.notes}
        ends = {note.id: note.end for note in notes}
        starts = sorted({(n.start, n.string) for n in self.notes})
        for note in notes:
            old = before.get(note.id)
            if note.id not in edited or (old is not None and (
                    old.start, old.end, old.string) == (note.start, note.end, note.string)):
                continue
            for other in notes:
                same_string = other.string == note.string
                if other.start < note.start < ends[other.id]:
                    if same_string or (self.monophonic and other.id not in chosen_ends
                                       and not _rings(before.get(other.id), starts)):
                        ends[other.id] = note.start
                elif note.start < other.start < ends[note.id] and (
                        same_string or (self.monophonic and note.id not in chosen_ends)):
                    ends[note.id] = other.start
        return [note if ends[note.id] == note.end else replace(note, end=ends[note.id])
                for note in notes]

    def fingering_slots(self, note: ScoreNote) -> tuple[int, int]:
        if self.grid.has_beats:
            start, end = (round(self.grid.beat_at(t) * SLOTS_PER_BEAT)
                          for t in (note.start, note.end))
        else:
            start, end = (round(t / self.mean_seconds_per_slot) for t in (note.start, note.end))
        return start, end

    @property
    def mean_seconds_per_slot(self) -> float:
        if not self.grid.has_beats:
            return 0.0625
        return self.refinger_margin / 4 / SLOTS_PER_BEAT

    def may_refinger(self, note: ScoreNote) -> bool:
        """Slides, the notes they land on, muted notes, and both notes of a hammer-on
        or pull-off stay where they are."""
        if note.slide_target is not None or "ghost" in note.techniques \
                or any(name in note.techniques for name in LEGATO):
            return False
        return not any(
            other.string == note.string and (
                (other.slide_to == note.fret and abs(other.end - note.start) <= LANDING_SECONDS)
                or (any(name in other.techniques for name in LEGATO)
                    and note.start < other.start <= note.end + LEGATO_GAP))
            for other in self.notes
        )

    def check_revision(self, before: ReviewScore) -> None:
        open_pitches = dict(self.strings)
        known = {note.id: note for note in before.notes}
        if not self.notes:
            raise ValueError("the revision would leave no notes")
        if len({note.id for note in self.notes}) != len(self.notes):
            raise ValueError("every note needs its own id")
        for note in self.notes:
            if known.get(note.id) == note:
                continue
            if note.string not in open_pitches or not 0 <= note.fret <= MAX_FRET \
                    or open_pitches[note.string] + note.fret != note.pitch:
                raise ValueError(f"note {note.id} placement does not sound its pitch")
            if not 0 <= note.start <= note.end <= MAX_SECONDS:
                raise ValueError(f"note {note.id} lies outside the song")
        allowed = set(_overlaps(before.notes))
        for pair in _overlaps(self.notes):
            if pair not in allowed:
                raise ValueError(f"notes {pair[0]} and {pair[1]} overlap on one string")


def _overlaps(notes: Iterable[ScoreNote]) -> Iterable[tuple[str, str]]:
    ordered = sorted(notes, key=lambda n: (n.string, n.start, n.end))
    for _, group in groupby(ordered, key=lambda n: n.string):
        for first, second in pairwise(group):
            if second.start < first.end:
                yield first.id, second.id


def _rings(note: ScoreNote | None, starts: list[tuple[float, int]]) -> bool:
    """Whether a note already sounded over a later attack on another string."""
    if note is None:
        return False
    index = bisect.bisect_right(starts, (note.start, 99))
    return any(string != note.string for start, string in starts[index:index + 8]
               if start < note.end)


# Snapshots: every note of a version, in the project's own note format


def encode_notes(score: NativeSongScore) -> list[dict[str, object]]:
    flags = {note.id: note for note in score.notes}
    rows = score_payload(score.native())["notes"]
    assert isinstance(rows, list)
    for row in rows:
        for flag in ("pinned", "kept"):
            if getattr(flags[row["id"]], flag):
                row[flag] = True
    return rows


def decode_notes(rows: list[dict[str, Any]], base: NativeSongScore) -> NativeSongScore:
    """A version's notes over the base project's tuning, beats and recording."""
    native = base.native()
    score = parse_score({"beats": [], "notes": rows}, native.tuning)
    flags = {row["id"]: (bool(row.get("pinned")), bool(row.get("kept"))) for row in rows}
    return NativeSongScore.of(
        NativeScore(native.tuning, score.notes, native.beats), title=base.title,
        recording_seconds=base.recording_seconds, monophonic=base.monophonic, flags=flags,
    )


# The view: one bar per line


LEGEND = """\
Each line is one bar: "b<bar> <time> | notes". A note reads
beat@string:fret/length[marks]slide#id, so 2.5@A:7/0.5[S]>9#n45 starts halfway
between beats 2 and 3, is played on the A string at fret 7, lasts half a beat, is
slapped and slides to fret 9. Marks: S slap, P pop, X ghost (muted, no pitch),
H harmonic, A pinch harmonic, M palm mute, B bend. "*" before the # marks a note the
player asked for. Bar 1 is the first downbeat; pickup notes are in bar 0. A bar
without notes reads "-", also when you empty one; runs of empty bars share one line.
A lowercase h or p before the beat makes the note a hammer-on or pull-off from the
note before it on the same string, sounded by the fretting hand alone: in
2@G:7/0.25[P] h2.25@G:9/0.25 p2.5@G:7/0.5 only the first note is popped. It goes
up for h and down for p, may start from or end on an open string, and takes no S,
P, X, H or A. A pitch that arrives as a new note, picked or not, is its own note
with its own time. ">9" is a pitched slide that arrives at fret 9 when the note
ends, "~3" one that trails off towards fret 3. A slide is one attack whose pitch
travels audibly between frets; give it points along the way as >fret@beats, beats
after the note's start, in the same
unit as its length: 1@A:5/1>5@0.5>7 holds 5 for half a beat, then slides to 7;
1@A:5/1>7@0.25 arrives early and rings on 7; 1@A:7/1>9@0.25>7@0.5 scoops up and
back. Every point but the last needs its @. A slide may end in a ~ trail after its
timed points instead, when the hand leaves a held or reached fret without a pitch
to land on: 1@E:7/1.5>7@0.5~1 holds 7 for half a beat, then trails down towards 1;
1@E:7/1.5>7@0.4>2@1~3 holds 7, slides to 2 by beat 1, then trails up towards 3.
The trail comes last, takes no @, and moves away from the last point's fret,
which sets its direction."""

BEAT_LEGEND = """\
This recording has beats but no known bar lines, so each line holds four beats and
notes give their beat number counted from the first beat of the recording."""

SECONDS_LEGEND = """\
This recording has no detected beats, so each line holds five seconds, and notes
give their start and length in seconds."""


def legend(score: NativeSongScore) -> str:
    if score.grid.has_bars:
        return LEGEND
    return LEGEND + "\n" + (BEAT_LEGEND if score.grid.has_beats else SECONDS_LEGEND)


def notes_by_line(score: NativeSongScore) -> dict[int, list[ScoreNote]]:
    lines: dict[int, list[ScoreNote]] = {}
    for note in sorted(score.notes, key=lambda n: (n.start, n.pitch, n.id)):
        lines.setdefault(score.bar_of(note.start), []).append(note)
    return lines


def view(score: NativeSongScore) -> str:
    """The whole song, one bar per line, so repeated passages look alike."""
    lines = notes_by_line(score)
    rows: list[str] = []
    for empty, group in groupby(line_numbers(score, lines), key=lambda line: line not in lines):
        numbers = list(group)
        if empty:
            head = label(score, numbers[0])
            if len(numbers) > 1:
                head += f" to {label(score, numbers[-1])}"
            rows.append(f"{head} {_clock(score.bar_start_seconds(numbers[0]))} | -")
        else:
            rows += [line_text(score, number, lines[number]) for number in numbers]
    return "\n".join(rows)


def line_numbers(score: NativeSongScore, lines: Mapping[int, object]) -> range:
    """The view's lines: every bar from bar 1 to the last detected one, and any with notes."""
    first, last = min(lines), max(lines)
    if score.grid.has_bars:
        first, last = min(first, 1), max(last, len(score.grid.downbeats))
    return range(first, last + 1)


BEAT_TABLE_HEADING = ("# Beat times in seconds. Each line: a bar of score.txt, the start of each "
                      "of its beats, then | and the time the bar ends.")


def beat_table(score: NativeSongScore) -> str | None:
    """When each beat of the view falls, one line per line of the view; ``None`` without beats.

    The view gives a line's start and its notes' beats. Between bar lines the beats are
    uneven, so an agent measuring the recording in seconds needs every beat to place
    an attack, and every line's start, also inside a run of empty bars.
    """
    grid = score.grid
    if not grid.has_beats:
        return None
    rows = [BEAT_TABLE_HEADING]
    for number in line_numbers(score, notes_by_line(score)):
        if grid.has_bars:
            first, end = grid.bar_start(number), grid.bar_start(number + 1)
        else:
            first, end = number * BEATS_PER_LINE, (number + 1) * BEATS_PER_LINE
        starts = " ".join(_seconds(grid.seconds_at(beat)) for beat in range(first, end))
        rows.append(f"{label(score, number)} {starts} | {_seconds(grid.seconds_at(end))}")
    return "\n".join(rows)


def line_text(score: NativeSongScore, number: int, notes: Sequence[ScoreNote]) -> str:
    tokens = " ".join(token(score, note) for note in notes) or "-"
    return f"{label(score, number)} {_clock(score.bar_start_seconds(number))} | {tokens}"


def label(score: NativeSongScore, number: int) -> str:
    """How the view names a line: ``b12``, ``beats17`` or ``s85``."""
    if score.grid.has_bars:
        return f"b{number}"
    if score.grid.has_beats:
        return f"beats{number * BEATS_PER_LINE + 1}"
    return f"s{number * SECONDS_PER_LINE}"


def token(score: NativeSongScore, note: ScoreNote) -> str:
    marks = "".join(TECHNIQUE_MARKS[name] for name in note.techniques
                    if name in TECHNIQUE_MARKS)
    legato = "".join(LEGATO_PREFIXES[name] for name in note.techniques
                     if name in LEGATO_PREFIXES)
    slide = slide_text(score, note)
    start, length = shown_timing(score, note)
    return (f"{legato}{start}@{score.string_name(note.string)}:{note.fret}/{length}"
            f"{f'[{marks}]' if marks else ''}{slide}{'*' if note.pinned else ''}#{note.id}")


def slide_text(score: NativeSongScore, note: ScoreNote) -> str:
    """A slide as the view prints it: ">9", ">5@0.5>9", "~3" or "~3" after timed
    points, as in ">7@0.5~1", which holds fret 7 and then trails off towards 1."""
    points = "".join(f">{fret}@{_number(_offset(score, note, at))}"
                     for at, fret in note.slide_path)
    if note.slide_to is not None:
        held = bool(note.slide_path) and note.slide_path[-1][1] == note.slide_to
        # An imported note may carry both kinds, as in ">0~7"; the pitched one leads.
        both = "" if note.slide_unpitched_to is None else f"~{note.slide_unpitched_to}"
        return points + ("" if held else f">{note.slide_to}") + both
    if note.slide_unpitched_to is not None:
        return points + f"~{note.slide_unpitched_to}"
    return ""


SlideReading = tuple[int | None, int | None, tuple[tuple[float, int], ...]]


def read_slide(score: NativeSongScore, start: float, end: float, fret: int,
               points: Sequence[tuple[str, int, float | None]]) -> SlideReading:
    """``slide_to``, ``slide_unpitched_to`` and ``slide_path`` from a slide as written.

    Each point is its sign, ">" for a pitch the slide reaches or "~" for the
    unpitched trail that may end it, its fret and its distance from the note's
    start in the unit of the note's length, or None for an ending at the note's end.
    A trail leaves the last timed point, or the note's own fret, when that point is
    reached and moves towards its fret until the note ends.
    """
    if any(sign == "~" for sign, _, _ in points[:-1]):
        raise ValueError("a slide has at most one ~ trail and it comes last; write timed "
                         "> points before it, as >7@0.5~1")
    if points[-1][0] != "~":
        target, pitched = read_slide_path(
            score, start, end, fret, [(target, offset) for _, target, offset in points])
        return target, None, pitched
    _, trail, trail_offset = points[-1]
    if trail_offset is not None:
        raise ValueError(f"~{trail} trails off until the note ends, so it takes no @; to hold "
                         f"or move first, write >fret@beats points before it, as >{fret}@0.5~"
                         f"{trail}")
    if trail > MAX_FRET:
        raise ValueError(f"~{trail} is above fret {MAX_FRET}")
    path: list[tuple[float, int]] = []
    for _, target, offset in points[:-1]:
        if offset is None:
            raise ValueError(f"before a ~ trail every > point needs @ and its beats after the "
                             f"note's start, as >{target}@0.5~{trail}; >{target}~{trail} "
                             "would be a pitched slide and a trail at once")
        if target > MAX_FRET:
            raise ValueError(f"a slide goes above fret {MAX_FRET}")
        seconds = _seconds_after(score, start, offset)
        at = round((seconds - start) / (end - start), TIME_DECIMALS)
        if at >= 1 or end - seconds <= 0.0005:
            raise ValueError(f"the last point before ~{trail} must come before the note ends, "
                             "so the trail has time to move; give fewer beats than its length")
        if at <= 0:
            raise ValueError("a slide point lies outside its note; give beats after the "
                             "note's start that are shorter than its length")
        if path and at <= path[-1][0]:
            raise ValueError("slide points must follow each other in time")
        path.append((at, target))
    if path and trail == path[-1][1]:
        raise ValueError(f"~{trail} trails off from fret {trail}, where its last point already "
                         "is; an unpitched ending must move up or down")
    return None, trail, tuple(path)


def read_slide_path(score: NativeSongScore, start: float, end: float, fret: int,
                    points: Sequence[tuple[int, float | None]],
                    ) -> tuple[int, tuple[tuple[float, int], ...]]:
    """``slide_to`` and ``slide_path`` from a pitched slide's points as written: a fret
    and its distance from the note's start, in the unit of the note's length, or None
    for the last point when it arrives at the note's end."""
    path: list[tuple[float, int]] = []
    for index, (target, offset) in enumerate(points):
        last = index == len(points) - 1
        if offset is None:
            if not last:
                raise ValueError("every slide point but the last needs @ and its beats")
            break
        seconds = _seconds_after(score, start, offset)
        if last and abs(seconds - end) <= 0.0005:
            break  # Arriving at the very end is the plain target.
        at = round((seconds - start) / (end - start), TIME_DECIMALS)
        if not 0 < at < 1:
            raise ValueError("a slide point lies outside its note; give beats after the "
                             "note's start that are shorter than its length")
        if path and at <= path[-1][0]:
            raise ValueError("slide points must follow each other in time")
        path.append((at, target))
    target = points[-1][0]
    if target > MAX_FRET or any(f > MAX_FRET for _, f in path):
        raise ValueError(f"a slide goes above fret {MAX_FRET}")
    if all(f == fret for f in (target, *(f for _, f in path))):
        raise ValueError(f"the slide never leaves fret {fret}")
    return target, tuple(path)


def _offset(score: NativeSongScore, note: ScoreNote, at: float) -> float:
    seconds = note.start + at * (note.end - note.start)
    if not score.grid.has_beats:
        return seconds - note.start
    return score.grid.beat_at(seconds) - score.grid.beat_at(note.start)


def _seconds_after(score: NativeSongScore, start: float, offset: float) -> float:
    if not score.grid.has_beats:
        return start + offset
    return score.grid.seconds_at(score.grid.beat_at(start) + offset)


def shown_timing(score: NativeSongScore, note: ScoreNote) -> tuple[str, str]:
    """A note's start and length as the view prints them."""
    if not score.grid.has_beats:
        return f"{note.start:.3f}", _number(note.end - note.start)
    start = score.grid.beat_at(note.start)
    length = _number(score.grid.beat_at(note.end) - start)
    if score.grid.has_bars:
        return _number(score.grid.bar_at(start)[1]), length
    return _number(start + 1), length


def _number(value: float) -> str:
    return f"{round(value, 3) + 0.0:g}"


def _seconds(seconds: float) -> str:
    """Seconds as the beat table prints them; a pickup's beats can lie before 0:00."""
    return f"{round(seconds, 3) + 0.0:.3f}"


def _clock(seconds: float) -> str:
    minutes, rest = divmod(max(0.0, round(seconds, 3)), 60)
    return f"{int(minutes)}:{rest:06.3f}"
