"""The native score: notes and beats in seconds on the embedded recording's clock.

This is the content of ``score.json`` in a ``.basstab`` project. The format is
described in ``docs/basstab-format.md`` and the Tab Player has its own reader
for it; ``tests/fixtures/basstab_contract.json`` is the same file in both
repositories and keeps the two in step.

Strings are numbered as lanes, from 0 for the lowest string. Guitar Pro numbers
them from 1 for the highest, so drafts are converted once, in
:func:`score_from_draft`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, TypeGuard

from bass_transcriber.export.fingering_json import FingeringDocument
from bass_transcriber.models import RhythmGrid
from bass_transcriber.tab.clock import BEATS_PER_BAR, BeatClock, slot_clock

# The Tab Player's names, in the order its Rocksmith reader lists them. Hammer-ons
# and pull-offs came with schema version 2 and are marked on the destination note.
TECHNIQUES = ("slap", "pop", "ghost", "harmonic", "pinch_harmonic", "palm_mute", "bend",
              "hammer_on", "pull_off")
LEGATO = ("hammer_on", "pull_off")
# A hammer-on or pull-off is no right-hand attack, and it needs a pitch to land on.
NOT_LEGATO = ("slap", "pop", "ghost", "harmonic", "pinch_harmonic")
SCHEMA_VERSIONS = (1, 2)
LEGATO_GAP = 0.1  # Seconds of silence at most between a legato note and the note it leaves.
MAX_SLIDE_POINTS = 16
STRING_COUNTS = (4, 5)
MAX_FRET = 36  # What the player can show; imported charts may use all of it.
MAX_NEW_FRET = 24
MAX_SECONDS = 24 * 60 * 60.0
MAX_ID_LENGTH = 64
TIME_DECIMALS = 6


@dataclass(frozen=True, slots=True)
class NativeNote:
    """One attack. ``end`` equals ``time`` for imported attacks without a sustain."""

    id: str
    time: float
    end: float
    string: int
    fret: int
    techniques: tuple[str, ...] = ()
    slide_to: int | None = None
    slide_unpitched_to: int | None = None
    # Points a pitched slide passes before it reaches ``slide_to`` at ``end``: each
    # a fraction of the note's duration, strictly between 0 and 1, and a fret.
    slide_path: tuple[tuple[float, int], ...] = ()


@dataclass(frozen=True, slots=True)
class NativeBeat:
    """A beat marker; ``bar`` marks a downbeat."""

    time: float
    bar: bool


@dataclass(frozen=True, slots=True)
class NativeScore:
    """A whole bass part, independent of any tempo or meter."""

    tuning: tuple[int, ...]  # Open MIDI pitches, lowest string first.
    notes: tuple[NativeNote, ...]
    beats: tuple[NativeBeat, ...]


def score_from_draft(document: FingeringDocument) -> NativeScore:
    """Place a fingering draft's slots back on the recording.

    The slots already include the onset correction, so it must not be applied
    again here.
    """
    by_lane = sorted(document.strings, reverse=True)
    if [number for number, _ in by_lane] != list(range(len(by_lane), 0, -1)):
        raise ValueError("the draft's strings must be numbered from 1")
    clock = slot_clock(document.rhythm)
    if isinstance(clock, BeatClock):
        if any(b <= a for a, b in zip(clock.beats, clock.beats[1:], strict=False)):
            raise ValueError("the draft's beats must increase in time")
        seconds_at = clock.detected_seconds_at
        # The lead-in bars only give the notes before the first downbeat a slot.
        detected = clock.beats[clock.lead_in_bars * BEATS_PER_BAR:]
        beats = [NativeBeat(time, index % BEATS_PER_BAR == 0)
                 for index, time in enumerate(detected)]
    else:
        seconds_at = clock.seconds_at
        beats = _independent_beats(document.rhythm)
    notes = [
        NativeNote(
            id=f"n{index}",
            time=seconds_at(note.start_slot),
            end=seconds_at(note.end_slot),
            string=len(by_lane) - note.string,
            fret=note.fret,
        )
        for index, note in enumerate(document.notes, start=1)
    ]
    return NativeScore(tuple(pitch for _, pitch in by_lane), sort_notes(notes), tuple(beats))


def timing_policy(grid: RhythmGrid) -> str:
    """How :func:`score_from_draft` turns this grid's slots into seconds."""
    return "detected-beats" if isinstance(slot_clock(grid), BeatClock) else "constant-tempo"


def sort_notes(notes: Iterable[NativeNote]) -> tuple[NativeNote, ...]:
    return tuple(sorted(notes, key=lambda note: (note.time, note.string, note.fret, note.id)))


def score_payload(score: NativeScore) -> dict[str, object]:
    """The ``score.json`` document: times to the microsecond, and no empty fields."""
    notes: list[dict[str, object]] = []
    for note in score.notes:
        entry: dict[str, object] = {
            "id": note.id, "time": _rounded(note.time), "end": _rounded(note.end),
            "string": note.string, "fret": note.fret,
        }
        if note.techniques:
            entry["techniques"] = list(note.techniques)
        if note.slide_to is not None:
            entry["slide_to"] = note.slide_to
        if note.slide_unpitched_to is not None:
            entry["slide_unpitched_to"] = note.slide_unpitched_to
        if note.slide_path:
            entry["slide_path"] = [{"at": _rounded(at), "fret": fret}
                                   for at, fret in note.slide_path]
        notes.append(entry)
    return {
        "beats": [{"time": _rounded(beat.time), "bar": beat.bar} for beat in score.beats],
        "notes": notes,
    }


def schema_version_for(score: NativeScore) -> int:
    """The oldest schema version that holds everything in this score."""
    return 2 if any(uses_version_2(note) for note in score.notes) else 1


def uses_version_2(note: NativeNote) -> bool:
    return bool(note.slide_path) or any(name in note.techniques for name in LEGATO)


def parse_score(payload: object, tuning: Sequence[int], schema_version: int = 2) -> NativeScore:
    """Validate a ``score.json`` document; every reader applies these same rules.

    Review snapshots carry no manifest and are read as the newest version.
    """
    if not isinstance(payload, dict):
        raise ValueError("the score must be a JSON object")
    raw_beats, raw_notes = payload.get("beats"), payload.get("notes")
    if not isinstance(raw_beats, list):
        raise ValueError("the score needs a beats array, which may be empty")
    if not isinstance(raw_notes, list) or not raw_notes:
        raise ValueError("the score contains no notes")
    beats: list[NativeBeat] = []
    for index, raw in enumerate(raw_beats, start=1):
        if not isinstance(raw, dict) or not isinstance(raw.get("bar"), bool):
            raise ValueError(f"beat {index} needs a time and a true or false bar")
        time = _seconds(raw.get("time"), f"beat {index} time")
        if beats and time <= beats[-1].time:
            raise ValueError(f"beat {index} time must be later than the beat before it")
        beats.append(NativeBeat(time, raw["bar"]))
    notes = [_parse_note(raw, index, len(tuning)) for index, raw in enumerate(raw_notes, start=1)]
    if len({note.id for note in notes}) != len(notes):
        raise ValueError("every note needs its own id")
    if schema_version < 2:
        for note in notes:
            if uses_version_2(note):
                raise ValueError(f"note {note.id} uses hammer-ons, pull-offs or slide paths, "
                                 "which need schema_version 2")
    return NativeScore(tuple(tuning), sort_notes(notes), tuple(beats))


def check_new_notes(notes: Sequence[NativeNote]) -> None:
    """Stricter rules for notes this project creates, as opposed to imports."""
    last_on_string: dict[int, NativeNote] = {}
    for note in sort_notes(notes):
        where = f"note {note.id} at {note.time:.3f}s"
        if note.end <= note.time:
            raise ValueError(f"{where} needs a positive duration")
        if note.fret > MAX_NEW_FRET:
            raise ValueError(f"{where} is above fret {MAX_NEW_FRET}")
        if {"slap", "pop"} <= set(note.techniques):
            raise ValueError(f"{where} cannot be both slapped and popped")
        if max((note.slide_to or 0, note.slide_unpitched_to or 0,
                *(fret for _, fret in note.slide_path))) > MAX_NEW_FRET:
            raise ValueError(f"{where} slides above fret {MAX_NEW_FRET}")
        if problem := slide_problem(note.fret, note.slide_to, note.slide_unpitched_to,
                                    note.slide_path):
            raise ValueError(f"{where} {problem}")
        previous = last_on_string.get(note.string)
        if previous is not None and note.time < previous.end:
            raise ValueError(f"{where} overlaps note {previous.id} on the same string")
        if problem := legato_problem(note, previous):
            raise ValueError(f"{where} {problem}")
        last_on_string[note.string] = note


def slide_travels(fret: int, slide_to: int | None, path: Sequence[tuple[float, int]]) -> bool:
    """Whether a pitched slide, if there is one, goes anywhere at all."""
    return slide_to is None or any(point != fret for point in (slide_to, *(f for _, f in path)))


def trail_start(fret: int, path: Sequence[tuple[float, int]]) -> int:
    """The fret an unpitched ending leaves: its last slide point, else the note's fret.

    Its direction is the step from here to ``slide_unpitched_to``, whatever
    the points did before.
    """
    return path[-1][1] if path else fret


def slide_problem(fret: int, slide_to: int | None, unpitched: int | None,
                  path: Sequence[tuple[float, int]]) -> str:
    """Why a note's slide is not one this project writes; empty when it is sound.

    A pitched slide must go somewhere, though with points it may end where it
    started. An unpitched ending, with or without timed points before it, must
    move away from the fret it leaves.
    """
    if slide_to is not None and unpitched is not None:
        return "needs one kind of slide, not two"
    if path and slide_to is None and unpitched is None:
        return "has slide points but no slide target"
    if not slide_travels(fret, slide_to, path):
        return "slides to the fret it starts on"
    if unpitched is not None and unpitched == trail_start(fret, path):
        if not path:
            return "slides to the fret it starts on"
        return (f"trails off towards fret {unpitched}, where its last slide point already "
                "is; an unpitched ending must move up or down")
    return ""


def landing_fret(note: NativeNote) -> int | None:
    """Where a note's pitch ends, or None for a note without a pitch to leave."""
    if "ghost" in note.techniques or "harmonic" in note.techniques \
            or note.slide_unpitched_to is not None:
        return None
    return note.fret if note.slide_to is None else note.slide_to


def legato_problem(note: NativeNote, source: NativeNote | None) -> str:
    """Why a hammer-on or pull-off cannot leave ``source``, the note before it on
    its string; empty when the note has neither mark or the link is sound.

    The stricter rules for new notes refuse such a note. Review drops a mark that a
    revision leaves without a sound link, and reports it.
    """
    marks = [name for name in LEGATO if name in note.techniques]
    if not marks:
        return ""
    if len(marks) > 1:
        return "cannot be a hammer-on and a pull-off at once"
    name = "hammer-on" if marks[0] == "hammer_on" else "pull-off"
    if clash := [t for t in NOT_LEGATO if t in note.techniques]:
        return f"is a {name}, so it cannot also be {clash[0].replace('_', ' ')}"
    if source is None:
        return f"is a {name} without an earlier note on its string"
    landing = landing_fret(source)
    if landing is None:
        return f"is a {name} from note {source.id}, which has no pitch to leave"
    if note.time <= source.time:
        return f"is a {name} that starts with note {source.id}"
    if note.time - source.end > LEGATO_GAP:
        return (f"is a {name} from note {source.id}, which stops "
                f"{note.time - source.end:.3f}s earlier")
    if marks[0] == "hammer_on" and note.fret <= landing:
        return f"is a hammer-on to fret {note.fret}, which is not above fret {landing}"
    if marks[0] == "pull_off" and note.fret >= landing:
        return f"is a pull-off to fret {note.fret}, which is not below fret {landing}"
    return ""


def check_tuning(value: object) -> tuple[int, ...]:
    """Four or five open MIDI pitches, lowest string first."""
    if not isinstance(value, (list, tuple)) or len(value) not in STRING_COUNTS:
        raise ValueError("the tuning needs four or five strings")
    if not all(is_int(pitch) and 0 <= pitch <= 127 for pitch in value):
        raise ValueError("the tuning must hold MIDI pitches from 0 to 127")
    if any(b <= a for a, b in zip(value, value[1:], strict=False)):
        raise ValueError("the tuning must run from the lowest string to the highest")
    return tuple(value)


def is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_note(raw: object, index: int, string_count: int) -> NativeNote:
    if not isinstance(raw, dict):
        raise ValueError(f"note {index} must be an object")
    note_id = raw.get("id")
    if not isinstance(note_id, str) or not 0 < len(note_id) <= MAX_ID_LENGTH:
        raise ValueError(f"note {index} needs a text id of at most {MAX_ID_LENGTH} characters")
    time = _seconds(raw.get("time"), f"note {note_id} time")
    end = _seconds(raw.get("end"), f"note {note_id} end")
    if end < time:
        raise ValueError(f"note {note_id} ends before its start time")
    string = raw.get("string")
    if not is_int(string) or not 0 <= string < string_count:
        raise ValueError(f"note {note_id} string must be from 0 to {string_count - 1}")
    techniques = raw.get("techniques", [])
    if not isinstance(techniques, list) or len(techniques) != len({str(t) for t in techniques}):
        raise ValueError(f"note {note_id} techniques must be an array without repeats")
    for name in techniques:
        if name not in TECHNIQUES:
            raise ValueError(f"note {note_id} has an unknown techniques entry: {name}")
    return NativeNote(
        id=note_id, time=time, end=end, string=string,
        fret=_fret(raw.get("fret"), f"note {note_id} fret"),
        techniques=tuple(name for name in TECHNIQUES if name in techniques),
        slide_to=_slide(raw, "slide_to", note_id),
        slide_unpitched_to=_slide(raw, "slide_unpitched_to", note_id),
        slide_path=_slide_path(raw, note_id),
    )


def _slide_path(raw: dict[str, Any], note_id: str) -> tuple[tuple[float, int], ...]:
    value = raw.get("slide_path")
    if value is None or value == []:
        return ()
    what = f"note {note_id} slide_path"
    if not isinstance(value, list) or len(value) > MAX_SLIDE_POINTS:
        raise ValueError(f"{what} must be an array of at most {MAX_SLIDE_POINTS} points")
    if raw.get("slide_to") is None and raw.get("slide_unpitched_to") is None:
        raise ValueError(f"{what} needs a slide_to or slide_unpitched_to, where the slide ends")
    points: list[tuple[float, int]] = []
    for point in value:
        if not isinstance(point, dict):
            raise ValueError(f"{what} points must be objects with at and fret")
        at = point.get("at")
        if isinstance(at, bool) or not isinstance(at, (int, float)) or not 0 < at < 1:
            raise ValueError(f"{what} at must be a fraction of the note between 0 and 1")
        if points and at <= points[-1][0]:
            raise ValueError(f"{what} points must follow each other in time")
        points.append((float(at), _fret(point.get("fret"), f"{what} fret")))
    return tuple(points)


def _slide(raw: dict[str, Any], key: str, note_id: str) -> int | None:
    return None if raw.get(key) is None else _fret(raw[key], f"note {note_id} {key}")


def _fret(value: object, what: str) -> int:
    if not is_int(value) or not 0 <= value <= MAX_FRET:
        raise ValueError(f"{what} must be a whole number from 0 to {MAX_FRET}")
    return value


def _seconds(value: object, what: str) -> float:
    # The comparison also refuses NaN and infinities.
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not 0 <= value <= MAX_SECONDS:
        raise ValueError(f"{what} must be a number of seconds from the recording's start")
    return float(value)


def _rounded(seconds: float) -> float:
    return round(seconds, TIME_DECIMALS)


def _independent_beats(grid: RhythmGrid) -> list[NativeBeat]:
    """Detected beats for a draft whose notes follow one constant tempo instead.

    Only detected downbeats are marked; no bars are inferred from the tempo.
    Files from before every downbeat was kept still know the first one, if the
    detector also found a meter.
    """
    downbeats = {_rounded(time) for time in grid.downbeat_times_seconds if time >= 0}
    if not downbeats and grid.beats_per_bar is not None \
            and grid.first_downbeat_seconds is not None and grid.first_downbeat_seconds >= 0:
        downbeats = {_rounded(grid.first_downbeat_seconds)}
    times = {_rounded(time) for time in grid.beat_times_seconds if time >= 0}
    return [NativeBeat(time, time in downbeats) for time in sorted(times | downbeats)]
