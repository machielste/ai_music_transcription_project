"""Reading a rewritten bar view back into a native score.

A whole-song pass may rewrite any number of bars as text, in the notation of
:mod:`bass_transcriber.review.native`. The text is rounded for reading, so it
is compared with the original text, not converted blindly: a field that still
reads the same keeps its exact value, and a note that reads the same is the
same note. Lines that are not returned stay as they are.

A malformed line leaves its bar unchanged and is reported. When many lines are
malformed the whole answer is refused, since it probably is not what its
author meant. A hammer-on or pull-off that the finished score leaves without a
sound link to the note before it loses only its mark, which is reported too.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from bass_transcriber.native_score import TIME_DECIMALS
from bass_transcriber.review.edits import (
    MAX_FRET,
    NoteChange,
    _changes,
    check_legato_marks,
    repair_legato,
)
from bass_transcriber.review.native import (
    LEGATO_PREFIXES,
    TECHNIQUE_MARKS,
    NativeSongScore,
    label,
    notes_by_line,
    read_slide,
    shown_timing,
    slide_text,
    token,
)
from bass_transcriber.review.score import ScoreNote

MAX_BAD_SHARE = 0.1
_TOKEN = re.compile(
    r"(?P<legato>[hHpP])?(?P<start>-?\d+(?:\.\d+)?)@(?P<string>[A-Ga-g][b#]?-?\d?):"
    r"(?P<fret>\d+)/(?P<length>\d+(?:\.\d+)?)(?:\[(?P<marks>[A-Z]*)\])?"
    r"(?P<slide>(?:[>~]\d+(?:@\d+(?:\.\d+)?)?)+)?(?P<pinned>\*)?(?:#(?P<id>\S+))?"
)
_SLIDE_POINT = re.compile(r"([>~])(\d+)(?:@(\d+(?:\.\d+)?))?")
_LEGATO = {mark: name for name, mark in LEGATO_PREFIXES.items()}
_LABEL = re.compile(r"(b-?\d+|beats\d+|s\d+)(?:\s+to\s+(b-?\d+|beats\d+|s\d+))?")
_MARKS = {mark: name for name, mark in TECHNIQUE_MARKS.items()}


class RewriteError(ValueError):
    """An answer that cannot be used, with everything found wrong in it."""

    def __init__(self, message: str, problems: Sequence[str] = ()) -> None:
        super().__init__("\n".join([message, *problems[:20]]))
        self.problems = tuple(problems)


@dataclass(frozen=True)
class Rewrite:
    """A validated candidate and what the reader had to do to get there."""

    score: NativeSongScore
    changes: tuple[NoteChange, ...]
    rejected: tuple[str, ...]  # Lines that could not be read; those bars are unchanged.
    protected: tuple[str, ...]  # Player-requested notes that were put back.
    trimmed: tuple[str, ...]  # Sustains that ended at the next note on their string.
    # The same, apart: clashes (also in ``rejected``) and each trim's seconds.
    clashes: tuple[str, ...] = ()
    trims: tuple[Trim, ...] = ()
    # Hammer-on and pull-off marks dropped for want of a sound link, and why.
    unlinked: tuple[str, ...] = ()


@dataclass(frozen=True)
class Trim:
    """A sustain the reader ended at the next attack on its string."""

    note: str
    next_note: str
    start: float  # Of the shortened note.
    seconds: float  # How much was cut off.


def read_rewrite(base: NativeSongScore, lines: Iterable[str], *, new_id_prefix: str,
                 complete: bool = False) -> Rewrite:
    """Apply rewritten lines. ``complete`` requires every bar that had notes.

    A bar whose line is there but cannot be read counts as returned: it stays
    unchanged and the line is reported, so one slip does not cost a whole pass.
    """
    original = notes_by_line(base)
    names = {label(base, number): number for number in original}
    written: dict[int, list[ScoreNote]] = {}
    mentioned: set[str] = set()
    rejected: list[str] = []
    seen: set[int] = set()
    named: set[int] = set()  # Bars that a line names, readable or not.
    count = added = 0
    for raw in lines:
        text = raw.strip()
        if not text or text.startswith("```"):
            continue
        count += 1
        try:
            first, last, body = _split(base, text)
            named |= set(range(first, last + 1))
            if not body:
                raise ValueError('write "-" for an empty bar')
            if body == "-":
                span = range(first, last + 1)
            elif first != last:
                raise ValueError("a line with notes names one bar")
            else:
                span = range(first, first + 1)
            if seen & set(span):
                raise ValueError("this bar appears twice")
            notes, ids = [], []
            for item in body.split() if body != "-" else ():
                note = _read_token(base, first, item, f"{new_id_prefix}{added + 1}")
                if note.id == f"{new_id_prefix}{added + 1}":
                    added += 1
                ids.append(note.id)
                notes.append(note)
            if twice := sorted({i for i in ids if ids.count(i) > 1} | (mentioned & set(ids))):
                raise ValueError(f"a note id appears twice: {' '.join('#' + i for i in twice)}; "
                                 "a moved note leaves its old bar")
        except ValueError as error:
            rejected.append(f"{text[:80]}: {error}")
            continue
        seen |= set(span)
        mentioned |= set(ids)
        for number in span:
            written[number] = notes if number == first else []
    missing = sorted(set(original) - named)
    if complete and missing:
        raise RewriteError(
            f"{len(missing)} bars with notes are missing; keep every line, also unchanged ones",
            [next(name for name, number in names.items() if number == bar) for bar in missing])
    if not count:
        raise RewriteError("the answer contains no bars")
    if len(rejected) > max(1, MAX_BAD_SHARE * count):
        raise RewriteError(f"{len(rejected)} of {count} lines could not be read", rejected)
    kept = [note for number, notes in original.items() if number not in written
            for note in notes if note.id not in mentioned]
    candidate = kept + [note for notes in written.values() for note in notes]
    candidate, protected = _protect(base, candidate)
    if not candidate:
        raise RewriteError("the rewrite would leave no notes")
    candidate, trims, clashes = _one_note_per_string(base, candidate)
    candidate, unlinked = repair_legato(base, candidate)
    score = base.with_notes(sorted(candidate, key=lambda n: (n.start, n.pitch, n.string, n.id)))
    score.check_revision(base)
    origins = {note.id: "own" for note in (*base.notes, *score.notes)}
    return Rewrite(score, _changes(base, score, origins, []),  # type: ignore[arg-type]
                   tuple(rejected + clashes), tuple(protected),
                   tuple(f"{trim.note} ends at {trim.next_note}" for trim in trims),
                   tuple(clashes), tuple(trims), tuple(problem for _, problem in unlinked))


def _split(base: NativeSongScore, text: str) -> tuple[int, int, str]:
    head, separator, body = text.partition("|")
    match = _LABEL.match(head.strip())
    if not separator or not match:
        raise ValueError('a line reads "b12 0:31.2 | notes"')
    first = _line_number(base, match[1])
    last = _line_number(base, match[2]) if match[2] else first
    return first, last, body.strip()


def _line_number(base: NativeSongScore, name: str) -> int:
    number = int(re.sub(r"^[a-z]+", "", name))
    if name.startswith("beats"):
        number = (number - 1) // 4
    elif name.startswith("s"):
        number //= 5
    if label(base, number) != name:
        raise ValueError(f"this song has no line {name}")
    return number


def _read_token(base: NativeSongScore, line: int, text: str, new_id: str) -> ScoreNote:
    match = _TOKEN.fullmatch(text)
    if not match:
        raise ValueError(f"{text} is not a note; write beat@string:fret/length")
    old = next((n for n in base.notes if n.id == match["id"]), None) if match["id"] else None
    if match["id"] and old is None:
        raise ValueError(f"#{match['id']} is not a note of this version; leave # out for a new one")
    if old is not None and base.bar_of(old.start) == line and token(base, old) == text:
        return old
    strings = {name.upper(): number for name, number in base.string_numbers.items()}
    if match["string"].upper() not in strings:
        raise ValueError(f"{text} names no string of this bass")
    string, fret = strings[match["string"].upper()], int(match["fret"])
    if fret > MAX_FRET and (old is None or old.fret != fret):
        raise ValueError(f"{text} is above fret {MAX_FRET}")
    start, end = _times(base, line, match["start"], match["length"], old)
    techniques = _techniques(text, match["marks"] or "", match["legato"], old)
    slide, trail, path = _slide(base, text, match["slide"], fret, start, end, old)
    _check_slide(text, fret, slide, trail, old, bool(path))
    moved = old is None or (old.string, old.fret) != (string, fret)
    return ScoreNote(
        old.id if old else new_id, base.open_pitch(string) + fret, start, end, string, fret,
        pinned=old.pinned if old else False, kept=moved or (old is not None and old.kept),
        techniques=techniques, slide_to=slide, slide_unpitched_to=trail, slide_path=path,
    )


def _slide(base: NativeSongScore, text: str, written: str | None, fret: int, start: float,
           end: float, old: ScoreNote | None,
           ) -> tuple[int | None, int | None, tuple[tuple[float, int], ...]]:
    """A slide's pitched target, unpitched target and points; a slide that reads the
    same keeps its exact points while its note keeps its time, and its targets
    always, including an imported note's two kinds at once."""
    if written is None:
        return None, None, ()
    if old is not None and slide_text(base, old) == written and (
            not old.slide_path or (old.fret, old.start, old.end) == (fret, start, end)):
        return old.slide_to, old.slide_unpitched_to, old.slide_path
    points = [(sign, int(target), float(at) if at else None)
              for sign, target, at in _SLIDE_POINT.findall(written)]
    if len(points) == 1 and points[0][2] is None:
        sign, target, _ = points[0]
        return (target, None, ()) if sign == ">" else (None, target, ())
    try:
        return read_slide(base, start, end, fret, points)
    except ValueError as error:
        raise ValueError(f"{text}: {error}") from None


def _times(base: NativeSongScore, line: int, shown_start: str, shown_length: str,
           old: ScoreNote | None) -> tuple[float, float]:
    """Exact times for what the text says, keeping what still reads the same."""
    before = shown_timing(base, old) if old else ("", "")
    same_start = old is not None and base.bar_of(old.start) == line \
        and float(before[0]) == float(shown_start)
    same_length = old is not None and float(before[1]) == float(shown_length)
    if same_start and old is not None:
        start = old.start
    else:
        start = _start_seconds(base, line, shown_start)
        if base.bar_of(start) != line:
            raise ValueError(_outside(base, line, shown_start, start))
    if same_length and old is not None:
        end = old.end if same_start else round(start + old.end - old.start, TIME_DECIMALS)
    elif base.grid.has_beats:
        beat = base.grid.beat_at(start) + float(shown_length)
        end = base.snapped(base.grid.seconds_at(beat))
    else:
        end = base.snapped(start + float(shown_length))
    if end <= start and not (old is not None and (start, end) == (old.start, old.end)):
        raise ValueError("a note needs a length above 0")
    if start > base.duration_seconds:
        raise ValueError("this is after the end of the recording")
    return start, end


def _outside(base: NativeSongScore, line: int, shown: str, start: float) -> str:
    """Why an attack is not in the bar that names it, with the bar's span and where it fell."""
    first, after = base.bar_start_seconds(line), base.bar_start_seconds(line + 1)
    grid = base.grid
    if grid.has_bars:
        beats = grid.bar_start(line + 1) - grid.bar_start(line)
        span = (f"{label(base, line)} has {beats} beat{'s' * (beats != 1)}, so its attacks "
                f"are from 1 to below {beats + 1}")
    else:
        span = f"{label(base, line)} covers"
    return (f"beat {shown} lies outside this bar: {span} ({first:.3f}-{after:.3f} s, the next "
            f"line starts at {after:.3f} s); {shown} falls at {start:.3f} s, "
            f"{base.position(start)}")


def _start_seconds(base: NativeSongScore, line: int, beat: str) -> float:
    """Snap a rewritten attack only within the bar that names it."""
    grid = base.grid
    if not grid.has_bars:
        return base.seconds_of(f"beat {beat}" if grid.has_beats else float(beat))
    if float(beat) < 1:
        raise ValueError("beats count from 1")
    seconds = grid.seconds_at(grid.bar_start(line) + float(beat) - 1)
    snapped = base.snapped(seconds)
    # A late attack can be within 5 ms of the next downbeat. Keep its own
    # time in that case, subject to the same bar check as any other onset.
    if seconds >= 0 and base.bar_of(snapped) != line:
        return round(seconds, TIME_DECIMALS)
    return snapped


def _techniques(text: str, marks: str, legato: str | None,
                old: ScoreNote | None) -> tuple[str, ...]:
    if any(mark not in _MARKS for mark in marks) or len(set(marks)) < len(marks):
        raise ValueError(f"{text} has unknown marks; use {', '.join(_MARKS)}")
    named = {name for name, mark in TECHNIQUE_MARKS.items() if mark in marks}
    if legato:
        named.add(_LEGATO[legato.lower()])
    techniques = tuple(name for name in (*TECHNIQUE_MARKS, *LEGATO_PREFIXES) if name in named)
    if old is not None and old.techniques == techniques:
        return techniques
    if {"slap", "pop"} <= named:
        raise ValueError(f"{text} is slapped and popped at once")
    try:
        check_legato_marks(techniques)
    except ValueError as error:
        raise ValueError(f"{text}: {error}") from None
    return techniques


def _check_slide(text: str, fret: int, slide: int | None, trail: int | None,
                 old: ScoreNote | None, has_path: bool = False) -> None:
    if old is not None and (old.fret, old.slide_to, old.slide_unpitched_to) == (fret, slide, trail):
        return
    if slide is not None and trail is not None:
        raise ValueError(f"{text} slides twice")
    for target in (slide, trail):
        # A slide with points may come back to where it started; its points travel,
        # and a trail after them moves away from the last one.
        if target is not None and (target > MAX_FRET or (target == fret and not has_path)):
            raise ValueError(f"{text} needs another slide target from 0 to {MAX_FRET}")


def _protect(base: NativeSongScore, candidate: list[ScoreNote],
             ) -> tuple[list[ScoreNote], list[str]]:
    """Put back notes the player asked for, and keep their place on the string free."""
    current = {note.id: note for note in candidate}
    reports: list[str] = []
    for pinned in (note for note in base.notes if note.pinned):
        if current.get(pinned.id) != pinned:
            reports.append(f"{pinned.id} at {base.position(pinned.start)} stays as the player "
                           "asked")
            current[pinned.id] = pinned
        for other in list(current.values()):
            if other.pinned or other.string != pinned.string or other in base.notes:
                continue
            if pinned.start <= other.start < pinned.end:
                reports.append(f"{other.id} made way for {pinned.id}")
                del current[other.id]
    return list(current.values()), reports


def _one_note_per_string(base: NativeSongScore, notes: list[ScoreNote],
                         ) -> tuple[list[ScoreNote], list[Trim], list[str]]:
    """End a sustain at the next attack on its string, unless the original overlapped there."""
    known = {note.id: note for note in base.notes}
    result: list[ScoreNote] = []
    trimmed: list[Trim] = []
    clashes: list[str] = []
    for string in {note.string for note in notes}:
        held: ScoreNote | None = None
        for note in sorted((n for n in notes if n.string == string),
                           key=lambda n: (n.start, not n.pinned, n.end)):
            if held is not None:
                unchanged = known.get(held.id) == held and known.get(note.id) == note
                if note.start < held.end and not unchanged:
                    if note.start == held.start:
                        clashes.append(f"{note.id} and {held.id} start together on one string at "
                                       f"{base.position(note.start)}; kept {held.id}")
                        continue
                    trimmed.append(Trim(held.id, note.id, held.start, held.end - note.start))
                    held = replace(held, end=note.start)
                result.append(held)
            held = note
        if held is not None:
            result.append(held)
    return result, trimmed, clashes
