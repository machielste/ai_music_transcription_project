"""General note and placement edits applied to a review score.

Edits are deliberately generic: add, delete and change notes. Any musical
correction is expressed with them; there is no catalogue of error types.
Each edit is validated on its own and a failed edit never blocks the others.

Every edit has an origin: "requested" for what the player's comments asked
for, "own" for fixes the model made on its own initiative. Requested
placements are pinned: only a later comment can change them. Every explicit
placement, own or requested, is kept: automatic re-fingering never moves it in
this or a later round, though any later edit may. Giving a note's current
string and fret keeps it where it is. Own fixes may not touch a note whose
placement the player asked for.

The same rules serve ToneLib scores on a slot grid and native scores in seconds;
the score itself knows its unit (:class:`~bass_transcriber.review.score.ReviewScore`).
Only native scores have techniques and slides. In a native edit an absent field
keeps what the note has, an empty ``techniques`` list clears them and
``clear_slide`` removes a slide. A new slide target replaces the whole slide,
including its points; ``slide_path`` alone changes the points. Techniques and
slides the player asked for pin the note as well.

A hammer-on or pull-off leaves the note before it on the same string. When the
finished revision leaves such a mark without a sound link, for example because
an edit moved the note it came from, the mark is dropped and the edit that set
or broke it says so.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import groupby, product
from typing import Literal, cast

from bass_transcriber.native_score import (
    LEGATO,
    NOT_LEGATO,
    TECHNIQUES,
    NativeNote,
    legato_problem,
    slide_problem,
)
from bass_transcriber.review.score import ReviewScore, ScoreNote, pitch_name
from bass_transcriber.tab.fingering import (
    FINGERING_PROFILES,
    FingeringCandidate,
    FingeringEvent,
    FingeringProfile,
    generate_candidates,
    normalize_profile_name,
    optimize_fingering,
)
from bass_transcriber.tab.timeline import (
    ResolvedTabNote,
    _assign_distinct_chord_strings,
    _chord_fingering_cost,
)

EditOp = Literal["add", "delete", "change"]
ChangeKind = Literal["added", "removed", "changed", "refingered", "technique"]
Origin = Literal["requested", "own"]
_ORIGINS = ("requested", "own")
_COMMON_FIELDS = {"op", "note", "comment", "reason", "origin", "pitch", "string", "fret"}
_SLOT_FIELDS = {"start_slot", "end_slot"}
_NATIVE_FIELDS = {"start", "end", "techniques", "slide_to", "slide_unpitched_to", "clear_slide",
                  "slide_path"}
_WHOLE_NUMBERS = ("pitch", "string", "fret", "start_slot", "end_slot",
                  "slide_to", "slide_unpitched_to")
MAX_FRET = 24


@dataclass(frozen=True, slots=True)
class Edit:
    op: EditOp
    note: str | None = None
    pitch: int | None = None
    string: int | None = None
    fret: int | None = None
    start_slot: int | None = None
    end_slot: int | None = None
    comment: str | None = None
    reason: str = ""
    origin: Origin = "requested"
    # Native scores only. Times are seconds or musical positions such as "b12:2.5".
    start: float | str | None = None
    end: float | str | None = None
    techniques: tuple[str, ...] | None = None
    slide_to: int | None = None
    slide_unpitched_to: int | None = None
    clear_slide: bool = False
    # Points a pitched slide passes: a time (seconds or a position) and a fret each.
    slide_path: tuple[tuple[float | str, int], ...] | None = None

    @property
    def shapes_note(self) -> bool:
        """Whether the edit says something about techniques or slides."""
        return (self.techniques is not None or self.clear_slide or self.slide_path is not None
                or self.slide_to is not None or self.slide_unpitched_to is not None)


@dataclass(frozen=True, slots=True)
class EditOutcome:
    index: int
    edit: Edit
    applied: bool
    message: str


@dataclass(frozen=True, slots=True)
class NoteChange:
    kind: ChangeKind
    before: ScoreNote | None
    after: ScoreNote | None
    origin: Origin = "requested"
    automatic: bool = False  # A consequence of a nearby edit, not the target of one.


@dataclass(frozen=True, slots=True)
class RevisionResult:
    score: ReviewScore
    outcomes: tuple[EditOutcome, ...]
    changes: tuple[NoteChange, ...]

    @property
    def applied_count(self) -> int:
        return sum(outcome.applied for outcome in self.outcomes)


def parse_edits(payload: object, string_numbers: Mapping[str, int] | None = None,
                *, native: bool = False) -> list[Edit]:
    """Strictly read edits from decoded JSON. Unknown fields are rejected.

    Native scores take times and techniques, ToneLib scores take slots.
    ``string`` may be a Guitar Pro number or, given ``string_numbers``, a string
    letter such as ``"A"``; letters are stored as numbers.
    """
    if not isinstance(payload, list):
        raise ValueError("edits must be a JSON array")
    edits: list[Edit] = []
    for index, item in enumerate(payload, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"edit {index} must be an object")
        extra = set(item) - _COMMON_FIELDS - (_NATIVE_FIELDS if native else _SLOT_FIELDS)
        if extra:
            raise ValueError(f"edit {index} has unknown fields: {', '.join(sorted(extra))}")
        op = item.get("op")
        if op not in ("add", "delete", "change"):
            raise ValueError(f"edit {index} op must be add, delete or change")
        values: dict[str, int | None] = {}
        for key in _WHOLE_NUMBERS:
            value = item.get(key)
            if key == "string" and isinstance(value, str):
                value = _string_number(value, string_numbers or {}, index)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
                raise ValueError(f"edit {index} {key} must be an integer or null")
            values[key] = value
        note = item.get("note")
        comment = item.get("comment")
        reason = item.get("reason") or ""
        if note is not None and not isinstance(note, str):
            raise ValueError(f"edit {index} note must be a note id")
        if comment is not None and not isinstance(comment, str):
            raise ValueError(f"edit {index} comment must be a comment id")
        if not isinstance(reason, str):
            raise ValueError(f"edit {index} reason must be text")
        origin = item.get("origin") or "requested"
        if origin not in _ORIGINS:
            raise ValueError(f"edit {index} origin must be requested or own")
        edits.append(Edit(cast(EditOp, op), note=note, comment=comment, reason=reason[:500],
                          origin=cast(Origin, origin), start=_time(item, "start", index),
                          end=_time(item, "end", index), techniques=_techniques(item, index),
                          clear_slide=_flag(item, "clear_slide", index),
                          slide_path=_slide_path(item, index), **values))
    return edits


def _slide_path(item: Mapping[str, object], index: int,
                ) -> tuple[tuple[float | str, int], ...] | None:
    value = item.get("slide_path")
    if value is None:
        return None
    message = (f'edit {index} slide_path must be a list of points such as '
               '{"at": "b12:2.5", "fret": 9}')
    if not isinstance(value, list):
        raise ValueError(message)
    points: list[tuple[float | str, int]] = []
    for point in value:
        if not isinstance(point, dict) or set(point) != {"at", "fret"}:
            raise ValueError(message)
        at, fret = _time(point, "at", index), point["fret"]
        if at is None or not isinstance(fret, int) or isinstance(fret, bool):
            raise ValueError(message)
        points.append((at, fret))
    return tuple(points)


def _time(item: Mapping[str, object], key: str, index: int) -> float | str | None:
    value = item.get(key)
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"edit {index} {key} must be seconds or a position")
    return float(value)


def _techniques(item: Mapping[str, object], index: int) -> tuple[str, ...] | None:
    value = item.get("techniques")
    if value is None:
        return None
    if not isinstance(value, list) or any(name not in TECHNIQUES for name in value):
        raise ValueError(f"edit {index} techniques must be a list from: {', '.join(TECHNIQUES)}")
    return tuple(name for name in TECHNIQUES if name in value)


def _flag(item: Mapping[str, object], key: str, index: int) -> bool:
    value = item.get(key)
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"edit {index} {key} must be true or false")
    return bool(value)


def _string_number(value: str, numbers: Mapping[str, int], index: int) -> int:
    name = value.strip().upper().removesuffix(" STRING")
    for known, number in numbers.items():
        if known.upper() == name:
            return number
    if name.isdigit():
        return int(name)
    letters = ", ".join(numbers) or "none on this bass"
    raise ValueError(f"edit {index} string {value!r} is not a string letter ({letters}) "
                     "or number")


def edit_as_dict(edit: Edit) -> dict[str, object]:
    return {key: value for key, value in asdict(edit).items()
            if value is not None and value is not False and value != ""}


def apply_edits(
    score: ReviewScore,
    edits: Sequence[Edit],
    *,
    profile: str | None,
    new_id_prefix: str,
) -> RevisionResult:
    """Apply edits, re-finger only around them, and describe every change."""
    notes: dict[str, ScoreNote] = {note.id: note for note in score.notes}
    open_pitches = dict(score.strings)
    outcomes: list[EditOutcome] = []
    touched: list[tuple[float, float, Origin]] = []
    edited: dict[str, Origin] = {}
    needs_placement: set[str] = set()
    placed_by: dict[int, tuple[str, Edit]] = {}  # Edits that set a placement, to verify.
    chosen_ends: set[str] = set()
    added = 0

    for index, edit in enumerate(edits, start=1):
        try:
            requested = edit.origin == "requested"
            if edit.op == "delete":
                target = _existing(notes, edit)
                _check_own_fix(edit, target)
                del notes[target.id]
                edited[target.id] = edit.origin
                touched.append((target.start, target.end, edit.origin))
                message = f"deleted {_label(score, target)}"
            elif edit.op == "add":
                if edit.note is not None:
                    raise ValueError("add creates a new note; leave note empty")
                start, end = score.edit_timing(*_times(edit), None)
                pitch, placement = _pitch_and_placement(open_pitches, edit.pitch,
                                                        edit.string, edit.fret)
                added += 1
                note_id = f"{new_id_prefix}{added}"
                string, fret = placement or _lowest_fret(pitch, score.strings)
                new_note = _shaped(score, edit, ScoreNote(
                    note_id, pitch, start, end, string, fret,
                    pinned=requested and (placement is not None or edit.shapes_note),
                    kept=placement is not None,
                ))
                _check_duplicate(score, notes.values(), new_note)
                if placement is not None:
                    _check_chord_string(score, notes.values(), new_note)
                notes[note_id] = new_note
                if placement is None:
                    needs_placement.add(note_id)
                edited[note_id] = edit.origin
                touched.append((start, end, edit.origin))
                message = f"added {_label(score, new_note)}"
            else:
                target = _existing(notes, edit)
                _check_own_fix(edit, target)
                start, end = score.edit_timing(*_times(edit), target)
                pitch = target.pitch if edit.pitch is None else edit.pitch
                string_value = edit.string
                fret_value = edit.fret
                if string_value is None and fret_value is not None:
                    raise ValueError("give string together with fret")
                if string_value is not None and fret_value is None:
                    if string_value not in open_pitches:
                        raise ValueError(f"string {string_value} does not exist")
                    fret_value = pitch - open_pitches[string_value]
                pitch, placement = _pitch_and_placement(open_pitches, pitch,
                                                        string_value, fret_value)
                if placement is None and pitch == target.pitch:
                    string, fret = target.string, target.fret
                    pinned, kept = target.pinned, target.kept
                elif placement is None:
                    (string, fret), pinned, kept = _lowest_fret(pitch, score.strings), False, False
                    needs_placement.add(target.id)
                else:
                    (string, fret), pinned, kept = placement, requested or target.pinned, True
                updated = _shaped(score, edit, _with_slide(edit, target, replace(
                    target, pitch=pitch, start=start, end=end, string=string, fret=fret,
                    pinned=pinned or (requested and edit.shapes_note), kept=kept,
                )))
                if updated == target and placement is None and not edit.shapes_note:
                    raise ValueError("the change leaves the note as it was")
                others = [n for n in notes.values() if n.id != target.id]
                _check_duplicate(score, others, updated)
                if placement is not None:
                    _check_chord_string(score, others, updated)
                notes[target.id] = updated
                edited[target.id] = edit.origin
                unchanged = replace(updated, pinned=target.pinned, kept=target.kept) == target
                # Keeping a note in place, or only marking how it is played,
                # re-fingers nothing around it.
                if not unchanged and _where(updated) != _where(target):
                    touched.extend((
                        (target.start, target.end, edit.origin),
                        (start, end, edit.origin),
                    ))
                if unchanged:
                    message = f"kept {_label(score, target)} where it is" + (
                        " (now pinned)" if updated.pinned and not target.pinned else "")
                else:
                    message = f"changed {_label(score, target)} to {_label(score, updated)}"
            outcomes.append(EditOutcome(index, edit, True, message))
            if edit.end is not None and edit.op != "delete":
                chosen_ends.add(note_id if edit.op == "add" else target.id)
            if edit.string is not None and edit.op != "delete":
                placed_by[index] = (note_id if edit.op == "add" else target.id, edit)
        except ValueError as error:
            outcomes.append(EditOutcome(index, edit, False, str(error)))

    revised = _refinger(score, list(notes.values()), touched, needs_placement, edited,
                        chosen_ends, profile)
    linked, dropped = repair_legato(score, list(revised.notes))
    if dropped:
        revised = revised.with_notes(linked)
        for note_id, problem in dropped:
            position = _responsible_edit(edits, outcomes, note_id)
            if position is not None:
                outcome = outcomes[position]
                outcomes[position] = replace(outcome, message=f"{outcome.message}; {problem}")
    revised.check_revision(score)
    final = {note.id: note for note in revised.notes}
    for index, (note_id, edit) in placed_by.items():
        note = final.get(note_id)
        wanted = edits[index - 1]
        if note is None or note.string != wanted.string or (
            wanted.fret is not None and note.fret != wanted.fret
        ):
            where = _label(score, note) if note else "nothing"
            outcomes[index - 1] = EditOutcome(
                index, edit, False,
                f"the placement did not hold: the note ended up as {where}",
            )
    return RevisionResult(revised, tuple(outcomes), _changes(score, revised, edited, touched))


def repair_legato(before: ReviewScore, notes: list[ScoreNote],
                  ) -> tuple[list[ScoreNote], list[tuple[str, str]]]:
    """Drop hammer-on and pull-off marks that a revision left without a sound link.

    A mark that was already unsound in ``before``, with the same note before it,
    stays, as imported charts may break the rules; so does a pinned note's.
    Returns the notes and, for every dropped mark, its note id and why.
    """
    old = {note.id: note for note in before.notes}
    old_source = {note.id: source for note, source in legato_pairs(before.notes)}
    result = {note.id: note for note in notes}
    dropped: list[tuple[str, str]] = []
    for note, source in legato_pairs(notes):
        problem = legato_problem(_as_native(note), None if source is None else _as_native(source))
        if not problem:
            continue
        unchanged = old.get(note.id) == note and old_source.get(note.id) == source
        if unchanged or (note.pinned and old.get(note.id) == note):
            continue
        result[note.id] = replace(note, techniques=tuple(
            name for name in note.techniques if name not in LEGATO))
        dropped.append((note.id, f"{note.id} at {before.position(note.start)} {problem}, so "
                                 "its mark was dropped"))
    return [result[note.id] for note in notes], dropped


def legato_pairs(notes: Iterable[ScoreNote]) -> Iterable[tuple[ScoreNote, ScoreNote | None]]:
    """Every hammer-on or pull-off with the note before it on its string."""
    ordered = sorted(notes, key=lambda n: (n.string, n.start, n.end, n.id))
    for _, group in groupby(ordered, key=lambda n: n.string):
        previous: ScoreNote | None = None
        for note in group:
            if any(name in note.techniques for name in LEGATO):
                yield note, previous
            previous = note


def _as_native(note: ScoreNote) -> NativeNote:
    return NativeNote(note.id, note.start, note.end, 0, note.fret, note.techniques,
                      note.slide_to, note.slide_unpitched_to, note.slide_path)


def _responsible_edit(edits: Sequence[Edit], outcomes: Sequence[EditOutcome],
                      note_id: str) -> int | None:
    """The applied edit that last touched a note, else the last applied edit."""
    applied = [i for i, outcome in enumerate(outcomes) if outcome.applied]
    for index in reversed(applied):
        if edits[index].note == note_id:
            return index
    return applied[-1] if applied else None


def _check_own_fix(edit: Edit, target: ScoreNote) -> None:
    if edit.origin == "own" and target.pinned:
        raise ValueError(
            f"note {target.id} was placed at the player's request; only a comment can change it"
        )


def _existing(notes: Mapping[str, ScoreNote], edit: Edit) -> ScoreNote:
    if edit.note is None:
        raise ValueError(f"{edit.op} needs the id of an existing note")
    try:
        return notes[edit.note]
    except KeyError:
        raise ValueError(f"note {edit.note} does not exist in this version") from None


def _times(edit: Edit) -> tuple[object, object]:
    """An edit's times, whichever unit it was written in."""
    return (edit.start_slot if edit.start is None else edit.start,
            edit.end_slot if edit.end is None else edit.end)


def _where(note: ScoreNote) -> tuple[object, ...]:
    """What the neighbours of a note can notice: where and when it is played."""
    return note.pitch, note.start, note.end, note.string, note.fret


def _with_slide(edit: Edit, before: ScoreNote, note: ScoreNote) -> ScoreNote:
    """Keep a slide's size and shape when its note moves to another fret.

    Its points are fractions of the note, so they also keep their place in a
    note that is moved or made longer.
    """
    shift = note.fret - before.fret
    chosen = edit.clear_slide or edit.slide_to is not None or edit.slide_unpitched_to is not None
    if not shift or chosen or note.slide_target is None:
        return note
    pitched, unpitched = (None if value is None else value + shift
                          for value in (note.slide_to, note.slide_unpitched_to))
    path = tuple((at, fret + shift) for at, fret in note.slide_path)
    if any(value is not None and not 0 <= value <= MAX_FRET
           for value in (pitched, unpitched, *(fret for _, fret in path))):
        raise ValueError("the note's slide would leave the neck there; give a new slide target "
                         "or clear_slide")
    return replace(note, slide_to=pitched, slide_unpitched_to=unpitched, slide_path=path)


def _shaped(score: ReviewScore, edit: Edit, note: ScoreNote) -> ScoreNote:
    """Apply an edit's techniques and slide to a note that already has its place and time."""
    if edit.techniques is not None:
        if {"slap", "pop"} <= set(edit.techniques):
            raise ValueError("a note is slapped or popped, not both")
        check_legato_marks(edit.techniques)
        note = replace(note, techniques=edit.techniques)
    if edit.slide_to is not None and edit.slide_unpitched_to is not None:
        raise ValueError("give slide_to or slide_unpitched_to, not both")
    target = edit.slide_unpitched_to if edit.slide_to is None else edit.slide_to
    if edit.clear_slide:
        if target is not None or edit.slide_path:
            raise ValueError("clear_slide cannot come with a new slide")
        return replace(note, slide_to=None, slide_unpitched_to=None, slide_path=())
    if target is not None:
        if not 0 <= target <= MAX_FRET:
            raise ValueError(f"slide target {target} is outside 0-{MAX_FRET}")
        note = replace(note, slide_to=edit.slide_to, slide_unpitched_to=edit.slide_unpitched_to,
                       slide_path=())
    if edit.slide_path is not None:
        if note.slide_to is None and note.slide_unpitched_to is None:
            raise ValueError("slide_path needs slide_to, the fret where the slide ends, or "
                             "slide_unpitched_to, the fret it trails off towards")
        note = replace(note, slide_path=_path_fractions(score, note, edit.slide_path))
    if target is not None or edit.slide_path is not None:
        problem = slide_problem(note.fret, note.slide_to, note.slide_unpitched_to,
                                note.slide_path)
        if problem == "slides to the fret it starts on":
            raise ValueError(f"the note already starts on fret {note.fret}; slide to another "
                             "fret")
        if problem:
            raise ValueError(f"the slide {problem}")
    return note


def check_legato_marks(techniques: Iterable[str]) -> None:
    """Refuse marks that contradict a hammer-on or pull-off on the same note."""
    names = set(techniques)
    marks = [name for name in LEGATO if name in names]
    if len(marks) > 1:
        raise ValueError("a note is a hammer-on or a pull-off, not both")
    if marks and (clash := [name for name in NOT_LEGATO if name in names]):
        raise ValueError(f"a {marks[0].replace('_', '-')} is sounded by the fretting hand "
                         f"alone, so it cannot also be {clash[0].replace('_', ' ')}")


def _path_fractions(score: ReviewScore, note: ScoreNote,
                    points: Sequence[tuple[float | str, int]]) -> tuple[tuple[float, int], ...]:
    """Slide points given as times, as fractions of the note's duration."""
    path: list[tuple[float, int]] = []
    inside = "every slide point must lie inside the note, after its start and before its end"
    for at, fret in points:
        if not 0 <= fret <= MAX_FRET:
            raise ValueError(f"slide point fret {fret} is outside 0-{MAX_FRET}")
        if note.end <= note.start:
            raise ValueError(inside)
        try:
            seconds = score.edit_timing(at, note.end, None)[0]
        except ValueError:
            raise ValueError(inside) from None
        fraction = round((seconds - note.start) / (note.end - note.start), 6)
        if not 0 < fraction < 1:
            raise ValueError(inside)
        if path and fraction <= path[-1][0]:
            raise ValueError("slide points must follow each other in time")
        path.append((fraction, fret))
    return tuple(path)


def _pitch_and_placement(
    open_pitches: Mapping[int, int],
    pitch: int | None,
    string: int | None,
    fret: int | None,
) -> tuple[int, tuple[int, int] | None]:
    if (string is None) != (fret is None):
        raise ValueError("give string and fret together")
    placement: tuple[int, int] | None = None
    if string is not None and fret is not None:
        if string not in open_pitches:
            raise ValueError(f"string {string} does not exist on this bass")
        if not 0 <= fret <= MAX_FRET:
            raise ValueError(f"fret {fret} is outside 0-{MAX_FRET}")
        sounding = open_pitches[string] + fret
        if pitch is not None and pitch != sounding:
            raise ValueError(
                f"string {string} fret {fret} sounds {pitch_name(sounding)} (MIDI {sounding}), "
                f"not {pitch_name(pitch)} (MIDI {pitch})"
            )
        pitch, placement = sounding, (string, fret)
    if pitch is None:
        raise ValueError("give a pitch, or a string and fret")
    if not any(0 <= pitch - open_pitch <= MAX_FRET for open_pitch in open_pitches.values()):
        raise ValueError(f"{pitch_name(pitch)} (MIDI {pitch}) cannot be played on this bass")
    return pitch, placement


def _lowest_fret(pitch: int, strings: Sequence[tuple[int, int]]) -> tuple[int, int]:
    candidates = generate_candidates(pitch, strings=strings, fret_count=MAX_FRET)
    best = min(candidates, key=lambda c: (c.fret, c.string))
    return best.string, best.fret


def _check_chord_string(score: ReviewScore, others: Iterable[ScoreNote], note: ScoreNote) -> None:
    """A placement may not take a string from a chord partner that must stay put."""
    for other in others:
        if score.same_attack(other, note) and other.string == note.string and (
            other.pinned or other.kept
        ):
            raise ValueError(
                f"{_label(score, other)} starts at the same time on the same string and stays "
                "there; move or delete it earlier in the edit list, or choose another string"
            )


def _check_duplicate(score: ReviewScore, existing: Iterable[ScoreNote], note: ScoreNote) -> None:
    for other in existing:
        if other.pitch == note.pitch and score.same_attack(other, note):
            raise ValueError(f"{pitch_name(note.pitch)} already starts at "
                             f"{score.position(note.start)}")


def _label(score: ReviewScore, note: ScoreNote) -> str:
    return (
        f"{pitch_name(note.pitch)} ({score.string_name(note.string)} string fret {note.fret}"
        f"{describe_shape(note)}) at {score.position(note.start)}"
    )


def describe_shape(note: ScoreNote) -> str:
    """Techniques and slide in words, such as ``, slap, ghost, slide to 9``."""
    parts = [name.replace("_", "-") if name in LEGATO else name for name in note.techniques]
    via = ", ".join(f"{fret} at {at:.0%}" for at, fret in note.slide_path)
    if note.slide_to is not None:
        parts.append(f"slide via {via} to {note.slide_to}" if via
                     else f"slide to {note.slide_to}")
    if note.slide_unpitched_to is not None:
        parts.append(f"slide via {via}, then unpitched towards {note.slide_unpitched_to}" if via
                     and note.slide_to is None
                     else f"unpitched slide towards {note.slide_unpitched_to}")
    return "".join(f", {part}" for part in parts)


def _refinger(
    score: ReviewScore,
    notes: list[ScoreNote],
    touched: Sequence[tuple[float, float, Origin]],
    needs_placement: set[str],
    edited: Mapping[str, Origin],
    chosen_ends: set[str],
    profile: str | None,
) -> ReviewScore:
    """Trim sustains through new attacks and re-finger the edited neighbourhood."""
    notes.sort(key=lambda n: (n.start, n.pitch, n.string))
    margin = score.refinger_margin
    windows = [(start - margin, end + margin) for start, end, _ in touched]

    def in_window(note: ScoreNote) -> bool:
        return any(note.start < high and note.end > low for low, high in windows)

    notes = score.settle(notes, edited, in_window, chosen_ends)
    free = {
        index for index, note in enumerate(notes)
        if not note.pinned and not note.kept
        and (note.id in needs_placement or (in_window(note) and score.may_refinger(note)))
    }
    if not free:
        return score.with_notes(notes)

    groups = [
        [index for index, _ in group]
        for _, group in groupby(enumerate(notes), key=lambda item: item[1].start)
    ]
    # The lowest sounding note of each attack leads the hand. A muted note's
    # fret only says where the hand already is, so it never pulls it away.
    backbone = [
        min(sounding, key=lambda index: (notes[index].pitch, index)) for group in groups
        if (sounding := [i for i in group if i in free or (
            "ghost" not in notes[i].techniques and notes[i].fret <= MAX_FRET)])
    ]
    placements: dict[int, tuple[int, int]] = {}
    if profile is None:
        for index in free:
            placements[index] = _lowest_fret(notes[index].pitch, score.strings)
    else:
        events: list[FingeringEvent] = []
        positions: list[int] = []  # Each backbone note's place among the events.
        fixed: dict[int, FingeringCandidate] = {}
        for i in backbone:
            note = notes[i]
            start, end = score.fingering_slots(note)
            if events:  # Very quick notes can share a slot; the search needs an order.
                start = max(start, events[-1].start_slot + 1)
            end = max(end, start + 1)
            positions.append(len(events))
            if i not in free:
                fixed[len(events)] = FingeringCandidate(note.string, note.fret)
            events.append(FingeringEvent(note.pitch, start, end))
            landing = note.slide_target
            if landing is not None and landing <= MAX_FRET and end > start + 1:
                # A slide leaves the hand where it ends, not where it began.
                fixed[len(events)] = FingeringCandidate(note.string, landing)
                events.append(FingeringEvent(score.open_pitch(note.string) + landing,
                                             end - 1, end))
        chosen = optimize_fingering(
            events,
            profile,
            strings=score.strings,
            seconds_per_slot=score.mean_seconds_per_slot,
            fixed=fixed,
        )
        for position, i in zip(positions, backbone, strict=True):
            if i in free:
                placements[i] = (chosen[position].string, chosen[position].fret)
        for index in free - set(backbone):
            note = notes[index]
            if note.id in needs_placement:
                placements[index] = _lowest_fret(note.pitch, score.strings)

    for index, (string, fret) in placements.items():
        notes[index] = replace(notes[index], string=string, fret=fret)

    # Resolve string collisions only in chords that contain a movable note.
    chord_profile = (
        FINGERING_PROFILES[normalize_profile_name(profile)]
        if profile is not None and len(score.strings) == 5
        else None
    )
    for group in groups:
        if len(group) < 2 or not any(index in free for index in group):
            continue
        for i, (string, fret) in zip(group, _chord_strings(
            [notes[i] for i in group], [i in free for i in group], score.strings, chord_profile,
        ), strict=True):
            notes[i] = replace(notes[i], string=string, fret=fret)
    # A note that changed strings may now meet a sustain there.
    moved = {**edited, **{notes[index].id: "own" for index in free}}
    return score.with_notes(score.settle(notes, moved, in_window, chosen_ends))


def _chord_strings(
    chord: Sequence[ScoreNote],
    movable: Sequence[bool],
    strings: Sequence[tuple[int, int]],
    profile: FingeringProfile | None,
) -> list[tuple[int, int]]:
    """Give every note of a chord its own string, moving only the movable notes.

    Notes the player or a review pass placed stay where they are; their chord
    partners move around them. Only when that is impossible does the general
    resolver move a placed note too, and the edit that placed it is reported as
    failed.
    """
    current = [FingeringCandidate(note.string, note.fret) for note in chord]
    collides = len({note.string for note in chord}) < len(chord) or (
        profile is not None and any(note.string == 5 and note.fret >= 5 for note in chord)
    )
    if not collides:
        return [(c.string, c.fret) for c in current]
    options = [
        generate_candidates(note.pitch, strings=strings) if free else [place]
        for note, free, place in zip(chord, movable, current, strict=True)
    ]
    combinations = [
        combination for combination in product(*options)
        if len({choice.string for choice in combination}) == len(combination)
    ]
    if combinations:
        best = min(combinations,
                   key=lambda combination: _chord_fingering_cost(combination, current, profile))
        return [(choice.string, choice.fret) for choice in best]
    resolved = _assign_distinct_chord_strings(
        [ResolvedTabNote(n.pitch, 0, 1, n.string, n.fret) for n in chord],
        strings, profile,
    )
    return [(note.string, note.fret) for note in resolved]


def _changes(
    before: ReviewScore,
    after: ReviewScore,
    edited: Mapping[str, Origin],
    touched: Sequence[tuple[float, float, Origin]],
) -> tuple[NoteChange, ...]:
    """Every note difference, attributed to the edit that caused it.

    A note an edit targeted takes that edit's origin. Automatic consequences,
    such as re-fingered neighbours and trimmed sustains, take the origin of
    the nearest edit, preferring "requested" on a tie.
    """
    old = {note.id: note for note in before.notes}
    new = {note.id: note for note in after.notes}

    def change(kind: ChangeKind, previous: ScoreNote | None, note: ScoreNote) -> NoteChange:
        return NoteChange(kind, previous if kind != "added" else None,
                          None if kind == "removed" else note, origin(note),
                          automatic=note.id not in edited)

    def origin(note: ScoreNote) -> Origin:
        if note.id in edited:
            return edited[note.id]
        nearest = min(
            touched,
            key=lambda t: (max(t[0] - note.end, note.start - t[1], 0),
                           t[2] != "requested"),
            default=None,
        )
        return nearest[2] if nearest else "requested"

    changes: list[NoteChange] = []
    for note_id, note in old.items():
        if note_id not in new:
            changes.append(change("removed", note, note))
    for note_id, note in new.items():
        previous = old.get(note_id)
        if previous is None:
            changes.append(change("added", None, note))
        elif (previous.pitch, previous.start, previous.end) != (note.pitch, note.start, note.end):
            changes.append(change("changed", previous, note))
        elif (previous.string, previous.fret) != (note.string, note.fret):
            changes.append(change("refingered", previous, note))
        elif (previous.techniques, previous.slide_to, previous.slide_unpitched_to,
              previous.slide_path) != (
            note.techniques, note.slide_to, note.slide_unpitched_to, note.slide_path
        ):
            changes.append(change("technique", previous, note))
    changes.sort(key=_change_start)
    return tuple(changes)


def _change_start(change: NoteChange) -> float:
    note = change.after or change.before
    assert note is not None
    return note.start
