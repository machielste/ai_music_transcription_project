"""Generated ToneLib projects as an editable bass score.

A review version is the original ``.song`` archive with only its score XML
rebuilt. The embedded backing audio, its archive entry name and every other
archive member are copied byte for byte, so ToneLib's audio identifiers and
the synchronised timing are unchanged.
"""

from __future__ import annotations

import bisect
import os
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

SLOTS_PER_BEAT = 8
SLOTS_PER_BAR = 4 * SLOTS_PER_BEAT
_SLOTS_BY_DURATION = {1: 32, 2: 16, 4: 8, 8: 4, 16: 2, 32: 1}
_DURATION_BY_SLOTS = {slots: value for value, slots in _SLOTS_BY_DURATION.items()}
_ALIGNED_SIZES = (32, 16, 8, 4, 2, 1)
_BEAT_ATTRIBUTES = {"duration", "dyn"}
_NOTE_ATTRIBUTES = {"fret", "string", "tied"}
NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
SCORE_ENTRY = "the_song.dat"


def pitch_name(pitch: int) -> str:
    """Scientific pitch name, for example ``E1`` for MIDI 28."""
    return f"{NOTE_NAMES[pitch % 12]}{pitch // 12 - 1}"


@dataclass(frozen=True, slots=True)
class ScoreNote:
    """One attack with its tied continuation merged into a single duration.

    ``string`` uses Guitar Pro numbering: 1 is the highest string, so low B
    is 5 in BEADG. ``pinned`` marks a placement the player asked for; only a
    comment can change it. ``kept`` marks any placement a review pass chose on
    purpose: automatic re-fingering never moves it, but a later edit may.
    """

    id: str
    pitch: int
    start_slot: int
    end_slot: int
    string: int
    fret: int
    pinned: bool = False
    kept: bool = False


@dataclass(frozen=True, slots=True)
class SongScore:
    """A single-track 4/4 bass score on a 32nd-note grid with per-bar tempos."""

    title: str
    strings: tuple[tuple[int, int], ...]
    bar_tempos: tuple[float, ...]
    notes: tuple[ScoreNote, ...]
    _bar_starts: tuple[float, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(self.strings) not in (4, 5):
            raise ValueError("review supports four- or five-string bass scores only")
        if not self.bar_tempos or any(tempo <= 0 for tempo in self.bar_tempos):
            raise ValueError("score needs at least one bar with a positive tempo")
        starts = [0.0]
        for tempo in self.bar_tempos:
            starts.append(starts[-1] + 240.0 / tempo)
        object.__setattr__(self, "_bar_starts", tuple(starts))

    @property
    def total_slots(self) -> int:
        return len(self.bar_tempos) * SLOTS_PER_BAR

    @property
    def duration_seconds(self) -> float:
        return self._bar_starts[-1]

    @property
    def tuning_name(self) -> str:
        return "".join(
            NOTE_NAMES[pitch % 12][0] for _, pitch in sorted(self.strings, key=lambda s: -s[0])
        )

    @property
    def mean_seconds_per_slot(self) -> float:
        return self.duration_seconds / self.total_slots

    def open_pitch(self, string: int) -> int:
        for number, pitch in self.strings:
            if number == string:
                return pitch
        raise KeyError(string)

    def string_name(self, string: int) -> str:
        return NOTE_NAMES[self.open_pitch(string) % 12][0]

    @property
    def string_numbers(self) -> dict[str, int]:
        """String letters such as ``"A"`` to Guitar Pro numbers, when the letters are unique."""
        names = {self.string_name(number): number for number, _ in self.strings}
        return names if len(names) == len(self.strings) else {}

    def lane(self, string: int) -> int:
        """Zero for the lowest sounding string, as the tab player numbers lanes."""
        return len(self.strings) - string

    def seconds_at(self, slot: float) -> float:
        """Song time of a (possibly fractional) slot, following the bar tempos."""
        bar = min(max(int(slot // SLOTS_PER_BAR), 0), len(self.bar_tempos) - 1)
        seconds_per_slot = 240.0 / self.bar_tempos[bar] / SLOTS_PER_BAR
        return self._bar_starts[bar] + (slot - bar * SLOTS_PER_BAR) * seconds_per_slot

    def slot_at(self, seconds: float) -> float:
        """Fractional slot at a song time; the inverse of :meth:`seconds_at`."""
        bar = min(max(bisect.bisect_right(self._bar_starts, seconds) - 1, 0),
                  len(self.bar_tempos) - 1)
        seconds_per_slot = 240.0 / self.bar_tempos[bar] / SLOTS_PER_BAR
        return bar * SLOTS_PER_BAR + (seconds - self._bar_starts[bar]) / seconds_per_slot

    def position(self, slot: int) -> str:
        """Musical position such as ``bar 12 beat 3`` or ``bar 12 beat 3 +2/8``."""
        bar, within = divmod(slot, SLOTS_PER_BAR)
        beat, sub = divmod(within, SLOTS_PER_BEAT)
        text = f"bar {bar + 1} beat {beat + 1}"
        return text if sub == 0 else f"{text} +{sub}/8"


def read_song_score(path: Path) -> SongScore:
    """Read a generated ToneLib project. Unsupported notation is rejected."""
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read(SCORE_ENTRY).rstrip(b"\0"))
    return score_from_xml(root, fallback_title=path.stem)


def score_from_xml(root: ET.Element, *, fallback_title: str = "") -> SongScore:
    tracks = root.findall("Tracks/Track")
    if len(tracks) != 1:
        raise ValueError("review supports generated projects with exactly one track")
    track = tracks[0]
    strings = tuple(
        sorted(
            (int(item.attrib["id"]), int(item.attrib["tuning"]))
            for item in track.findall("Strings/String")
        )
    )
    tuning = dict(strings)
    headers = root.findall("BarIndex/Bar")
    if not headers:
        raise ValueError("the project has no bars")
    tempos: list[float] = []
    tempo = 120.0
    for header in headers:
        tempo = float(header.get("tempo", tempo))
        signature = header.find("time_sign")
        if signature is not None and (
            signature.get("numerator"), signature.get("duration")
        ) != ("4", "4"):
            raise ValueError("review supports 4/4 scores only")
        if any(child.tag != "time_sign" for child in header):
            raise ValueError("review does not support repeats or other bar markers")
        tempos.append(tempo)

    bars = {bar.attrib["id"]: bar for bar in track.findall("Bars/Bar")}
    # (start, end, string, fret) per attack, extended by ties.
    attacks: list[list[int]] = []
    last_by_string: dict[int, list[int]] = {}
    slot = 0
    for header in headers:
        bar_start = slot
        bar = bars.get(header.attrib["id"])
        if bar is None:
            slot += SLOTS_PER_BAR
            continue
        second_voice = bar.find("Beats")
        if second_voice is not None and len(second_voice):
            raise ValueError("review does not support a second voice")
        for beat in bar.findall("Beat"):
            if set(beat.attrib) - _BEAT_ATTRIBUTES or len(beat.findall("*")) != len(
                beat.findall("Note")
            ):
                raise ValueError("review supports plain notes and rests only")
            length = _SLOTS_BY_DURATION.get(int(beat.attrib["duration"]))
            if length is None:
                raise ValueError(f"unsupported beat duration {beat.attrib['duration']}")
            for element in beat.findall("Note"):
                if set(element.attrib) - _NOTE_ATTRIBUTES:
                    raise ValueError("review supports plain notes and ties only")
                string, fret = int(element.attrib["string"]), int(element.attrib["fret"])
                if string not in tuning:
                    raise ValueError(f"note uses unknown string {string}")
                if element.get("tied") == "yes":
                    previous = last_by_string.get(string)
                    if previous is None or previous[1] != slot or fret not in (0, previous[3]):
                        raise ValueError("a tie does not continue the preceding note")
                    previous[1] = slot + length
                else:
                    attack = [slot, slot + length, string, fret]
                    attacks.append(attack)
                    last_by_string[string] = attack
            slot += length
        if slot - bar_start != SLOTS_PER_BAR:
            raise ValueError("review supports complete 4/4 bars only")

    ordered = sorted(attacks, key=lambda a: (a[0], tuning[a[2]] + a[3], a[2]))
    notes = tuple(
        ScoreNote(f"n{index}", tuning[string] + fret, start, end, string, fret)
        for index, (start, end, string, fret) in enumerate(ordered, start=1)
    )
    title = root.findtext("info/name") or fallback_title
    return SongScore(title, strings, tuple(tempos), notes)


def write_song_score(source: Path, score: SongScore, output: Path) -> None:
    """Write ``score`` as a new project based on ``source``; never overwrite."""
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    with zipfile.ZipFile(source) as original:
        root = ET.fromstring(original.read(SCORE_ENTRY).rstrip(b"\0"))
    base = score_from_xml(root, fallback_title=source.stem)
    if base.strings != score.strings or base.bar_tempos != score.bar_tempos:
        raise ValueError("a review version must keep the original tuning and bar timing")
    validate_score(score)
    _replace_bars(root, score)
    ET.indent(root, space="  ")
    xml = ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\0"

    partial = output.with_name(output.name + ".partial")
    try:
        with zipfile.ZipFile(source) as original, zipfile.ZipFile(partial, "w") as archive:
            for info in original.infolist():
                if info.filename == SCORE_ENTRY:
                    archive.writestr(info, xml)
                    continue
                with original.open(info) as reader, archive.open(info, "w") as writer:
                    while chunk := reader.read(1024 * 1024):
                        writer.write(chunk)
        # Windows refuses to rename onto an existing file; elsewhere check again.
        if output.exists():
            raise FileExistsError(f"output already exists: {output}")
        os.rename(partial, output)
    finally:
        partial.unlink(missing_ok=True)


def validate_score(score: SongScore) -> None:
    """Check timing bounds, pitches and that no string plays two notes at once."""
    open_pitches = dict(score.strings)
    by_string: dict[int, list[ScoreNote]] = {}
    seen: set[str] = set()
    for note in score.notes:
        if note.id in seen:
            raise ValueError(f"duplicate note id {note.id}")
        seen.add(note.id)
        if not 0 <= note.start_slot < note.end_slot <= score.total_slots:
            raise ValueError(f"note {note.id} lies outside the song")
        if note.string not in open_pitches:
            raise ValueError(f"note {note.id} uses unknown string {note.string}")
        if not 0 <= note.fret <= 24 or open_pitches[note.string] + note.fret != note.pitch:
            raise ValueError(f"note {note.id} placement does not sound its pitch")
        by_string.setdefault(note.string, []).append(note)
    for string, notes in by_string.items():
        notes.sort(key=lambda n: n.start_slot)
        for previous, current in pairwise(notes):
            if current.start_slot < previous.end_slot:
                raise ValueError(
                    f"notes {previous.id} and {current.id} overlap on string {string}"
                )


def _replace_bars(root: ET.Element, score: SongScore) -> None:
    track = root.find("Tracks/Track")
    bars = track.find("Bars") if track is not None else None
    if bars is None:
        raise ValueError("the project has no bar list")
    first = bars.find("Bar")
    preamble = [
        child for child in (first if first is not None else [])
        if child.tag in ("Clef", "KeySign")
    ]
    bars.clear()
    for index in range(len(score.bar_tempos)):
        bar = ET.SubElement(bars, "Bar", id=str(index + 1))
        if index == 0:
            bar.extend(preamble)
        _append_bar_beats(bar, index * SLOTS_PER_BAR, score.notes)
        ET.SubElement(bar, "Beats")


def _append_bar_beats(bar: ET.Element, bar_start: int, notes: Iterable[ScoreNote]) -> None:
    """The same span segmentation as the GP5 exporter, so unchanged bars match."""
    bar_end = bar_start + SLOTS_PER_BAR
    relevant = [n for n in notes if n.end_slot > bar_start and n.start_slot < bar_end]
    boundaries = sorted(
        {bar_start, bar_end}
        | {max(n.start_slot, bar_start) for n in relevant}
        | {min(n.end_slot, bar_end) for n in relevant}
    )
    for span_start, span_end in pairwise(boundaries):
        active = sorted(
            (n for n in relevant if n.start_slot <= span_start < n.end_slot),
            key=lambda n: n.string,
        )
        cursor = span_start
        while cursor < span_end:
            size = _largest_aligned_duration(cursor - bar_start, span_end - cursor)
            beat = ET.SubElement(bar, "Beat", duration=str(_DURATION_BY_SLOTS[size]), dyn="mf")
            for note in active:
                attributes = {"fret": str(note.fret), "string": str(note.string)}
                if cursor != note.start_slot:
                    attributes["tied"] = "yes"
                ET.SubElement(beat, "Note", attributes)
            cursor += size


def _largest_aligned_duration(local_slot: int, remaining: int) -> int:
    for size in _ALIGNED_SIZES:
        if size <= remaining and local_slot % size == 0:
            return size
    return 1


def notes_between(score: SongScore, start_seconds: float, end_seconds: float,
                  ) -> list[ScoreNote]:
    """Notes sounding at any time inside an interval of song seconds."""
    return [
        note for note in score.notes
        if score.seconds_at(note.start_slot) < end_seconds
        and score.seconds_at(note.end_slot) > start_seconds
    ]


def describe_notes(score: SongScore, notes: Sequence[ScoreNote]) -> list[dict[str, object]]:
    """Compact, model-readable rows for a set of notes."""
    return [
        {
            "id": note.id,
            "time": round(score.seconds_at(note.start_slot), 3),
            "position": score.position(note.start_slot),
            "start_slot": note.start_slot,
            "length_slots": note.end_slot - note.start_slot,
            "pitch": note.pitch,
            "name": pitch_name(note.pitch),
            "string": note.string,
            "string_name": score.string_name(note.string),
            "fret": note.fret,
            **({"pinned": True} if note.pinned else {}),
            **({"kept": True} if note.kept and not note.pinned else {}),
        }
        for note in notes
    ]
