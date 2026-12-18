"""Map song seconds onto tablature slots and back.

Two clocks share one interface. The constant clock is the original grid: one
tempo for the whole song with bar 1 at 0:00, so bar lines fall wherever the
first four beats happen to land. The beat clock follows the detected beats and
downbeats: bar lines sit on the recording's downbeats, beats inside a bar follow
the drummer, and the time before the first downbeat becomes a lead-in bar.

Playback formats store one integer tempo per bar. The beat clock chooses those
tempos by error diffusion so that every bar line plays within a few
milliseconds of its detected time, and ``seconds_at`` reports that realised
playback time. ``slot_at`` places notes musically, between the detected beats.
No bar is faster than ``MAX_BAR_TEMPO``, so a very short lead-in bar plays a
little long and bar 1 catches up by its end.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from bass_transcriber.models import RhythmGrid

SLOTS_PER_BEAT = 8
BEATS_PER_BAR = 4
SLOTS_PER_BAR = SLOTS_PER_BEAT * BEATS_PER_BAR
# A first downbeat this close to 0:00 starts bar 1; no lead-in bar is needed.
MIN_LEAD_IN_SECONDS = 0.05
# The fastest bar tempo written; the Tab Player refuses faster ToneLib bars. A
# lead-in shorter than one bar at this tempo plays a little long, and the next
# bar catches up.
MAX_BAR_TEMPO = 1000


class SlotClock(Protocol):
    def slot_at(self, seconds: float) -> int: ...

    def seconds_at(self, slot: float) -> float: ...

    def tempo_schedule(self, measure_count: int) -> list[int]: ...

    @property
    def seconds_per_slot(self) -> float: ...


@lru_cache(maxsize=16)
def slot_clock(grid: RhythmGrid) -> SlotClock:
    """The beat clock when the grid has 4/4 downbeats, otherwise the constant clock."""
    if grid.beats_per_bar == BEATS_PER_BAR and len(grid.downbeat_times_seconds) >= 2:
        return BeatClock.from_grid(grid)
    return ConstantClock(grid.bpm, grid.beat_times_seconds[0])


@dataclass(frozen=True, slots=True)
class ConstantClock:
    """One tempo for the whole song; bar 1 starts at 0:00."""

    bpm: float
    first_beat_seconds: float

    @property
    def seconds_per_slot(self) -> float:
        return 60.0 / self.bpm / SLOTS_PER_BEAT

    def slot_at(self, seconds: float) -> int:
        period = 60.0 / self.bpm
        offset = round(self.first_beat_seconds / period * SLOTS_PER_BEAT)
        return round((seconds - self.first_beat_seconds) / period * SLOTS_PER_BEAT) + offset

    def seconds_at(self, slot: float) -> float:
        return slot * self.seconds_per_slot

    def tempo_schedule(self, measure_count: int) -> list[int]:
        return constant_tempo_schedule(self.bpm, measure_count)


@dataclass(frozen=True, slots=True)
class BeatClock:
    """Bars on detected downbeats, beats on detected beats, integer playback tempos.

    ``beats`` holds the time of every beat boundary, so beat ``i`` starts at
    slot ``8 * i``; it covers the lead-in bars and every detected bar, and the
    last bar's beat length continues past either end. ``tempos`` holds one
    playback tempo per bar and ``bar_starts`` the realised start of each bar.
    """

    beats: tuple[float, ...]
    tempos: tuple[int, ...]
    bar_starts: tuple[float, ...]
    lead_in_bars: int

    @classmethod
    def from_grid(cls, grid: RhythmGrid) -> BeatClock:
        downbeats = _regular_bar_lines(grid.downbeat_times_seconds)
        detected = sorted(grid.beat_times_seconds)
        beats: list[float] = []
        for start, end in zip(downbeats, downbeats[1:], strict=False):
            inner = [b for b in detected if start + 0.05 * (end - start) < b
                     < end - 0.05 * (end - start)]
            if len(inner) != BEATS_PER_BAR - 1:  # A missed or extra beat: space evenly.
                inner = [start + (end - start) * i / BEATS_PER_BAR
                         for i in range(1, BEATS_PER_BAR)]
            beats += [start, *inner]
        beats.append(downbeats[-1])
        lead_in = downbeats[0]
        lead_in_bars = 0
        if lead_in > MIN_LEAD_IN_SECONDS:
            bar_seconds = downbeats[1] - downbeats[0]
            lead_in_bars = max(1, round(lead_in / bar_seconds))
            count = lead_in_bars * BEATS_PER_BAR
            beats = [lead_in * i / count for i in range(count)] + beats
        else:
            beats[0] = 0.0
        tempos, starts = _diffused_tempos(beats[::BEATS_PER_BAR])
        return cls(tuple(beats), tuple(tempos), tuple(starts), lead_in_bars)

    @property
    def seconds_per_slot(self) -> float:
        return (self.beats[-1] - self.beats[0]) / ((len(self.beats) - 1) * SLOTS_PER_BEAT)

    def slot_at(self, seconds: float) -> int:
        beats = self.beats
        if seconds >= beats[-1]:
            length = beats[-1] - beats[-2]
            position = len(beats) - 1 + (seconds - beats[-1]) / length
        else:
            index = max(0, bisect.bisect_right(beats, seconds) - 1)
            length = beats[index + 1] - beats[index]
            position = index + (seconds - beats[index]) / length
        return round(position * SLOTS_PER_BEAT)

    def detected_seconds_at(self, slot: float) -> float:
        """A slot's time between the detected beats: the exact inverse of ``slot_at``.

        ``seconds_at`` gives the time a format with one integer tempo per bar
        can play. Native scores store seconds, so they keep each beat's own
        timing. Past the last beat, the last beat's length continues.
        """
        beats = self.beats
        index = min(max(0, int(slot // SLOTS_PER_BEAT)), len(beats) - 1)
        before = min(index, len(beats) - 2)
        length = beats[before + 1] - beats[before]
        return beats[index] + (slot / SLOTS_PER_BEAT - index) * length

    def seconds_at(self, slot: float) -> float:
        bar = max(0, int(slot // SLOTS_PER_BAR))
        last = len(self.tempos) - 1
        if bar <= last:
            start, tempo = self.bar_starts[bar], self.tempos[bar]
        else:
            tempo = self.tempos[last]
            start = self.bar_starts[last] + (bar - last) * 240.0 / tempo
        return start + (slot - bar * SLOTS_PER_BAR) * 240.0 / tempo / SLOTS_PER_BAR

    def tempo_schedule(self, measure_count: int) -> list[int]:
        schedule = list(self.tempos[:measure_count])
        schedule += [self.tempos[-1]] * (measure_count - len(schedule))
        return schedule


def _regular_bar_lines(downbeats: tuple[float, ...]) -> list[float]:
    """Repair missed and spurious downbeats against the typical bar length.

    A gap of about two bars gets the missing bar line back; a bar line that
    leaves less than half a bar since the previous one is dropped. Everything
    is written in 4/4, so a genuine odd bar is folded into its neighbours.
    """
    if len(downbeats) < 3:
        return list(downbeats)
    typical = sorted(b - a for a, b in zip(downbeats, downbeats[1:], strict=False))
    bar = typical[len(typical) // 2]
    lines = [downbeats[0]]
    for line in downbeats[1:]:
        gap = line - lines[-1]
        if gap < 0.5 * bar:
            continue
        count = max(1, round(gap / bar))
        lines += [lines[-1] + gap * i / count for i in range(1, count)]
        lines.append(line)
    return lines


def _diffused_tempos(bar_lines: list[float]) -> tuple[list[int], list[float]]:
    """Integer tempos whose bars end as close as possible to each detected bar line."""
    tempos: list[int] = []
    starts: list[float] = []
    elapsed = bar_lines[0]
    for target in bar_lines[1:]:
        ideal = 240.0 / max(target - elapsed, 1e-3)
        lowest = min(max(1, math.floor(ideal) - 1), MAX_BAR_TEMPO)
        highest = min(math.ceil(ideal) + 1, MAX_BAR_TEMPO)
        tempo = min(range(lowest, highest + 1),
                    key=lambda c: abs(elapsed + 240.0 / c - target))
        starts.append(elapsed)
        tempos.append(tempo)
        elapsed += 240.0 / tempo
    return tempos, starts


def constant_tempo_schedule(target_bpm: float, measure_count: int) -> list[int]:
    """Approximate fractional BPM with integer tempos using error diffusion."""
    if measure_count < 1:
        raise ValueError("tempo schedule requires at least one measure")
    lower = math.floor(target_bpm)
    upper = math.ceil(target_bpm)
    if lower == upper:
        return [lower] * measure_count

    target_bar_seconds = 240.0 / target_bpm
    elapsed = 0.0
    schedule: list[int] = []
    for measure_index in range(measure_count):
        desired_end = (measure_index + 1) * target_bar_seconds
        tempo = min(
            (lower, upper),
            key=lambda candidate: abs(elapsed + 240.0 / candidate - desired_end),
        )
        schedule.append(tempo)
        elapsed += 240.0 / tempo
    return schedule
