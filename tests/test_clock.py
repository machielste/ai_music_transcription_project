from pathlib import Path

import guitarpro
import pytest

from bass_transcriber.export.gp5 import write_gp5
from bass_transcriber.export.rhythm_json import read_rhythm_json, write_rhythm_json
from bass_transcriber.models import BassNote, RhythmGrid
from bass_transcriber.tab.clock import BeatClock, ConstantClock, slot_clock
from bass_transcriber.tab.timeline import source_aligned_seconds


def _drifting_grid(
    *, lead_in: float = 1.5, bars: int = 12, drop_downbeat: int | None = None
) -> RhythmGrid:
    """4/4 that speeds up from 90 to about 100 BPM, first downbeat after a lead-in."""
    beats: list[float] = []
    time = lead_in
    for index in range(bars * 4 + 1):
        beats.append(round(time, 4))
        time += 60.0 / (90.0 + 10.0 * index / (bars * 4))
    downbeats = [beats[i] for i in range(0, len(beats), 4) if i // 4 != drop_downbeat]
    return RhythmGrid(
        detector="test",
        bpm=95.0,
        beats_per_bar=4,
        first_downbeat_seconds=lead_in,
        beat_times_seconds=tuple(beats),
        onset_delay_seconds=0.0,
        downbeat_times_seconds=tuple(downbeats),
    )


def test_constant_clock_keeps_the_original_grid() -> None:
    grid = RhythmGrid("test", 117.454, 4, 0.37, (0.37, 0.88, 1.39), 0.0)
    clock = slot_clock(grid)
    assert isinstance(clock, ConstantClock)
    period = 60.0 / grid.bpm
    for seconds in (0.0, 0.41, 3.333, 61.2):
        legacy = round((seconds - 0.37) / period * 8) + round(0.37 / period * 8)
        assert clock.slot_at(seconds) == legacy
    assert clock.seconds_at(64) == pytest.approx(64 * period / 8)


def test_beat_clock_puts_bar_lines_on_detected_downbeats() -> None:
    grid = _drifting_grid()
    clock = slot_clock(grid)
    assert isinstance(clock, BeatClock)
    assert clock.lead_in_bars == 1
    for bar, downbeat in enumerate(grid.downbeat_times_seconds, start=1):
        assert clock.slot_at(downbeat) == bar * 32
    # Beat 3 of the sixth detected bar, plus an eighth note, despite the drift.
    beats = grid.beat_times_seconds
    beat = beats[5 * 4 + 2]
    eighth = beat + (beats[5 * 4 + 3] - beat) / 2
    assert clock.slot_at(eighth) == 6 * 32 + 2 * 8 + 4


def test_beat_clock_tempos_keep_playback_on_the_detected_bar_lines() -> None:
    grid = _drifting_grid()
    clock = slot_clock(grid)
    schedule = clock.tempo_schedule(14)
    assert len(schedule) == 14 and all(isinstance(tempo, int) for tempo in schedule)
    assert schedule[1] < schedule[-2]  # the song speeds up
    elapsed = 0.0
    for bar, tempo in enumerate(schedule[:12]):
        if bar >= 1:
            assert abs(elapsed - grid.downbeat_times_seconds[bar - 1]) < 0.015
        assert clock.seconds_at(bar * 32) == pytest.approx(elapsed)
        elapsed += 240.0 / tempo
    assert source_aligned_seconds(32, grid) == pytest.approx(clock.seconds_at(32))


def test_beat_clock_starts_at_zero_without_a_lead_in() -> None:
    clock = slot_clock(_drifting_grid(lead_in=0.02))
    assert isinstance(clock, BeatClock)
    assert clock.lead_in_bars == 0
    assert clock.slot_at(0.02) == 0
    assert clock.seconds_at(0) == 0.0


@pytest.mark.parametrize("lead_in", [0.06, 0.1, 0.2, 0.3])
def test_short_lead_in_stays_within_the_players_tempo_limit(lead_in: float) -> None:
    grid = _drifting_grid(lead_in=lead_in)
    clock = slot_clock(grid)
    assert isinstance(clock, BeatClock)
    assert clock.lead_in_bars == 1
    assert max(clock.tempo_schedule(14)) <= 1000  # the Tab Player refuses faster bars
    downbeats = grid.downbeat_times_seconds
    assert clock.slot_at(downbeats[0]) == 32  # bar 1 still starts on the first downbeat
    # A capped lead-in plays long by at most the shortfall, and bar 1 catches up.
    assert clock.seconds_at(32) - downbeats[0] <= max(0.0, 240 / 1000 - lead_in) + 1e-9
    assert abs(clock.seconds_at(64) - downbeats[1]) < 0.015


def test_beat_clock_restores_a_missed_downbeat() -> None:
    grid = _drifting_grid(drop_downbeat=4)
    clock = slot_clock(grid)
    assert clock.slot_at(grid.beat_times_seconds[4 * 4]) == 5 * 32
    assert clock.slot_at(grid.beat_times_seconds[6 * 4]) == 7 * 32


def test_rhythm_json_round_trips_downbeats(tmp_path: Path) -> None:
    grid = _drifting_grid()
    path = tmp_path / "rhythm.json"
    write_rhythm_json(path, grid, source=tmp_path / "song.wav")
    assert read_rhythm_json(path) == grid


def test_gp5_follows_the_detected_bars(tmp_path: Path) -> None:
    grid = _drifting_grid()
    downbeats = grid.downbeat_times_seconds
    notes = [BassNote(28, downbeats[1], downbeats[1] + 0.3, "electric_bass"),
             BassNote(33, downbeats[8], downbeats[8] + 0.3, "electric_bass")]
    output = tmp_path / "bass.gp5"
    write_gp5(output, notes, grid, title="Drift", fingering_profile=None)

    song = guitarpro.parse(str(output))
    measures = song.tracks[0].measures
    starts = {
        measure.number: beat.start - measure.start
        for measure in measures
        for beat in measure.voices[0].beats
        if any(note.type.name == "normal" for note in beat.notes)
    }
    assert starts == {3: 0, 10: 0}  # lead-in bar, then detected bars 1, 2, ...
    tempos = [song.tempo] + [
        beat.effect.mixTableChange.tempo.value
        for measure in measures[1:]
        for beat in measure.voices[0].beats[:1]
        if beat.effect.mixTableChange and beat.effect.mixTableChange.tempo
    ]
    assert tempos[:3] == slot_clock(grid).tempo_schedule(3)  # 160 BPM lead-in, then 90
