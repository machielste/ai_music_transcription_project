"""Beat and downbeat detection from source audio."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import torch
from muscriptor.utils.beats import (  # type: ignore[import-untyped]
    BeatGrid,
    fit_tempo,
    infer_beats_per_bar,
)
from soundfile import read  # type: ignore[import-untyped]

from bass_transcriber.models import RhythmGrid

RhythmDetector = Literal["auto", "beat_this", "librosa"]


def detect_rhythm(
    audio: Path,
    *,
    note_onsets: list[float],
    device: str = "cuda",
    detector: RhythmDetector = "auto",
) -> RhythmGrid:
    """Detect beats, downbeats and an average tempo, and measure transcription onset lag."""
    samples, sample_rate = read(str(audio), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(samples.T.copy())
    selected = _select_detector(detector)
    downbeats: tuple[float, ...] = ()
    if selected == "beat_this":
        detected, downbeats = _detect_with_beat_this(waveform, int(sample_rate), device)
    else:
        detected = _detect_with_librosa(samples, int(sample_rate))
    aligned = detected.with_onset_delay(note_onsets)
    if aligned.beats is None:
        raise RuntimeError("beat detector returned no beat positions")
    return RhythmGrid(
        detector=selected,
        bpm=float(aligned.bpm),
        beats_per_bar=aligned.beats_per_bar,
        first_downbeat_seconds=(float(aligned.first_downbeat) if selected == "beat_this" else None),
        beat_times_seconds=tuple(float(beat) for beat in aligned.beats),
        onset_delay_seconds=float(aligned.onset_delay or 0.0),
        downbeat_times_seconds=downbeats,
    )


def _select_detector(requested: RhythmDetector) -> Literal["beat_this", "librosa"]:
    if requested != "auto":
        return requested
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "beat_this-final0.ckpt"
    if checkpoint.is_file() and checkpoint.stat().st_size > 0:
        return "beat_this"
    return "librosa"


def _detect_with_beat_this(
    waveform: torch.Tensor, sample_rate: int, device: str
) -> tuple[BeatGrid, tuple[float, ...]]:
    """Beat This beats and every downbeat, with no constant-tempo requirement.

    The grid follows the detected beats bar by bar, so a recording that drifts
    a few BPM is fine; ``bpm`` is only the least-squares average.
    """
    from beat_this.inference import Audio2Beats  # type: ignore[import-untyped]

    if waveform.shape[-1] < sample_rate:
        raise RuntimeError("the recording is too short to detect beats")
    mono = waveform.mean(dim=0).numpy()
    # Audio2Beats returns (beats, downbeats).
    beats, downbeats = Audio2Beats(checkpoint_path="final0", device=device, dbn=False)(
        mono, sample_rate
    )
    beats = np.asarray(beats, dtype=float)
    downbeats = np.asarray(downbeats, dtype=float)
    if len(beats) < 2:
        raise RuntimeError("Beat This could not detect a usable beat sequence")
    bpm, _residual = fit_tempo(beats)
    first_downbeat = float(downbeats[0]) if len(downbeats) else float(beats[0])
    grid = BeatGrid(
        bpm=bpm,
        beats_per_bar=infer_beats_per_bar(beats, downbeats),
        first_downbeat=first_downbeat,
        beats=beats,
    )
    return grid, tuple(float(value) for value in downbeats)


def _detect_with_librosa(samples: np.ndarray, sample_rate: int) -> BeatGrid:
    mono = samples.mean(axis=1)
    tempo, beat_times = librosa.beat.beat_track(
        y=mono,
        sr=sample_rate,
        units="time",
    )
    beats = np.asarray(beat_times, dtype=float)
    if len(beats) < 2:
        raise RuntimeError("librosa could not detect a usable beat sequence")
    bpm = float(np.asarray(tempo).reshape(-1)[0])
    return BeatGrid(
        bpm=bpm,
        beats_per_bar=None,
        first_downbeat=float(beats[0]),
        beats=beats,
    )
