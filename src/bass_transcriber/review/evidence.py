"""Bounded numerical audio evidence for review passes.

This is a heuristic: note onsets and bass-range pitch salience from a short
window of the separated bass stem (or the full mix when no stem exists). It
helps locate attacks and check octaves; it is not a pitch transcriber.
"""

from __future__ import annotations

import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bass_transcriber.review.score import ReviewScore, ScoreNote, SongScore, pitch_name

MAX_WINDOW_SECONDS = 15.0
SAMPLE_RATE = 22050
HOP = 256
LOWEST_MIDI = 23  # B0
BINS = 60  # B0 up to A#5
BASS_TOP_MIDI = 70
_HARMONICS = ((0, 1.0), (12, 0.8), (19, 0.6), (24, 0.5))


def load_window(source: Path, start: float, end: float, *, archive_entry: str | None = None,
                ) -> Any:
    """Mono float audio at SAMPLE_RATE for [start, end) of a file or .song entry."""
    import librosa
    import numpy as np
    import soundfile  # type: ignore[import-untyped]

    def read(handle: Any) -> Any:
        with soundfile.SoundFile(handle) as audio:
            rate = audio.samplerate
            audio.seek(min(int(start * rate), audio.frames))
            data = audio.read(max(0, int((end - start) * rate)), dtype="float32", always_2d=True)
        return librosa.resample(data.mean(axis=1), orig_sr=rate, target_sr=SAMPLE_RATE)

    try:
        if archive_entry is not None:
            with zipfile.ZipFile(source) as archive, archive.open(archive_entry) as entry:
                return read(entry)
        return read(str(source))
    except (RuntimeError, soundfile.LibsndfileError):
        samples, _ = librosa.load(str(source), sr=SAMPLE_RATE, mono=True, offset=start,
                                  duration=end - start)
        return np.asarray(samples, dtype=np.float32)


def analyze(
    samples: Any,
    start: float,
    score: ReviewScore,
    notes: Sequence[ScoreNote],
) -> dict[str, Any]:
    """Onsets with pitch candidates, and how well each transcribed pitch is supported."""
    import librosa
    import numpy as np

    duration = len(samples) / SAMPLE_RATE
    if duration < 0.25 or not np.any(samples):
        return {"onsets": [], "notes": [], "levels_db": [], "note": "silent or too short"}
    magnitude = np.abs(librosa.cqt(
        samples, sr=SAMPLE_RATE, hop_length=HOP, fmin=librosa.midi_to_hz(LOWEST_MIDI),
        n_bins=BINS, bins_per_octave=12,
    ))
    salience = np.zeros_like(magnitude)
    for offset, weight in _HARMONICS:
        salience[: BINS - offset] += weight * magnitude[offset:]
    usable = BASS_TOP_MIDI - LOWEST_MIDI
    salience[usable:] = 0
    peak = float(salience.max()) or 1.0
    envelope = librosa.onset.onset_strength(y=samples, sr=SAMPLE_RATE, hop_length=HOP)
    envelope_peak = float(envelope.max()) or 1.0
    frames = librosa.onset.onset_detect(onset_envelope=envelope, sr=SAMPLE_RATE, hop_length=HOP,
                                        units="frames", backtrack=False)
    frame_seconds = HOP / SAMPLE_RATE

    def window_salience(first: int, last: int) -> Any:
        last = min(max(last, first + 1), salience.shape[1])
        return salience[:, first:last].mean(axis=1) if first < last else salience[:, -1]

    onsets = []
    for frame in frames[:80]:
        profile = window_salience(int(frame) + 1, int(frame) + 9)
        order = [int(i) for i in np.argsort(profile)[::-1]]
        candidates: list[dict[str, Any]] = []
        for index in order:
            if len(candidates) == 3 or profile[index] <= 0:
                break
            if any(abs(index - c["midi"] + LOWEST_MIDI) <= 1 for c in candidates):
                continue
            midi = index + LOWEST_MIDI
            candidates.append({"midi": midi, "name": pitch_name(midi),
                               "salience": round(float(profile[index]) / peak, 2)})
        time = start + float(frame) * frame_seconds
        if isinstance(score, SongScore):
            slot = score.slot_at(time)
            where: dict[str, Any] = {
                "position": score.position(max(0, min(round(slot), score.total_slots - 1))),
                "slot": round(slot, 1),
            }
        else:
            where = {"position": score.position(time)}
        onsets.append({
            "time": round(time, 3),
            **where,
            "strength": round(float(envelope[frame]) / envelope_peak, 2),
            "pitches": candidates,
        })

    onset_times = [start + float(f) * frame_seconds for f in frames]
    checked = []
    for note in notes:
        begin = score.seconds_at(note.start)
        if not start <= begin < start + duration:
            continue
        first = int((begin - start) / frame_seconds)
        profile = window_salience(first + 1, first + 13)

        def support(midi: int, profile: Any = profile) -> float | None:
            index = midi - LOWEST_MIDI
            return round(float(profile[index]) / peak, 2) if 0 <= index < usable else None

        nearest = min((abs(t - begin) for t in onset_times), default=None)
        checked.append({
            "id": note.id, "time": round(begin, 3), "pitch": pitch_name(note.pitch),
            "support": support(note.pitch),
            "octave_below": support(note.pitch - 12),
            "octave_above": support(note.pitch + 12),
            "nearest_onset_ms": None if nearest is None else round(nearest * 1000),
        })

    rms = librosa.feature.rms(y=samples, frame_length=2048, hop_length=SAMPLE_RATE // 4)[0]
    levels = [round(float(v), 1) for v in librosa.amplitude_to_db(rms, ref=1.0)]
    return {"onsets": onsets, "notes": checked, "levels_db_per_quarter_second": levels}
