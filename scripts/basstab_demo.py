"""Generate a short .basstab project that shows every playing technique.

    uv run python scripts/basstab_demo.py "outputs/native-check"

The music and the recording are both made here, so each attack in the audio is
at a known time and the score is right by construction. The tempo drifts a
little inside every bar, as a drummer's does. The new folder entries are
``Technique demo.basstab`` and a text file that lists what to look for and when.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import soundfile

from bass_transcriber.export.basstab import read_recording, write_basstab
from bass_transcriber.native_score import NativeBeat, NativeNote, NativeScore, sort_notes

RATE = 44100
TUNING = (23, 28, 33, 38, 43)
B, E, A, D, G = range(5)
BARS = 26
BEAT_SECONDS = 0.6
LEAD_IN = 0.8

# Bar, sixteenth, length in sixteenths, string, fret, then techniques and slides.
Cue = tuple[int, float, float, int, int, dict[str, object]]
SLAP, POP = {"techniques": ("slap",)}, {"techniques": ("pop",)}
GHOST = {"techniques": ("ghost",)}
SLAP_GHOST, POP_GHOST = {"techniques": ("slap", "ghost")}, {"techniques": ("pop", "ghost")}
HAMMER, PULL = {"techniques": ("hammer_on",)}, {"techniques": ("pull_off",)}
PLAIN: dict[str, object] = {}

SECTIONS: list[tuple[int, str, list[Cue]]] = [
    (0, "Count-in: beat lines only, no notes", []),
    (1, "Ordinary notes; the fourth one is an open string", [
        (1, 0, 4, A, 5, PLAIN), (1, 4, 4, A, 7, PLAIN), (1, 8, 4, D, 5, PLAIN),
        (1, 12, 4, A, 0, PLAIN),
        (2, 0, 2, D, 7, PLAIN), (2, 2, 2, D, 5, PLAIN), (2, 4, 4, A, 7, PLAIN),
        (2, 8, 7, A, 5, PLAIN),
    ]),
    (3, "Ghost notes: an x instead of the fret number", [
        (bar, step, 1, E, 5, GHOST if step % 4 in (1, 2) else PLAIN)
        for bar in (3, 4) for step in (0, 1, 2, 4, 5, 6, 8, 9, 10, 12)
    ]),
    (5, "Slap (check mark) on the E string, pop (arrow) an octave higher", [
        cue for bar in (5, 6) for beat in range(4) for cue in (
            (bar, beat * 4, 2, E, 5, SLAP), (bar, beat * 4 + 2, 1.5, D, 7, POP))
    ]),
    (7, "Slapped and popped ghost notes: the number stays, the mark sits on a dark chip", [
        cue for bar in (7, 8) for beat in range(4) for cue in (
            (bar, beat * 4, 1, E, 5, SLAP), (bar, beat * 4 + 1, 1, E, 5, SLAP_GHOST),
            (bar, beat * 4 + 2, 1, D, 7, POP_GHOST), (bar, beat * 4 + 3, 1, D, 7, POP))
    ]),
    (9, "Pitched slides: 5 to 9 into a note, then 9 to 5 with the target on a small tab", [
        (9, 0, 6, A, 5, {"slide_to": 9}), (9, 6, 8, A, 9, PLAIN),
        (10, 0, 8, D, 9, {"slide_to": 5}), (10, 12, 3, A, 7, PLAIN),
    ]),
    (11, "Unpitched slides: up from 5, then down from 9; the trail ends in an arrow", [
        (11, 0, 6, A, 5, {"slide_unpitched_to": 12}), (11, 8, 6, A, 9, {"slide_unpitched_to": 3}),
    ]),
    (12, "A slide from 7 down to the open string", [
        (12, 0, 8, A, 7, {"slide_to": 0}), (12, 8, 6, A, 0, PLAIN),
    ]),
    (13, "Two strings at once: slap below and pop above, then one held while the other slides", [
        (13, 0, 4, E, 3, SLAP), (13, 0, 4, D, 5, POP),
        (13, 8, 4, E, 3, SLAP), (13, 8, 2, D, 5, POP_GHOST),
        (14, 0, 12, E, 3, PLAIN), (14, 0, 8, D, 5, {"slide_to": 7}),
    ]),
    (15, "One note held across the bar line", [(15, 8, 16, A, 5, PLAIN)]),
    (17, "Everything together at playing speed", [
        cue for bar in (17, 18) for cue in (
            (bar, 0, 2, E, 5, SLAP), (bar, 2, 1, E, 5, SLAP_GHOST), (bar, 3, 1, D, 7, POP),
            (bar, 4, 1, E, 5, SLAP_GHOST), (bar, 5, 1, E, 8, SLAP), (bar, 6, 2, D, 5, POP),
            (bar, 8, 2, A, 5, {"techniques": ("slap",), "slide_to": 7}),
            (bar, 10, 1, A, 7, GHOST), (bar, 11, 1, G, 7, POP), (bar, 12, 1, E, 5, SLAP),
            (bar, 13, 1, E, 5, SLAP_GHOST), (bar, 14, 2, D, 7, POP))
    ]),
    (19, "Pop, then a hammer-on (H) and a pull-off (P): the fretting hand sounds both", [
        (19, 0, 2, G, 7, POP), (19, 2, 2, G, 9, HAMMER), (19, 4, 4, G, 7, PULL),
        (19, 8, 2, D, 5, PLAIN), (19, 10, 2, D, 7, HAMMER), (19, 12, 4, D, 5, PULL),
    ]),
    (20, "From and to the open A string, then a slapped note hammered on and slid", [
        (20, 0, 2, A, 0, PLAIN), (20, 2, 2, A, 2, HAMMER), (20, 4, 4, A, 0, PULL),
        (20, 8, 2, E, 3, SLAP), (20, 10, 6, E, 5, {**HAMMER, "slide_to": 7}),
    ]),
    (21, "Shaped slides: wait on 5 then slide to 9; reach 7 early and let it ring", [
        (21, 0, 8, A, 5, {"slide_to": 9, "slide_path": ((0.5, 5),)}),
        (21, 8, 8, A, 5, {"slide_to": 7, "slide_path": ((0.25, 7),)}),
    ]),
    (22, "A scoop from 7 up to 9 and back; then 5 to 7, a hold, and on to 9", [
        (22, 0, 8, D, 7, {"slide_to": 7, "slide_path": ((0.25, 9), (0.5, 7))}),
        (22, 8, 8, D, 5, {"slide_to": 9, "slide_path": ((0.25, 7), (0.6, 7))}),
    ]),
    (23, "Hold, then trail off with an arrow and no target fret: A7 down, then D5 up", [
        (23, 0, 8, A, 7, {"slide_unpitched_to": 2, "slide_path": ((0.4, 7),)}),
        (23, 8, 8, D, 5, {"slide_unpitched_to": 10, "slide_path": ((0.4, 5),)}),
    ]),
    (24, "E7 held, slid down to 2, then trailing up; a hammer-on to A7 held, then trailing down", [
        (24, 0, 10, E, 7, {"slide_unpitched_to": 4, "slide_path": ((0.25, 7), (0.6, 2))}),
        (24, 10, 2, A, 5, PLAIN),
        (24, 12, 4, A, 7, {**HAMMER, "slide_unpitched_to": 3, "slide_path": ((0.5, 7),)}),
    ]),
    (25, "Last note, on the low B string", [(25, 0, 14, B, 5, PLAIN)]),
]


def beat_times() -> list[float]:
    """Beats that rush and drag by up to 25 ms, the same in every run."""
    sway = np.random.default_rng(7).uniform(-0.025, 0.025, BARS * 4 + 1)
    return [round(LEAD_IN + i * BEAT_SECONDS + (sway[i] if i % 4 else 0.0), 6)
            for i in range(BARS * 4 + 1)]


def compose(beats: list[float]) -> NativeScore:
    def seconds(bar: int, sixteenth: float) -> float:
        return float(np.interp(bar * 4 + sixteenth / 4, range(len(beats)), beats))

    cues = sorted((cue for _, _, section in SECTIONS for cue in section), key=lambda cue: cue[:2])
    notes = [
        NativeNote(f"n{index}", seconds(bar, step), seconds(bar, step + length), string, fret,
                   **extra)  # type: ignore[arg-type]
        for index, (bar, step, length, string, fret, extra) in enumerate(cues, start=1)
    ]
    markers = tuple(NativeBeat(time, index % 4 == 0) for index, time in enumerate(beats))
    return NativeScore(TUNING, sort_notes(notes), markers)


def synthesize(score: NativeScore, duration: float) -> np.ndarray:
    """A plucked sound that starts exactly on each note, over a quiet tick on every beat."""
    track = np.zeros(int(duration * RATE))
    noise = np.random.default_rng(11).normal(size=4 * RATE)

    def add(time: float, sound: np.ndarray) -> None:
        start = round(time * RATE)
        track[start:start + len(sound)] += sound[:len(track) - start]

    for beat in score.beats:
        fade = np.exp(-np.arange(RATE // 25) / (RATE * 0.006))
        add(beat.time, np.diff(noise[:RATE // 25 + 1]) * fade * (0.07 if beat.bar else 0.035))
    for note in score.notes:
        add(note.time, _pluck(note, noise))
    return track / np.abs(track).max() * 0.8


def _pluck(note: NativeNote, noise: np.ndarray) -> np.ndarray:
    length = round((note.end - note.time) * RATE)
    time = np.arange(length) / RATE
    target = note.slide_to if note.slide_to is not None else note.slide_unpitched_to
    points = [(0.0, note.fret), *note.slide_path, (1.0, note.fret if target is None else target)]
    frets = np.interp(np.linspace(0, 1, length), *zip(*points, strict=True))
    phase = 2 * np.pi * np.cumsum(440 * 2 ** ((TUNING[note.string] + frets - 69) / 12)) / RATE
    bright = bool({"slap", "pop"} & set(note.techniques))
    # A hammer-on or pull-off has no pick noise, only the new pitch.
    legato = bool({"hammer_on", "pull_off"} & set(note.techniques))
    click = noise[:length] * np.exp(-time / 0.004) * (0.5 if bright else 0.02 if legato else 0.1)
    if "ghost" in note.techniques:  # A muted thud without a pitch.
        thud = np.convolve(noise[:length], np.ones(60) / 12, "same") * np.exp(-time / 0.02)
        return (0.5 * thud + click) * np.minimum(1, (length - np.arange(length)) / 200)
    partials = range(1, 13 if bright else 7)
    tone = sum(np.sin(phase * k) / k ** (0.8 if bright else 1.3) * np.exp(-time * (0.6 + 0.5 * k))
               for k in partials)
    release = np.minimum(1, (length - np.arange(length)) / (0.012 * RATE))
    return (0.45 * tone * np.minimum(1, time / 0.002) + click) * release


def guide(beats: list[float]) -> str:
    rows = [f"{int(beats[bar * 4] // 60)}:{beats[bar * 4] % 60:04.1f}  {text}"
            for bar, text, _ in SECTIONS]
    return "\n".join(["Technique demo: what to look for", "", *rows, ""])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])  # type: ignore[union-attr]
    parser.add_argument("folder", type=Path, help="where to write the demo")
    folder = parser.parse_args().folder
    beats = beat_times()
    score = compose(beats)
    with tempfile.TemporaryDirectory(prefix="basstab-demo-") as temporary:
        audio = Path(temporary) / "demo.flac"
        soundfile.write(audio, synthesize(score, beats[-1] + 1.5), RATE, subtype="PCM_16")
        result = write_basstab(
            folder / "Technique demo.basstab", score, read_recording(audio),
            title="Technique demo", artist="Generated", source={"kind": "synthetic"},
        )
    text = guide(beats)
    (folder / "Technique demo.txt").write_text(text, encoding="utf-8")
    print(f"Wrote {len(score.notes)} notes to {result.output}\n\n{text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
