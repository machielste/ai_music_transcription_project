"""The player's standing instructions for AI passes, one text per kind of pass.

They are global and editable from the Tab Player or the command line. The review
text is sent with every comment pass and sets how freely Claude may fix things
beyond the literal comments. The overhaul text is sent with every whole-song
pass and lives beside the other as ``overhaul-guidance.md``. The review file is in
the user's settings folder, not in the repository:
``%APPDATA%\bass-transcriber\review-guidance.md`` on Windows,
``~/.config/bass-transcriber/review-guidance.md`` elsewhere, or the path in
``BASS_REVIEW_GUIDANCE``.
"""

from __future__ import annotations

import os
from pathlib import Path

MAX_GUIDANCE_CHARS = 4000

DEFAULT_GUIDANCE = """\
Don't focus narrowly on the literal comments. Apply what I ask wherever it \
clearly applies: if I say I prefer a pattern played differently, change it \
across the whole song.

You are also free to fix things on your own when you are confident they are \
wrong, for example:
- transcription errors: stray notes far from the bassline, notes with no \
support in the audio, fake chords, bursts of false ghost notes;
- fingering inconsistencies: the same passage played in two different places \
on the neck without a good reason, or needless jumps across the neck.

On every pass, also read through the whole song looking for such problems, not \
only near my comments.

Your own fixes are marked for me and easy to undo, so prefer doing over \
offering. If you would otherwise end a reply with "tell me if you want the \
others changed too", change them and list them as your own fixes. That \
includes applying one of my comments beyond the place it literally names. \
Leave something alone only when you think the change might be musically wrong, \
and say why in your reply."""


DEFAULT_OVERHAUL_GUIDANCE = """\
Improve this whole bass transcription for accuracy and playability. Use the \
original recording as the reference. The isolated stem may contain artifacts. A \
cover may differ in timing, interpretation or fingering. Change as much or as \
little as the evidence supports. Preserve intentional variations and \
player-protected choices.

An automatic transcription starts as version 1, made by MuScriptor, a \
state-of-the-art transcription model. Its notes are then placed on the \
recording's beat grid and given strings and frets by an algorithm. MuScriptor \
outputs only notes, pitch and timing like MIDI, with no confidence scores, so \
nothing in it has been checked. It has no notion of technique: its version 1 \
contains no slaps, pops, ghost notes, mutes or slides, and where such techniques \
are played it can be confused about what was played. Notes can be missing, extra, \
or wrong in pitch or octave, and their lengths are often inaccurate. It can \
confuse a root with its octave, or a popped note with something else. A slide can \
come out as a run of short notes. MuScriptor works in chunks, so errors and \
repeated notes can appear near chunk boundaries. Loud full-band moments can leak \
into the bass part as chord-like clusters that a bassist would not play, \
sometimes high up the neck or not playable at all. Strings and frets are chosen \
by an algorithm, not heard. MuScriptor struggles most with non-standard bass \
playing: slap and pop, muted and ghost notes, fast percussive figures and \
scooped modern tones."""

DEFAULTS = {"review": DEFAULT_GUIDANCE, "overhaul": DEFAULT_OVERHAUL_GUIDANCE}


def guidance_path(mode: str = "review") -> Path:
    path = _review_path()
    return path if mode == "review" else path.with_name(f"{mode}-guidance.md")


def _review_path() -> Path:
    configured = os.environ.get("BASS_REVIEW_GUIDANCE")
    if configured:
        return Path(configured)
    base = os.environ.get("APPDATA")
    folder = Path(base) if base else Path.home() / ".config"
    return folder / "bass-transcriber" / "review-guidance.md"


def load_guidance(mode: str = "review") -> tuple[str, bool]:
    """The current instructions, and whether they are the built-in default."""
    path = guidance_path(mode)
    try:
        text = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return DEFAULTS[mode], True
    return (text, False) if text else (DEFAULTS[mode], True)


def save_guidance(text: str, mode: str = "review") -> None:
    """Store new instructions; empty text restores the default."""
    text = text.strip()
    if len(text) > MAX_GUIDANCE_CHARS:
        raise ValueError(f"keep the {mode} instructions under {MAX_GUIDANCE_CHARS} characters")
    path = guidance_path(mode)
    if not text or text == DEFAULTS[mode]:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text + "\n", encoding="utf-8")
    os.replace(temporary, path)
