"""The player's standing instructions for every AI review pass.

One global text, editable from the Tab Player's Review panel or the command
line, is sent with every pass. It sets how freely Claude may fix things beyond
the literal comments. The file lives in the user's settings folder, not in the
repository: ``%APPDATA%\bass-transcriber\review-guidance.md`` on Windows,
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


def guidance_path() -> Path:
    configured = os.environ.get("BASS_REVIEW_GUIDANCE")
    if configured:
        return Path(configured)
    base = os.environ.get("APPDATA")
    folder = Path(base) if base else Path.home() / ".config"
    return folder / "bass-transcriber" / "review-guidance.md"


def load_guidance() -> tuple[str, bool]:
    """The current instructions, and whether they are the built-in default."""
    path = guidance_path()
    try:
        text = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return DEFAULT_GUIDANCE, True
    return (text, False) if text else (DEFAULT_GUIDANCE, True)


def save_guidance(text: str) -> None:
    """Store new instructions; empty text restores the default."""
    text = text.strip()
    if len(text) > MAX_GUIDANCE_CHARS:
        raise ValueError(f"keep the review instructions under {MAX_GUIDANCE_CHARS} characters")
    path = guidance_path()
    if not text or text == DEFAULT_GUIDANCE:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text + "\n", encoding="utf-8")
    os.replace(temporary, path)
