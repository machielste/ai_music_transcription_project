"""Read-only tools for one AI review pass, served over MCP stdio.

The server is bound to one session and one base version. The tools give the
model what it cannot read from the prompt or decide for itself: exact note
details, numerical audio evidence, the model's raw notes and a dry run of its
edits. Musical judgement, such as which passages repeat a riff, is left to the
model, which sees the whole song in the prompt. The tools cannot modify the
session or reach other files.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from bass_transcriber.review.edits import apply_edits, parse_edits
from bass_transcriber.review.score import (
    SLOTS_PER_BAR,
    SLOTS_PER_BEAT,
    ScoreNote,
    SongScore,
    describe_notes,
    notes_between,
    pitch_name,
)
from bass_transcriber.review.session import ReviewSession

Document = dict[str, Any]
MAX_NOTES = 300
MAX_RANGE_SECONDS = 120.0

_RANGE = {
    "type": "object",
    "properties": {
        "start_seconds": {"type": "number", "description": "Song time where the range begins"},
        "end_seconds": {"type": "number", "description": "Song time where the range ends"},
    },
    "required": ["start_seconds", "end_seconds"],
}
_EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": ["add", "delete", "change"]},
        "note": {"type": ["string", "null"]},
        "pitch": {"type": ["integer", "null"]},
        "string": {"type": ["integer", "null"]},
        "fret": {"type": ["integer", "null"]},
        "start_slot": {"type": ["integer", "null"]},
        "end_slot": {"type": ["integer", "null"]},
        "origin": {"type": "string", "enum": ["requested", "own"]},
        "comment": {"type": ["string", "null"]},
        "reason": {"type": ["string", "null"]},
    },
    "required": ["op", "origin"],
}

TOOLS: list[Document] = [
    {
        "name": "notes_in_range",
        "description": (
            "List the notes sounding between two song times, with ids, slots, pitch and "
            "string/fret. Optionally read an earlier version for comparison."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "start_seconds": {"type": "number"},
                "end_seconds": {"type": "number"},
                "version": {"type": "integer",
                            "description": "Defaults to the version being edited"},
            },
            "required": ["start_seconds", "end_seconds"],
        },
    },
    {
        "name": "audio_evidence",
        "description": (
            "Measure note onsets and bass-range pitch salience in up to 15 seconds of the "
            "separated bass stem (or the full mix when there is no stem). For each transcribed "
            "note it reports how strongly its pitch, the octave below and the octave above are "
            "present. Heuristic evidence, not a transcription."
        ),
        "inputSchema": _RANGE,
    },
    {
        "name": "model_notes",
        "description": (
            "List the transcription model's raw, unquantized notes in a time range (Debug runs "
            "only). Includes notes the export dropped or pruned. Times are raw model seconds."
        ),
        "inputSchema": _RANGE,
    },
    {
        "name": "check_edits",
        "description": (
            "Dry-run edits against the version being edited without saving anything. Returns "
            "which edits would apply, error messages for the others, and every resulting note "
            "change including automatic re-fingering. Run your final edit list through it."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"edits": {"type": "array", "items": _EDIT_SCHEMA}},
            "required": ["edits"],
        },
    },
]


class ReviewTools:
    def __init__(self, session: ReviewSession, version: int) -> None:
        self.session = session
        self.version = version
        self.score = session.version_score(version)

    def call(self, name: str, arguments: Document) -> Document:
        handler: Callable[[Document], Document] | None = getattr(self, f"tool_{name}", None)
        if handler is None:
            raise ValueError(f"unknown tool {name}")
        return handler(arguments)

    def tool_notes_in_range(self, arguments: Document) -> Document:
        start, end = _range(arguments)
        version = int(arguments.get("version") or self.version)
        score = self.score if version == self.version else self.session.version_score(version)
        notes = notes_between(score, start, end)
        return {
            "version": version,
            "notes": _rows(score, notes[:MAX_NOTES]),
            "truncated": len(notes) > MAX_NOTES,
        }

    def tool_audio_evidence(self, arguments: Document) -> Document:
        from bass_transcriber.review.evidence import MAX_WINDOW_SECONDS, analyze, load_window

        start, end = _range(arguments)
        end = min(end, start + MAX_WINDOW_SECONDS)
        stem = self.session.stem_audio()
        if stem is not None:
            samples = load_window(stem, start, end)
            source = "separated bass stem"
        else:
            entry = _backing_entry(self.session.original)
            samples = load_window(self.session.original, start, end, archive_entry=entry)
            source = "full mix (no bass stem was kept for this run; evidence is weaker)"
        result = analyze(samples, start, self.score, notes_between(self.score, start, end))
        return {"source": source, "start_seconds": start, "end_seconds": end, **result}

    def tool_model_notes(self, arguments: Document) -> Document:
        from bass_transcriber.export.json import read_notes_json

        start, end = _range(arguments)
        path = self.session.raw_notes()
        if path is None:
            return {"available": False,
                    "reason": "this run kept no raw model notes (ToneLib Only output)"}
        document = read_notes_json(path)
        notes = [
            {"pitch": note.pitch, "name": pitch_name(note.pitch),
             "start": round(note.start_seconds, 3), "end": round(note.end_seconds, 3)}
            for note in document.notes
            if note.start_seconds < end and note.end_seconds > start
        ]
        return {"available": True, "notes": notes[:MAX_NOTES],
                "truncated": len(notes) > MAX_NOTES}

    def tool_check_edits(self, arguments: Document) -> Document:
        edits = parse_edits(_without_nulls(arguments.get("edits", [])))
        result = apply_edits(self.score, edits, profile=self.session.profile,
                             new_id_prefix="new")
        return {
            "edits": [
                {"index": o.index, "applied": o.applied, "result": o.message}
                for o in result.outcomes
            ],
            "changes": [
                {
                    "kind": change.kind,
                    "origin": change.origin,
                    "before": _rows(self.score, [change.before])[0] if change.before else None,
                    "after": _rows(result.score, [change.after])[0] if change.after else None,
                }
                for change in result.changes
            ],
        }


def bar_view(score: SongScore) -> str:
    """The whole song, one bar per line, so repeated passages look alike.

    Each note reads ``beat:pitch@<string><fret>/length``. Beats count from 1 within
    the bar (1.5 is the "and" of beat 1), length is in 32nd-note slots and ``*``
    marks a pinned placement. The ids follow in the same order, at the end of the
    line, so the musical part of two identical bars is identical text. Runs of
    empty bars share one line.
    """
    by_bar: dict[int, list[ScoreNote]] = {}
    for note in sorted(score.notes, key=lambda n: (n.start_slot, n.pitch)):
        by_bar.setdefault(note.start_slot // SLOTS_PER_BAR, []).append(note)
    lines: list[str] = []
    empty_from: int | None = None

    def flush_empty(until: int) -> None:
        if empty_from is not None:
            span = f"{empty_from + 1}" if until == empty_from else f"{empty_from + 1}-{until + 1}"
            lines.append(f"b{span} {_clock(score.seconds_at(empty_from * SLOTS_PER_BAR))} | -")

    for bar in range(len(score.bar_tempos)):
        notes = by_bar.get(bar)
        if not notes:
            empty_from = bar if empty_from is None else empty_from
            continue
        flush_empty(bar - 1)
        empty_from = None
        tokens = []
        for note in notes:
            beat = 1 + (note.start_slot - bar * SLOTS_PER_BAR) / SLOTS_PER_BEAT
            tokens.append(
                f"{beat:g}:{pitch_name(note.pitch)}@{score.string_name(note.string)}{note.fret}"
                f"{'*' if note.pinned else ''}/{note.end_slot - note.start_slot}"
            )
        lines.append(
            f"b{bar + 1} {_clock(score.seconds_at(bar * SLOTS_PER_BAR))} | "
            + " ".join(tokens) + " | " + " ".join(note.id for note in notes)
        )
    flush_empty(len(score.bar_tempos) - 1)
    return "\n".join(lines)


def _clock(seconds: float) -> str:
    minutes, rest = divmod(max(0.0, seconds), 60)
    return f"{int(minutes)}:{rest:04.1f}"


def notes_table(score: SongScore, notes: list[ScoreNote]) -> str:
    """Compact text rows for prompts."""
    lines = []
    for note in notes:
        seconds = score.seconds_at(note.start_slot)
        minutes, rest = divmod(seconds, 60)
        lines.append(
            f"{note.id:>6}  {int(minutes)}:{rest:06.3f}  {score.position(note.start_slot):<22} "
            f"slot {note.start_slot:>5} len {note.end_slot - note.start_slot:>2}  "
            f"{pitch_name(note.pitch):<4}(MIDI {note.pitch})  "
            f"{score.string_name(note.string)} string fret {note.fret}"
            + ("  [pinned]" if note.pinned else "")
        )
    return "\n".join(lines) if lines else "(no notes)"


def _rows(score: SongScore, notes: list[ScoreNote]) -> list[Document]:
    return describe_notes(score, notes)


def _range(arguments: Document) -> tuple[float, float]:
    start = float(arguments["start_seconds"])
    end = float(arguments["end_seconds"])
    if not 0 <= start < end:
        raise ValueError("start_seconds must be at least 0 and before end_seconds")
    return start, min(end, start + MAX_RANGE_SECONDS)


def _without_nulls(edits: object) -> object:
    if not isinstance(edits, list):
        return edits
    return [
        {key: value for key, value in item.items() if value is not None}
        if isinstance(item, dict) else item
        for item in edits
    ]


def _backing_entry(song: Path) -> str:
    import xml.etree.ElementTree as ET
    import zipfile

    with zipfile.ZipFile(song) as archive:
        root = ET.fromstring(archive.read("the_song.dat").rstrip(b"\0"))
    entry = root.findtext("Backing_track1/audio/data_file")
    if not entry:
        raise ValueError("the project has no embedded backing audio")
    return entry


# MCP stdio transport: newline-delimited JSON-RPC 2.0.


def serve(tools: ReviewTools, log: Path | None) -> None:
    for line in sys.stdin.buffer:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        method, identifier = message.get("method"), message.get("id")
        if identifier is None:
            continue  # Notifications need no answer.
        try:
            if method == "initialize":
                result: Document = {
                    "protocolVersion": message.get("params", {}).get(
                        "protocolVersion", "2025-06-18"
                    ),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "bass-review", "version": "1.0.0"},
                }
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                params = message.get("params", {})
                name, arguments = params.get("name", ""), params.get("arguments") or {}
                started = time.monotonic()
                try:
                    value = tools.call(name, arguments)
                    result = {"content": [{"type": "text", "text": json.dumps(value)}]}
                except Exception as error:  # Report tool errors to the model.
                    value = {"error": str(error)}
                    result = {"content": [{"type": "text", "text": str(error)}],
                              "isError": True}
                if log is not None:
                    with log.open("a", encoding="utf-8") as file:
                        file.write(json.dumps({
                            "tool": name, "arguments": arguments,
                            "seconds": round(time.monotonic() - started, 2),
                            "error": value.get("error") if isinstance(value, dict) else None,
                        }) + "\n")
            elif method == "ping":
                result = {}
            else:
                _send({"jsonrpc": "2.0", "id": identifier,
                       "error": {"code": -32601, "message": f"unknown method {method}"}})
                continue
            _send({"jsonrpc": "2.0", "id": identifier, "result": result})
        except Exception as error:
            _send({"jsonrpc": "2.0", "id": identifier,
                   "error": {"code": -32603, "message": str(error)}})


def _send(message: Document) -> None:
    sys.stdout.buffer.write(json.dumps(message).encode("utf-8") + b"\n")
    sys.stdout.buffer.flush()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args(argv)
    session = ReviewSession.load(args.session)
    serve(ReviewTools(session, args.version), args.log)


if __name__ == "__main__":
    main()
