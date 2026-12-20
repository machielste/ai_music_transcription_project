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

from bass_transcriber.native_score import TECHNIQUES
from bass_transcriber.review import native
from bass_transcriber.review.edits import (
    NoteChange,
    apply_edits,
    describe_shape,
    parse_edits,
)
from bass_transcriber.review.native import NativeSongScore
from bass_transcriber.review.score import (
    SLOTS_PER_BAR,
    SLOTS_PER_BEAT,
    ReviewScore,
    ScoreNote,
    SongScore,
    describe_notes,
    notes_between,
    pitch_name,
)
from bass_transcriber.review.session import Session, load_session

Document = dict[str, Any]
MAX_NOTES = 300
MAX_RANGE_SECONDS = 120.0

_TIME_HELP = 'seconds (162.5) or a clock time as a JSON string ("2:42.5")'
_RANGE_PROPERTIES: Document = {
    "start_seconds": {"type": ["number", "string"],
                      "description": f"Song time where the range begins, in {_TIME_HELP}"},
    "end_seconds": {"type": ["number", "string"],
                    "description": f"Song time where the range ends, in {_TIME_HELP}"},
}
_RANGE = {
    "type": "object",
    "properties": _RANGE_PROPERTIES,
    "required": ["start_seconds", "end_seconds"],
}
_PROPERTIES: Document = {
    "op": {"type": "string", "enum": ["add", "delete", "change"]},
    "note": {"type": ["string", "null"]},
    "pitch": {"type": ["integer", "null"]},
    "string": {"type": ["string", "integer", "null"],
               "description": 'String letter such as "A", or its Guitar Pro number'},
    "fret": {"type": ["integer", "null"]},
    "start_slot": {"type": ["integer", "null"]},
    "end_slot": {"type": ["integer", "null"]},
    "origin": {"type": "string", "enum": ["requested", "own"]},
    "comment": {"type": ["string", "null"]},
    "reason": {"type": ["string", "null"]},
}
_EDIT_SCHEMA: Document = {
    "type": "object", "properties": _PROPERTIES, "required": ["op", "origin"],
}
_POSITION = {"type": ["string", "number", "null"],
             "description": 'A position such as "b12:2.5", or exact seconds'}
NATIVE_EDIT_FIELDS: Document = {
    "start": _POSITION,
    "end": _POSITION,
    "techniques": {
        "type": ["array", "null"], "items": {"type": "string", "enum": list(TECHNIQUES)},
        "description": "Everything that applies to the note afterwards; [] clears, null keeps",
    },
    "slide_to": {"type": ["integer", "null"], "description": "Fret a pitched slide lands on"},
    "slide_unpitched_to": {"type": ["integer", "null"],
                           "description": "Fret an unpitched slide trails off towards"},
    "clear_slide": {"type": ["boolean", "null"], "description": "true removes the slide"},
    "slide_path": {
        "type": ["array", "null"],
        "items": {"type": "object", "properties": {"at": _POSITION, "fret": {"type": "integer"}},
                  "required": ["at", "fret"]},
        "description": ("Points a slide passes before slide_to, or before it trails off "
                        "towards slide_unpitched_to, in time order, inside the note; [] "
                        "removes them, null keeps them"),
    },
}


def native_edit_fields(properties: Document) -> Document:
    """An edit's JSON properties for a native score: times and techniques, not slots."""
    return {**{key: value for key, value in properties.items()
               if key not in ("start_slot", "end_slot")}, **NATIVE_EDIT_FIELDS}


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
                **_RANGE_PROPERTIES,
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
            "one line per edit (what it did, or why it was rejected), every automatic side "
            "effect on notes no edit named (re-fingered neighbours, shortened sustains), and "
            "each changed bar as it would read afterwards, in the bar-view notation. Run your "
            "whole final edit list through it in one call."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"edits": {"type": "array", "items": _EDIT_SCHEMA}},
            "required": ["edits"],
        },
    },
]


CHECK_LINES: Document = {
    "name": "check_lines",
    "description": (
        "Read rewritten bars back without saving anything. Reports lines that cannot be "
        "read, sustains that end at the next note on their string, player-requested notes "
        "that stay, how many notes change, and which notes would be removed. Run your final "
        "lines through it in one call."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {"lines": {"type": "array", "items": {"type": "string"}}},
        "required": ["lines"],
    },
}


def tools_for(score: ReviewScore, *, whole_song: bool = False) -> list[Document]:
    """The tool descriptions, with the edit fields that fit the score's format."""
    if whole_song:
        return [CHECK_LINES if tool["name"] == "check_edits" else tool for tool in TOOLS]
    if not isinstance(score, NativeSongScore):
        return TOOLS
    edit = {**_EDIT_SCHEMA, "properties": native_edit_fields(_PROPERTIES)}
    schema = {"type": "object", "properties": {"edits": {"type": "array", "items": edit}},
              "required": ["edits"]}
    return [{**tool, "inputSchema": schema} if tool["name"] == "check_edits" else tool
            for tool in TOOLS]


class ReviewTools:
    def __init__(self, session: Session, version: int, *, whole_song: bool = False) -> None:
        self.session = session
        self.descriptions = tools_for(session.version_score(version), whole_song=whole_song)
        self.version = version
        self.score = session.version_score(version)

    def call(self, name: str, arguments: Document) -> Document:
        handler: Callable[[Document], Document] | None = getattr(self, f"tool_{name}", None)
        if handler is None or all(tool["name"] != name for tool in self.descriptions):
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
            archive, entry = self.session.backing()
            samples = load_window(archive, start, end, archive_entry=entry)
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
        """A compact dry run: large edit lists must fit in one tool result."""
        edits = parse_edits(_without_nulls(arguments.get("edits", [])),
                            self.score.string_numbers,
                            native=isinstance(self.score, NativeSongScore))
        result = apply_edits(self.score, edits, profile=self.session.profile,
                             new_id_prefix="new")
        bars = sorted({
            self.score.bar_of(note.start)
            for change in result.changes for note in (change.before, change.after) if note
        })
        return {
            "applied": result.applied_count,
            "rejected": len(result.outcomes) - result.applied_count,
            "edits": [
                f"#{o.index} {'ok' if o.applied else 'REJECTED'}: {o.message}"
                for o in result.outcomes
            ],
            "side_effects": [
                _side_effect(self.score, change) for change in result.changes if change.automatic
            ],
            "bars_after": [bar_line(result.score, bar) for bar in bars],
        }


    def tool_check_lines(self, arguments: Document) -> Document:
        """A dry run of a whole-song rewrite."""
        from bass_transcriber.review.rewrite import read_rewrite

        assert isinstance(self.score, NativeSongScore)
        result = read_rewrite(self.score, [str(line) for line in arguments.get("lines", [])],
                              new_id_prefix="new")
        kinds = [change.kind for change in result.changes]
        removed = [native.token(self.score, change.before) + " " +
                   self.score.position(change.before.start)
                   for change in result.changes if change.kind == "removed" and change.before]
        return {
            "unreadable_lines": list(result.rejected),
            "notes_the_player_asked_for": list(result.protected),
            "shortened": list(result.trimmed)[:MAX_NOTES],
            "legato_marks_dropped": list(result.unlinked)[:MAX_NOTES],
            "changes": {kind: kinds.count(kind) for kind in sorted(set(kinds))},
            "removed": removed[:MAX_NOTES],
        }


def bar_view(score: ReviewScore) -> str:
    """The whole song, one bar per line, so repeated passages look alike."""
    return native.view(score) if isinstance(score, NativeSongScore) else _slot_view(score)


def bar_line(score: ReviewScore, bar: int) -> str:
    """One bar in the bar-view notation, by its :meth:`ReviewScore.bar_of` number."""
    if isinstance(score, NativeSongScore):
        return native.line_text(score, bar, native.notes_by_line(score).get(bar, []))
    return _bar_line(score, bar, _notes_by_bar(score).get(bar, []))


def _slot_view(score: ReviewScore) -> str:
    """The view of a ToneLib score.

    Each note reads ``beat:pitch@<string>:<fret>/length``, for example
    ``2.25:B1@A:2/15`` is B1 on the A string at fret 2. Beats count from 1 within
    the bar (1.5 is the "and" of beat 1), length is in 32nd-note slots and ``*``
    marks a pinned placement. The ids follow in the same order, at the end of the
    line, so the musical part of two identical bars is identical text. Runs of
    empty bars share one line.
    """
    assert isinstance(score, SongScore)
    by_bar = _notes_by_bar(score)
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
        lines.append(_bar_line(score, bar, notes))
    flush_empty(len(score.bar_tempos) - 1)
    return "\n".join(lines)


def _notes_by_bar(score: ReviewScore) -> dict[int, list[ScoreNote]]:
    by_bar: dict[int, list[ScoreNote]] = {}
    for note in sorted(score.notes, key=lambda n: (n.start_slot, n.pitch)):
        by_bar.setdefault(note.start_slot // SLOTS_PER_BAR, []).append(note)
    return by_bar


def _bar_line(score: ReviewScore, bar: int, notes: list[ScoreNote]) -> str:
    start = f"b{bar + 1} {_clock(score.seconds_at(bar * SLOTS_PER_BAR))} | "
    if not notes:
        return start + "-"
    tokens = []
    for note in notes:
        beat = 1 + (note.start_slot - bar * SLOTS_PER_BAR) / SLOTS_PER_BEAT
        tokens.append(
            f"{beat:g}:{pitch_name(note.pitch)}@{_place(score, note)}"
            f"{'*' if note.pinned else ''}/{note.end_slot - note.start_slot}"
        )
    return start + " ".join(tokens) + " | " + " ".join(note.id for note in notes)


def _place(score: ReviewScore, note: ScoreNote) -> str:
    return f"{score.string_name(note.string)}:{note.fret}"


def _length(score: ReviewScore, note: ScoreNote) -> str:
    if isinstance(score, NativeSongScore):
        return native.shown_timing(score, note)[1]
    return str(note.end_slot - note.start_slot)


def _side_effect(score: ReviewScore, change: NoteChange) -> str:
    note = change.after or change.before
    assert note is not None
    where = f"{note.id} {pitch_name(note.pitch)} {score.position(note.start)}"
    before, after = change.before, change.after
    if before is None or after is None:
        return f"{where}: {change.kind}"
    parts = []
    if (before.string, before.fret) != (after.string, after.fret):
        parts.append(f"re-fingered {_place(score, before)} -> {_place(score, after)}")
    if (before.start, before.end) != (after.start, after.end):
        unit = "slots"
        if isinstance(score, NativeSongScore):
            unit = "beats" if score.grid.has_beats else "seconds"
        parts.append(f"length {_length(score, before)} -> {_length(score, after)} {unit} "
                     "(a new attack ends it)")
    return f"{where}: {', '.join(parts) or change.kind}"


def _clock(seconds: float) -> str:
    minutes, rest = divmod(max(0.0, seconds), 60)
    return f"{int(minutes)}:{rest:04.1f}"


def notes_table(score: ReviewScore, notes: list[ScoreNote]) -> str:
    """Compact text rows for prompts."""
    slots = isinstance(score, SongScore)
    lines = []
    for note in notes:
        seconds = score.seconds_at(note.start)
        minutes, rest = divmod(seconds, 60)
        timing = (f"slot {note.start_slot:>5} len {note.end_slot - note.start_slot:>2}" if slots
                  else f"to {note.end:.3f}s ({_length(score, note)})")
        lines.append(
            f"{note.id:>6}  {int(minutes)}:{rest:06.3f}  {score.position(note.start):<22} "
            f"{timing}  {pitch_name(note.pitch):<4}(MIDI {note.pitch})  "
            f"{score.string_name(note.string)} string fret {note.fret}{describe_shape(note)}"
            + ("  [pinned]" if note.pinned else "")
        )
    return "\n".join(lines) if lines else "(no notes)"


def _rows(score: ReviewScore, notes: list[ScoreNote]) -> list[Document]:
    return describe_notes(score, notes)


def seconds_value(value: object) -> float:
    """Song seconds from a number, a numeric string or a clock time such as ``"2:42.5"``."""
    if isinstance(value, bool):
        raise ValueError(f"not a time: {value!r}")
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        text = value.strip().strip("\"'").strip()  # Tolerate quotes inside the string.
        try:
            if ":" not in text:
                return float(text)
            minutes, seconds = text.split(":")
            if not minutes.strip().isdigit():
                raise ValueError
            return int(minutes) * 60 + float(seconds)
        except ValueError:
            pass
    raise ValueError(f"not a time: {value!r}; use seconds (162.5) or \"m:ss\" (\"2:42.5\")")


def _range(arguments: Document) -> tuple[float, float]:
    start = seconds_value(arguments["start_seconds"])
    end = seconds_value(arguments["end_seconds"])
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
                result = {"tools": tools.descriptions}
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
    parser.add_argument("--whole-song", action="store_true")
    args = parser.parse_args(argv)
    session = load_session(args.session)
    serve(ReviewTools(session, args.version, whole_song=args.whole_song), args.log)


if __name__ == "__main__":
    main()
