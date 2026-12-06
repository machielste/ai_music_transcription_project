"""One AI pass: turn pending comments into edits and write the next version.

The pass runs headless Claude Code (``claude -p``) with no built-in tools,
only the read-only review tools in :mod:`bass_transcriber.review.tools`. Its
structured answer is validated and applied here; the model never writes files.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from bass_transcriber.review.edits import apply_edits, parse_edits
from bass_transcriber.review.guidance import DEFAULT_GUIDANCE, load_guidance
from bass_transcriber.review.score import SongScore, notes_between
from bass_transcriber.review.session import ReviewSession, write_json
from bass_transcriber.review.tools import bar_view, notes_table, seconds_value

Document = dict[str, Any]
Progress = Callable[[str], None]
Runner = Callable[[Path, str, Document, Progress], Document]
TIMEOUT_SECONDS = 20 * 60
CONTEXT_BEFORE = 8.0
CONTEXT_AFTER = 3.0
DEFAULT_EFFORT = "high"
MAX_REPLY_CHARS = 2000
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

RESULT_SCHEMA: Document = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "One sentence describing this revision for the version list",
        },
        "replies": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "comment": {"type": "string"},
                    "status": {"type": "string",
                               "enum": ["done", "partly", "not_done", "question"]},
                    "reply": {"type": "string"},
                },
                "required": ["comment", "status", "reply"],
            },
        },
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["add", "delete", "change"]},
                    "note": {"type": ["string", "null"]},
                    "pitch": {"type": ["integer", "null"]},
                    "string": {"type": ["string", "integer", "null"],
                               "description": 'String letter such as "A", or its number'},
                    "fret": {"type": ["integer", "null"]},
                    "start_slot": {"type": ["integer", "null"]},
                    "end_slot": {"type": ["integer", "null"]},
                    "origin": {
                        "type": "string", "enum": ["requested", "own"],
                        "description": "requested: a comment asked for it; own: your own fix",
                    },
                    "comment": {"type": ["string", "null"],
                                "description": "The comment a requested edit serves"},
                    "reason": {"type": "string"},
                },
                "required": ["op", "origin", "reason"],
            },
        },
        "own_fixes": {
            "type": "array",
            "description": "Every change you made on your own initiative, grouped by passage",
            "items": {
                "type": "object",
                "properties": {
                    "where": {"type": "string", "description": "Bars and times"},
                    "what": {"type": "string", "description": "What you changed and why"},
                },
                "required": ["where", "what"],
            },
        },
    },
    "required": ["summary", "replies", "edits", "own_fixes"],
}

_TOOL_PROGRESS = {
    "notes_in_range": "Reading the notes",
    "audio_evidence": "Listening to the bass",
    "model_notes": "Comparing with the model's raw notes",
    "check_edits": "Checking the edits",
}


def revise(
    session: ReviewSession,
    base_version: int,
    comment_ids: list[str] | None = None,
    *,
    runner: Runner | None = None,
    progress: Progress = lambda message: None,
) -> Document:
    """Run one pass over pending comments. Returns what happened, for the player."""
    if session.original_changed():
        raise ValueError("the original project changed after this review started")
    pending = [c for c in session.comments() if c["status"] == "pending"]
    if comment_ids is not None:
        pending = [c for c in pending if c["id"] in comment_ids]
    if not pending:
        raise ValueError("there are no pending comments to work on")
    score = session.version_score(base_version)
    guidance, _ = load_guidance()
    job = session.begin_job(base_version, [c["id"] for c in pending])
    folder = session.root / "jobs" / str(job["id"])
    stop = threading.Event()

    def report(message: str) -> None:
        session.update_job(job, message=message)
        progress(message)

    def heartbeat() -> None:
        while not stop.wait(15):
            session.update_job(job)

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        folder.mkdir(parents=True)
        prompt = build_prompt(session, score, base_version, pending, guidance)
        (folder / "prompt.md").write_text(prompt, encoding="utf-8")
        report("Asking Claude to revise the transcription")
        answer = (runner or run_claude)(folder, prompt, _tool_config(session, base_version, folder),
                                        report)
        write_json(folder / "answer.json", answer)
        edits = parse_edits(_strip_nulls(answer.get("edits", [])), score.string_numbers)
        known = {c["id"] for c in pending}
        replies = [
            {"comment": str(r.get("comment")), "status": str(r.get("status", "done")),
             "reply": str(r.get("reply", ""))[:MAX_REPLY_CHARS]}
            for r in answer.get("replies", []) if r.get("comment") in known
        ]
        summary = str(answer.get("summary", ""))[:300]
        own_fixes = [
            {"where": str(f.get("where", ""))[:200],
             "what": str(f.get("what", ""))[:MAX_REPLY_CHARS]}
            for f in answer.get("own_fixes", []) if isinstance(f, dict)
        ]
        report("Applying the edits and re-fingering")
        result = apply_edits(score, edits, profile=session.profile,
                             new_id_prefix=f"v{max(session.version_numbers()) + 1}-")
        failed = [
            {"edit": o.index, "error": o.message} for o in result.outcomes if not o.applied
        ]
        if not result.changes:
            outcome: Document = {"state": "no_changes", "version": None, "summary": summary,
                                 "replies": replies, "failed_edits": failed}
        else:
            report("Writing the new version")
            version = session.write_version(
                base_version, result, comments=sorted(known), replies=replies,
                summary=summary, job=str(job["id"]), own_fixes=own_fixes, guidance=guidance,
            )
            own = sum(change.origin == "own" for change in result.changes)
            outcome = {"state": "done", "version": version["number"], "summary": summary,
                       "replies": replies, "own_fixes": own_fixes, "failed_edits": failed,
                       "changes": len(result.changes), "own_changes": own}
        session.update_job(job, state="done", message="Finished", result=outcome)
        return outcome
    except BaseException as error:
        session.update_job(job, state="failed", message=str(error) or type(error).__name__)
        raise
    finally:
        stop.set()


def apply_manual_edits(session: ReviewSession, base_version: int, edits_file: Path) -> Document:
    """Apply an edits JSON file (a list, or ``{"edits": [...]}``) as a new version."""
    payload = json.loads(edits_file.read_text(encoding="utf-8"))
    score = session.version_score(base_version)
    edits = parse_edits(payload.get("edits") if isinstance(payload, dict) else payload,
                        score.string_numbers)
    job = session.begin_job(base_version, [])
    try:
        result = apply_edits(score, edits, profile=session.profile,
                             new_id_prefix=f"v{max(session.version_numbers()) + 1}-")
        failed = [{"edit": o.index, "error": o.message} for o in result.outcomes if not o.applied]
        number = None
        if result.changes:
            number = session.write_version(base_version, result, comments=[], replies=[],
                                           summary=f"Manual edits from {edits_file.name}",
                                           job=None)["number"]
        outcome = {"state": "done" if number else "no_changes", "version": number,
                   "failed_edits": failed, "changes": len(result.changes)}
        session.update_job(job, state="done", message="Finished", result=outcome)
        return outcome
    except BaseException as error:
        session.update_job(job, state="failed", message=str(error) or type(error).__name__)
        raise


def build_prompt(session: ReviewSession, score: SongScore, version: int,
                 comments: list[Document], guidance: str | None = None) -> str:
    strings = ", ".join(
        f"{score.string_name(number)} (number {number}, open MIDI {pitch})"
        for number, pitch in score.strings
    )
    tempos = sorted(score.bar_tempos)
    tempo = tempos[len(tempos) // 2]
    minutes, seconds = divmod(score.duration_seconds, 60)
    evidence = (
        "A separated bass stem is available for audio_evidence."
        if session.stem_audio() else
        "No bass stem was kept for this run; audio_evidence analyses the full mix."
    )
    if session.raw_notes():
        evidence += " The model's raw notes are available through model_notes."
    sections = [
        _INSTRUCTIONS,
        "## The player's standing instructions",
        "These apply to every pass and set how freely you may fix things beyond the "
        "comments. They take precedence over the defaults above.\n\n"
        + "\n".join(f"> {line}" for line in (guidance or DEFAULT_GUIDANCE).splitlines()),
        "## Song",
        f"{score.title}. {len(score.strings)}-string bass tuned {score.tuning_name}. "
        f"Strings, highest first: {strings}. Frets 0-24. In edits, name a string by its "
        'letter ("A"), as the bar view does.',
        f"4/4 at about {tempo:g} BPM, {len(score.bar_tempos)} bars, "
        f"{int(minutes)}:{seconds:04.1f} long. Bar N starts at slot 32*(N-1). "
        f"Fingering style: {session.profile or 'lowest fret'}.",
        evidence,
        f"You are editing version {version}.",
        "## The whole song, one bar per line",
        _BAR_LEGEND,
        "```\n" + bar_view(score) + "\n```",
        "## Comments to work on",
    ]
    for comment in comments:
        start = max(0.0, comment["time"] - CONTEXT_BEFORE)
        end = comment["time"] + CONTEXT_AFTER
        sections.append(
            f"### Comment {comment['id']}\n"
            f"Paused at {_clock(comment['time'])} ({comment['position']}) while playing "
            f"version {comment['version']}:\n> {comment['text']}\n\n"
            f"Notes of version {version} from {_clock(start)} to {_clock(end)}, in detail:\n"
            "```\n" + notes_table(score, notes_between(score, start, end)) + "\n```"
        )
    history = _history(session, version)
    if history:
        sections += ["## Earlier rounds (oldest first)", *history]
    return "\n\n".join(sections) + "\n"


_INSTRUCTIONS = """\
You are revising an automatic bass transcription. The player listened to it in a
tab player, paused, and dictated comments. The comments came from speech
recognition and can contain recognition mistakes ("for" for 4, "fred" for fret,
"a string" for the A string); read them as a bassist would.

## Time and positions
- A comment's time is the playhead when the player paused. The passage they mean
  usually ends at or a few seconds before that point. Unless the comment names a
  place or says otherwise, look at the preceding ~6 seconds first.
- Slots: 1 slot = a 32nd note, 8 slots per beat, 32 per bar. A length of 8 is a
  quarter note, 4 an eighth, 2 a sixteenth.
- A comment can also apply song-wide ("every time this riff comes back").

## Edits: the only way to change the song
- {"op":"delete","note":"n123"}
- {"op":"add","pitch":40,"start_slot":1290,"end_slot":1294} adds a note whose
  fingering is chosen automatically. Give "string" and "fret" as well when you
  want it in a particular place.
- {"op":"change","note":"n123", ...} with any of pitch, start_slot, end_slot,
  string, fret. "string" is the string's letter, e.g. {"string":"A","fret":2}.
  Giving string and fret sets where the note is played and keeps its pitch
  unless you also change the pitch; a placement that does not sound the pitch is
  rejected. Giving a note's current string and fret keeps it where it is.
- Every edit carries an "origin" and a short "reason". "requested" means a
  comment asked for it; give that comment's id in "comment". "own" means you
  decided it yourself.
- Requested placements are pinned (* in the bar view): only a comment can change
  them, and own edits may never touch a pinned note. Every placement you set,
  requested or own, also stays put when later edits re-finger around it.
- Other notes within a bar of an edit may be re-fingered automatically with the
  run's fingering style. check_edits lists every such side effect. If one moves
  a note you want to stay, add an edit with that note's current string and fret.
  A new attack ends notes still sounding at that moment, except notes that start
  together (chords).

## How to work
- The whole song is in this prompt, one bar per line. Find what a comment refers
  to by reading it yourself and judging it musically. When a comment applies to
  every occurrence of a riff or pattern, go through the entire song. Repeats are
  often not exact: a different last note, a fill, a shifted or missing note from
  the transcription, an octave error, a transposition. Decide case by case
  whether the player's intent applies.
- Tools: notes_in_range gives exact times and slots for any passage, also of an
  earlier version; audio_evidence measures the bass recording, which you cannot
  hear; model_notes lists the transcription model's raw output; check_edits
  validates your edits, lists the side effects and shows each changed bar as it
  would read. Tool times are seconds or a clock-time string, for example
  {"start_seconds": 162.5} or {"start_seconds": "2:42.5"}.
- Comments come first. Beyond them, the player's standing instructions below
  decide how freely you may fix other things on your own. Mark every such edit
  "own" and describe it in own_fixes (where and what, grouped by passage), so the
  player can review it. Applying a comment beyond the place it literally names
  is also an own fix. Do not undo or redo what earlier rounds did at the
  player's request.
- audio_evidence is heuristic. Use it to find exact attacks and octaves, but
  prefer the player's description when they clearly say what they hear.
- If a comment is too ambiguous to act on safely, make no edits for it and ask a
  short question in its reply (status "question").
- Run your whole final edit list through check_edits in one call, fix any
  rejected edit and any unwanted side effect, and return that same list.
- Reply to every comment in plain sentences the player will read in the player's
  sidebar. Mention bars and times, not note ids. When you applied a change in
  several places, list the bars, and name any similar passages you deliberately
  left alone and why, e.g. "Moved the riff up to the 7th fret in bars 12, 20, 28
  and 44. Left bar 36 as it was: it is played an octave lower there."
- Return the summary, one reply per comment, the edits and own_fixes (empty when
  you fixed nothing on your own)."""


_BAR_LEGEND = """\
Each line is one bar: "b<bar> <time> | notes | note ids". A note reads
beat:pitch@string:fret/length, so 2.25:B1@A:2/15 is the pitch B1 played on the A
string at fret 2. Beats count from 1 within the bar (1.5 is the "and" of beat 1,
1.25 the second sixteenth), length is in 32nd-note slots (8 is a quarter note),
and * marks a pinned placement. The ids at the end list the same
notes in the same order. Runs of empty bars share one line ("-")."""


def _history(session: ReviewSession, version: int) -> list[str]:
    lineage: list[int] = []
    current: int | None = version
    while current is not None and current > 1:
        lineage.append(current)
        current = session.version(current).get("parent")
    comments = {c["id"]: c for c in session.comments()}
    lines = []
    for number in reversed(lineage):
        record = session.version(number)
        replies = {r["comment"]: r for r in record.get("replies", [])}
        parts = [f"Version {number} (from version {record.get('parent')}): "
                 f"{record.get('summary', '')}"]
        for comment_id in record.get("comments", []):
            comment = comments.get(comment_id, {})
            reply = replies.get(comment_id, {})
            parts.append(
                f"- At {_clock(comment.get('time', 0.0))}: \"{comment.get('text', '')}\" "
                f"-> {reply.get('status', '?')}: {reply.get('reply', '')}"
            )
        for fix in record.get("own_fixes", []):
            parts.append(f"- Fixed on your own, {fix.get('where', '')}: {fix.get('what', '')}")
        lines.append("\n".join(parts))
    return lines


def _clock(seconds: float) -> str:
    minutes, rest = divmod(max(0.0, seconds), 60)
    return f"{int(minutes)}:{rest:04.1f}"


def _strip_nulls(edits: object) -> object:
    if not isinstance(edits, list):
        return edits
    return [
        {k: v for k, v in item.items() if v is not None} if isinstance(item, dict) else item
        for item in edits
    ]


def _tool_config(session: ReviewSession, version: int, folder: Path) -> Document:
    return {
        "mcpServers": {
            "review": {
                "command": sys.executable,
                "args": [
                    "-m", "bass_transcriber.review.tools",
                    "--session", str(session.root),
                    "--version", str(version),
                    "--log", str(folder / "tool-calls.jsonl"),
                ],
            }
        }
    }


def run_claude(folder: Path, prompt: str, tool_config: Document, progress: Progress) -> Document:
    """Run headless Claude Code with only the review tools and return its structured answer."""
    executable = os.environ.get("BASS_REVIEW_CLAUDE") or shutil.which("claude")
    if not executable:
        raise RuntimeError("Claude Code (claude) is not on PATH; install it and sign in")
    config = folder / "mcp.json"
    write_json(config, tool_config)
    command = [
        executable, "-p",
        "--output-format", "stream-json", "--verbose",
        "--json-schema", json.dumps(RESULT_SCHEMA, separators=(",", ":")),
        "--tools", "",
        "--mcp-config", str(config), "--strict-mcp-config",
        "--allowedTools", "mcp__review",
        "--permission-prompts", "none",
        "--setting-sources", "",
        "--no-session-persistence",
    ]
    if model := os.environ.get("BASS_REVIEW_MODEL"):
        command += ["--model", model]
    effort = os.environ.get("BASS_REVIEW_EFFORT", DEFAULT_EFFORT)
    if effort and effort != "default":
        command += ["--effort", effort]
    transcript = folder / "claude-stream.jsonl"
    stderr = folder / "claude-stderr.txt"
    with transcript.open("w", encoding="utf-8") as log, stderr.open("w", encoding="utf-8") as err:
        process = subprocess.Popen(
            command, cwd=folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
            text=True, encoding="utf-8", creationflags=NO_WINDOW,
        )
        timer = threading.Timer(TIMEOUT_SECONDS, process.kill)
        timer.start()
        result: Document | None = None
        try:
            assert process.stdin is not None and process.stdout is not None
            process.stdin.write(prompt)
            process.stdin.close()
            for line in process.stdout:
                log.write(line)
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("type") == "result":
                    result = event
                elif event.get("type") == "assistant":
                    for block in event.get("message", {}).get("content", []):
                        if block.get("type") == "tool_use" and (text := _describe_tool(block)):
                            progress(text)
            process.wait()
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
    if result is None:
        detail = stderr.read_text(encoding="utf-8").strip()[-500:]
        raise RuntimeError(f"Claude ended without an answer. {detail}".strip())
    if result.get("is_error") or not isinstance(result.get("structured_output"), dict):
        detail = str(result.get("result", ""))[:500]
        raise RuntimeError(f"Claude could not finish the revision: {detail}")
    answer: Document = result["structured_output"]
    return answer


def _describe_tool(block: Document) -> str | None:
    name = str(block.get("name", "")).rsplit("__", 1)[-1]
    if name == "StructuredOutput":
        return "Writing the replies"
    if name not in _TOOL_PROGRESS:
        return None
    text = _TOOL_PROGRESS[name]
    arguments = block.get("input") or {}
    if "start_seconds" in arguments and "end_seconds" in arguments:
        try:
            text += f" {_clock(seconds_value(arguments['start_seconds']))}–"
            text += _clock(seconds_value(arguments["end_seconds"]))
        except ValueError:
            pass
    if name == "check_edits":
        text += f" ({len(arguments.get('edits', []))})"
    return text
