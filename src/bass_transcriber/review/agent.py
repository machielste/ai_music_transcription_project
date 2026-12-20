"""One AI pass: turn pending comments into edits and write the next version.

The pass runs headless Claude Code (``claude -p``) with no built-in tools,
only the read-only review tools in :mod:`bass_transcriber.review.tools`. Its
structured answer is validated and applied here; the model never writes files.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path

from bass_transcriber.review.edits import apply_edits, parse_edits
from bass_transcriber.review.guidance import DEFAULT_GUIDANCE, load_guidance
from bass_transcriber.review.jobs import Cancelled, Progress, running_job
from bass_transcriber.review.native import SLOTS_PER_BEAT, NativeSongScore, legend
from bass_transcriber.review.score import ReviewScore, SongScore, notes_between
from bass_transcriber.review.session import Document, Session, write_json
from bass_transcriber.review.tools import (
    bar_view,
    native_edit_fields,
    notes_table,
    seconds_value,
)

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
    "check_lines": "Reading back the new bars",
}


def revise(
    session: Session,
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
    native = isinstance(score, NativeSongScore)
    guidance, _ = load_guidance()
    with running_job(session, base_version, [c["id"] for c in pending], progress) as job:
        prompt = build_prompt(session, score, base_version, pending, guidance)
        (job.folder / "prompt.md").write_text(prompt, encoding="utf-8")
        job.report("Asking Claude to revise the transcription")
        run = runner or partial(run_claude, schema=result_schema(score), cancelled=job.cancelled)
        answer = run(job.folder, prompt, tool_config(session, base_version, job.folder),
                     job.report)
        job.check()
        write_json(job.folder / "answer.json", answer)
        edits = parse_edits(_strip_nulls(answer.get("edits", [])), score.string_numbers,
                            native=native)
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
        job.report("Applying the edits and re-fingering")
        result = apply_edits(score, edits, profile=session.profile,
                             new_id_prefix=f"v{max(session.version_numbers()) + 1}-")
        failed = [
            {"edit": o.index, "error": o.message} for o in result.outcomes if not o.applied
        ]
        if not result.changes:
            return job.finish({"state": "no_changes", "version": None, "summary": summary,
                               "replies": replies, "failed_edits": failed})
        job.report("Writing the new version")
        version = session.write_version(
            base_version, result, comments=sorted(known), replies=replies,
            summary=summary, job=job.id, own_fixes=own_fixes, guidance=guidance,
            details={"mode": "review", **job.runner_details()},
        )
        own = sum(change.origin == "own" for change in result.changes)
        return job.finish({"state": "done", "version": version["number"], "summary": summary,
                           "replies": replies, "own_fixes": own_fixes, "failed_edits": failed,
                           "changes": len(result.changes), "own_changes": own})


def apply_manual_edits(session: Session, base_version: int, edits_file: Path) -> Document:
    """Apply an edits JSON file (a list, or ``{"edits": [...]}``) as a new version."""
    payload = json.loads(edits_file.read_text(encoding="utf-8"))
    score = session.version_score(base_version)
    edits = parse_edits(payload.get("edits") if isinstance(payload, dict) else payload,
                        score.string_numbers, native=isinstance(score, NativeSongScore))
    with running_job(session, base_version, [], lambda message: None, mode="manual") as job:
        result = apply_edits(score, edits, profile=session.profile,
                             new_id_prefix=f"v{max(session.version_numbers()) + 1}-")
        failed = [{"edit": o.index, "error": o.message} for o in result.outcomes if not o.applied]
        number = None
        if result.changes:
            number = session.write_version(
                base_version, result, comments=[], replies=[],
                summary=f"Manual edits from {edits_file.name}", job=job.id,
                details={"mode": "manual"},
            )["number"]
        return job.finish({"state": "done" if number else "no_changes", "version": number,
                           "failed_edits": failed, "changes": len(result.changes)})


def result_schema(score: ReviewScore) -> Document:
    """The structured answer a pass must give, with edit fields for the score's format."""
    if not isinstance(score, NativeSongScore):
        return RESULT_SCHEMA
    schema: Document = copy.deepcopy(RESULT_SCHEMA)
    edit = schema["properties"]["edits"]["items"]
    edit["properties"] = native_edit_fields(edit["properties"])
    return schema


def build_prompt(session: Session, score: ReviewScore, version: int,
                 comments: list[Document], guidance: str | None = None) -> str:
    evidence = (
        "A separated bass stem is available for audio_evidence."
        if session.stem_audio() else
        "No bass stem was kept for this run; audio_evidence analyses the full mix."
    )
    if session.raw_notes():
        evidence += " The model's raw notes are available through model_notes."
    sections = [
        _INTRODUCTION + (_NATIVE_RULES if isinstance(score, NativeSongScore) else _SLOT_RULES)
        + _HOW_TO_WORK,
        "## The player's standing instructions",
        "These apply to every pass and set how freely you may fix things beyond the "
        "comments. They take precedence over the defaults above.\n\n"
        + "\n".join(f"> {line}" for line in (guidance or DEFAULT_GUIDANCE).splitlines()),
        "## Song",
        describe_bass(score) + ' In edits, name a string as the bar view does ("A").',
        describe_timing(score) + f" Fingering style: {session.profile or 'lowest fret'}.",
        evidence,
        f"You are editing version {version}.",
        "## The whole song, one bar per line",
        legend(score) if isinstance(score, NativeSongScore) else _BAR_LEGEND,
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
    rounds = history(session, version)
    if rounds:
        sections += ["## Earlier rounds (oldest first)", *rounds]
    return "\n\n".join(sections) + "\n"


def describe_bass(score: ReviewScore) -> str:
    strings = ", ".join(
        f"{score.string_name(number)} (number {number}, open MIDI {pitch})"
        for number, pitch in score.strings
    )
    return (f"{score.title}. {len(score.strings)}-string bass tuned {score.tuning_name}. "
            f"Strings, highest first: {strings}. Frets 0-24.")


def describe_timing(score: ReviewScore) -> str:
    minutes, seconds = divmod(score.duration_seconds, 60)
    length = f"{int(minutes)}:{seconds:04.1f} long"
    if isinstance(score, SongScore):
        tempos = sorted(score.bar_tempos)
        return (f"4/4 at about {tempos[len(tempos) // 2]:g} BPM, {len(score.bar_tempos)} bars, "
                f"{length}. Bar N starts at slot 32*(N-1).")
    assert isinstance(score, NativeSongScore)
    if not score.grid.has_beats:
        return f"The recording is {length}. Its beats are not known."
    tempo = 60 / (SLOTS_PER_BEAT * score.mean_seconds_per_slot)
    text = f"About {tempo:.0f} beats per minute, following the recording, {length}."
    if score.grid.has_bars:
        text += f" {len(score.grid.downbeats)} detected bar lines."
    return text


_INTRODUCTION = """\
You are revising an automatic bass transcription. The player listened to it in a
tab player, paused, and dictated comments. The comments came from speech
recognition and can contain recognition mistakes ("for" for 4, "fred" for fret,
"a string" for the A string); read them as a bassist would.

"""

_SLOT_RULES = """\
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

"""

_NATIVE_RULES = """\
## Time and positions
- A comment's time is the playhead when the player paused. The passage they mean
  usually ends at or a few seconds before that point. Unless the comment names a
  place or says otherwise, look at the preceding ~6 seconds first.
- The recording is the clock. Every note has an exact start and end in seconds.
  Bars and beats are a ruler over it: "b12:2.5" is bar 12, halfway between beats
  2 and 3. Beats follow the players, so they are not evenly spaced.
- A comment can also apply song-wide ("every time this riff comes back").

## Edits: the only way to change the song
- {"op":"delete","note":"n123"}
- {"op":"add","pitch":40,"start":"b12:2.5","end":"b12:3"} adds a note whose
  fingering is chosen automatically. Give "string" and "fret" as well when you
  want it in a particular place.
- {"op":"change","note":"n123", ...} with any of pitch, start, end, string, fret,
  techniques, slide_to, slide_path, slide_unpitched_to, clear_slide. Whatever you leave out
  or set to null keeps its exact value. Moving only the start keeps the length;
  giving only the end changes the length.
- Use musical positions for start and end. Exact seconds are possible when the
  player clearly plays off the beat; do not "correct" such notes otherwise.
- "string" is the string's name in the bar view, e.g. {"string":"A","fret":2}. Giving
  string and fret sets where the note is played and keeps its pitch unless you also
  change the pitch; a placement that does not sound the pitch is rejected. Giving
  a note's current string and fret keeps it where it is.
- "techniques" replaces the note's whole list: slap, pop, ghost, palm_mute,
  harmonic, pinch_harmonic, bend, hammer_on, pull_off. They combine, as in
  ["slap","ghost"] for a muted slap, except slap with pop. [] removes them all. A
  ghost note is a muted attack: turn a note into one instead of deleting it when
  there is a hit but no clear pitch. Its fret then only shows where the hand is,
  so leave it there.
- hammer_on and pull_off mark a note sounded by the fretting hand alone, from the
  note just before it on the same string: higher for a hammer-on, lower for a
  pull-off, open strings included. Each keeps its own time and fret, and neither
  combines with slap, pop, ghost or harmonics. A mark the finished revision
  leaves without such a note is dropped, and check_edits says so.
- "slide_to" is the fret where a pitched slide arrives at the note's end;
  "slide_unpitched_to" is the fret a slide trails off towards. The slide stays on
  the note's string. {"clear_slide":true} removes it. A slide is one attack whose
  pitch travels; distinct pitches you can hear as notes are separate notes.
- "slide_path" lists points the slide passes before slide_to, in time order,
  as [{"at":"b12:2.5","fret":9}]. Holding a fret means two points with that fret,
  arriving early means a last point at slide_to, and a scoop may end on the
  starting fret. Points keep their share of the note when it is retimed. A new
  slide_to replaces the whole slide; slide_path [] removes only the points.
- slide_path also goes with slide_unpitched_to when the hand holds or reaches a
  fret and then leaves it without a pitch to land on: {"slide_unpitched_to":1,
  "slide_path":[{"at":"b12:2.5","fret":7}]} on a note at fret 7 holds 7 until
  b12:2.5, then trails down towards 1. The trail runs from the last point to
  the note's end and must move away from that point's fret; its direction is
  that last step, so 7, then 2, then a trail towards 3 trails upwards.
- Every edit carries an "origin" and a short "reason". "requested" means a
  comment asked for it; give that comment's id in "comment". "own" means you
  decided it yourself.
- Requested placements, techniques and slides are pinned (* in the bar view): only
  a comment can change those notes, and own edits may never touch them. Every
  placement you set, requested or own, also stays put when later edits re-finger
  around it.
- Other notes within a bar of a moved, added or removed note may be re-fingered
  automatically with the run's fingering style. Marking a technique moves nothing.
  check_edits lists every side effect. If one moves a note you want to stay, add
  an edit with that note's current string and fret. A string plays one note at a
  time, so a new attack ends the note before it on that string.

"""

_HOW_TO_WORK = """\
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


def history(session: Session, version: int) -> list[str]:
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


def tool_config(session: Session, version: int, folder: Path, *,
                whole_song: bool = False) -> Document:
    return {
        "mcpServers": {
            "review": {
                "command": sys.executable,
                "args": [
                    "-m", "bass_transcriber.review.tools",
                    "--session", str(session.root),
                    "--version", str(version),
                    "--log", str(folder / "tool-calls.jsonl"),
                    *(["--whole-song"] if whole_song else []),
                ],
            }
        }
    }


def run_claude(folder: Path, prompt: str, tools: Document, progress: Progress, *,
               schema: Document = RESULT_SCHEMA, cancelled: threading.Event | None = None,
               timeout: float = TIMEOUT_SECONDS) -> Document:
    """Run headless Claude Code with only the review tools and return its structured answer.

    Claude gets text: the prompt and the tools' numbers. No audio or video is
    sent. Setting ``cancelled`` stops it. ``runner.json`` in the job folder
    records the model that answered and what the pass used.
    """
    executable = os.environ.get("BASS_REVIEW_CLAUDE") or shutil.which("claude")
    if not executable:
        raise RuntimeError("Claude Code (claude) is not on PATH; install it and sign in")
    config = folder / "mcp.json"
    write_json(config, tools)
    command = [
        executable, "-p",
        "--output-format", "stream-json", "--verbose",
        "--json-schema", json.dumps(schema, separators=(",", ":")),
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
        timer = threading.Timer(timeout, process.kill)
        timer.start()
        finished = threading.Event()
        if cancelled is not None:
            threading.Thread(target=_kill_when_cancelled, args=(process, cancelled, finished),
                             daemon=True).start()
        answered_by: str | None = None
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
                elif event.get("type") == "system" and event.get("model"):
                    answered_by = str(event["model"])
                elif event.get("type") == "assistant":
                    for block in event.get("message", {}).get("content", []):
                        if block.get("type") == "tool_use" and (text := _describe_tool(block)):
                            progress(text)
            process.wait()
        finally:
            finished.set()
            timer.cancel()
            if process.poll() is None:
                process.kill()
    if cancelled is not None and cancelled.is_set():
        raise Cancelled
    if result is None:
        detail = stderr.read_text(encoding="utf-8").strip()[-500:]
        raise RuntimeError(f"Claude ended without an answer. {detail}".strip())
    if result.get("is_error") or not isinstance(result.get("structured_output"), dict):
        detail = str(result.get("result", ""))[:500]
        raise RuntimeError(f"Claude could not finish the revision: {detail}")
    write_json(folder / "runner.json", {
        "runner": "Claude Code", "model": answered_by,
        "usage": {key: result[key] for key in ("total_cost_usd", "duration_ms", "num_turns")
                  if key in result},
    })
    answer: Document = result["structured_output"]
    return answer


def _kill_when_cancelled(process: subprocess.Popen[str], cancelled: threading.Event,
                         finished: threading.Event) -> None:
    while not finished.is_set():
        if cancelled.wait(0.2):
            if process.poll() is None:
                process.kill()
            return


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
    elif name == "check_lines":
        text += f" ({len(arguments.get('lines', []))})"
    return text
