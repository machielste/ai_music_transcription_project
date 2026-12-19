"""Command line used by the tab player: ``python -m bass_transcriber.review``.

Every command prints one JSON object on stdout. ``revise``, ``overhaul run`` and
``transcribe`` also print progress lines first: ``{"event": "progress", "message": ...}``.
``transcribe`` prints ``{"event": "project", "path": ...}`` once the project exists.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any, TextIO

from bass_transcriber.review.guidance import (
    DEFAULTS,
    guidance_path,
    load_guidance,
    save_guidance,
)
from bass_transcriber.review.session import Session, open_session

# Written out so that every quick command starts without the heavy modules; a test
# keeps them equal to whole_song.AGENTS and bass_transcriber.tab's FINGERING_PROFILES
# and TUNINGS.
AGENTS = ("astra", "claude")
FINGERING_PROFILES = ("balanced", "avoid_open", "combined")
TUNINGS = ("EADG", "BEADG", "DADG")


def _emit(document: dict[str, Any], stream: TextIO | None = None) -> None:
    # ASCII-only JSON survives any console or pipe encoding on Windows.
    stream = stream or sys.stdout
    stream.write(json.dumps(document) + "\n")
    stream.flush()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bass_transcriber.review",
                                     description="Review and revise generated bass projects")
    commands = parser.add_subparsers(dest="command", required=True)
    status = commands.add_parser("status", help="describe a song's review session")
    status.add_argument("song", type=Path)
    comment = commands.add_parser("comment", help="add or delete a comment")
    actions = comment.add_subparsers(dest="action", required=True)
    add = actions.add_parser("add")
    add.add_argument("song", type=Path)
    add.add_argument("--version", type=int, required=True)
    add.add_argument("--time", type=float, required=True)
    add.add_argument("--text", required=True)
    delete = actions.add_parser("delete")
    delete.add_argument("song", type=Path)
    delete.add_argument("id")
    revise = commands.add_parser("revise", help="run an AI pass over pending comments")
    revise.add_argument("song", type=Path)
    revise.add_argument("--version", type=int, required=True)
    revise.add_argument("--comments", nargs="*", help="comment ids (default: all pending)")
    overhaul = commands.add_parser("overhaul", help="improve a whole .basstab song with AI")
    ways = overhaul.add_subparsers(dest="action", required=True)
    for action, text in (("run", "run Astra (Codex) or Claude Code as a pass of its own"),
                         ("prepare", "write a folder for an agent in another app")):
        way = ways.add_parser(action, help=text)
        way.add_argument("song", type=Path)
        way.add_argument("--version", type=int, required=True)
        way.add_argument("--request", default="", help="what you want for this song")
        if action == "run":
            way.add_argument("--agent", choices=AGENTS, default="astra")
        way.add_argument("--video", help="a cover video file or link, such as a YouTube "
                                          "video; a run needs Astra")
    ways.add_parser("publish", help="publish a prepared folder's edited score").add_argument(
        "folder", type=Path)
    ways.add_parser("inputs", help="the agents that can overhaul a song, and what each gets; "
                    "without a song, for a new transcription").add_argument(
        "song", type=Path, nargs="?")
    transcribe = commands.add_parser(
        "transcribe", help="turn a recording into a .basstab in a new run folder, then "
                           "optionally overhaul it")
    transcribe.add_argument("audio", type=Path)
    transcribe.add_argument("--output-root", type=Path, required=True)
    bass = transcribe.add_mutually_exclusive_group()
    bass.add_argument("--strings", type=int, choices=(4, 5), default=4, help="4=EADG, 5=BEADG")
    bass.add_argument("--tuning", choices=TUNINGS,
                      help="open strings from low to high, in place of --strings; DADG is drop D")
    transcribe.add_argument("--fingering-profile", choices=FINGERING_PROFILES,
                            default="combined")
    transcribe.add_argument("--overhaul", choices=AGENTS,
                            help="run a whole-song pass over version 1 with this agent")
    transcribe.add_argument("--request", default="",
                            help="what you want from the --overhaul pass for this song")
    transcribe.add_argument("--video",
                            help="a cover video file or link for an --overhaul astra pass")
    guidance = commands.add_parser("guidance", help="show or change the standing instructions")
    guidance.add_argument("--mode", choices=tuple(DEFAULTS), default="review")
    steps = guidance.add_subparsers(dest="action", required=True)
    steps.add_parser("show")
    change = steps.add_parser("set")
    change.add_argument("--text", required=True)
    steps.add_parser("reset")
    cancel = commands.add_parser("cancel", help="stop the pass that is running for a song")
    cancel.add_argument("song", type=Path)
    export = commands.add_parser("export", help="save a version of a .basstab as its own project")
    export.add_argument("song", type=Path)
    export.add_argument("--version", type=int, required=True)
    export.add_argument("--output", "-o", type=Path, required=True)
    imported = commands.add_parser(
        "import", help="package a chart decoded by the tab player as a .basstab")
    imported.add_argument("request", type=Path, help="JSON with the chart and its source")
    imported.add_argument("--audio", type=Path, required=True)
    imported.add_argument("--output", "-o", type=Path, required=True)
    imported.add_argument("--run-of", type=Path,
                          help="the generated song whose stem and raw notes apply as well")
    migrate = commands.add_parser(
        "migrate", help="convert a reviewed ToneLib song to a .basstab with its whole history")
    migrate.add_argument("song", type=Path)
    migrate.add_argument("--output", "-o", type=Path, required=True)
    apply = commands.add_parser("apply", help="apply an edits JSON file without AI")
    apply.add_argument("song", type=Path)
    apply.add_argument("--version", type=int, required=True)
    apply.add_argument("--edits", type=Path, required=True)
    return parser


def _progress(message: str, stream: TextIO | None = None) -> None:
    # The player may have been closed meanwhile. The pass goes on, and the
    # player shows its result when it is opened again.
    with contextlib.suppress(OSError):
        _emit({"event": "progress", "message": message}, stream)


def _overhaul(args: argparse.Namespace) -> dict[str, Any]:
    from bass_transcriber.review import whole_song
    from bass_transcriber.review.native_session import NativeSession

    if args.action == "publish":
        result = whole_song.publish(args.folder)
        return {"result": result, "status": NativeSession.load(args.folder.resolve().parents[1])
                .status()}
    if args.action == "inputs" and args.song is None:  # A new transcription keeps its stem.
        return {"inputs": whole_song.claude_inputs(True), "agents": whole_song.agents_of(None)}
    if not args.song.is_file():
        raise ValueError(f"song not found: {args.song}")
    if args.action == "inputs":
        return {"inputs": whole_song.inputs_of(args.song),
                "agents": whole_song.agents_of(args.song)}
    session = open_session(args.song)
    if not isinstance(session, NativeSession):
        raise ValueError("an overhaul needs a .basstab project; convert this song first")
    if args.action == "prepare":
        folder = whole_song.prepare(session, args.version, args.request,
                                    whole_song.video_argument(args.video))
        return {"folder": str(folder)}
    result = whole_song.overhaul(session, args.version, args.request, agent=args.agent,
                                 progress=_progress, video=whole_song.video_argument(args.video))
    return {"event": "done", "result": result, "status": session.status()}


def _transcribe(args: argparse.Namespace) -> dict[str, Any]:
    """Transcribe a recording into version 1, then optionally let an agent make version 2.

    A failed or cancelled pass leaves the transcription in place; the answer says so.
    """
    from bass_transcriber.output_folders import create_run_folder
    from bass_transcriber.pipeline import process_song, strings_for
    from bass_transcriber.review import whole_song
    from bass_transcriber.review.native_session import NativeSession

    audio: Path = args.audio
    if not audio.is_file():
        raise ValueError(f"recording not found: {audio}")
    request = whole_song.checked_request(args.request)  # Refused now, not after transcribing.
    video = whole_song.video_argument(args.video)
    if (request or video) and not args.overhaul:
        raise ValueError("a request or video is for the AI pass; give --overhaul as well")
    whole_song.check_video(video, args.overhaul or "")
    if isinstance(video, str):  # Found out now rather than after minutes of transcribing.
        from bass_transcriber.review import cover

        _progress("Checking the cover video")
        _progress(f"Cover video: {cover.check(video)}")
    strings = len(strings_for(args.strings == 5, args.tuning))
    folder = create_run_folder(audio.resolve(), args.output_root, strings,
                               args.fingering_profile, tuning=args.tuning)
    _progress(f"Transcribing into {folder.name}")
    player = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):  # The models' own logging stays off stdout.
        result = process_song(
            audio, folder, separate_bass=True, merge_sustained_retriggers=True,
            five_string=strings == 5, tuning=args.tuning,
            fingering_profile=args.fingering_profile,
            generate_gp5=False, generate_tonelib=False, generate_basstab=True,
            progress=lambda fraction, message: _progress(f"{message} ({fraction:.0%})", player),
        )
    if result.basstab is None:
        raise RuntimeError(f"no project was written; see {folder}")
    with contextlib.suppress(OSError):
        _emit({"event": "project", "path": str(result.basstab)})
    answer: dict[str, Any] = {
        "event": "done", "project": str(result.basstab), "notes": result.note_count,
        "bpm": round(result.bpm, 3), "warnings": list(result.warnings), "result": None}
    if args.overhaul:
        session = open_session(result.basstab)
        assert isinstance(session, NativeSession)
        try:
            answer["result"] = whole_song.overhaul(session, 1, request, agent=args.overhaul,
                                                   progress=_progress, video=video)
        except Exception as error:  # Version 1 stands; say why there is no version 2.
            answer["overhaul_error"] = str(error) or type(error).__name__
        answer["status"] = session.status()
    return answer


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "guidance":
            if args.action == "set":
                save_guidance(args.text, args.mode)
            elif args.action == "reset":
                save_guidance("", args.mode)
            text, is_default = load_guidance(args.mode)
            _emit({"ok": True, "guidance": text, "is_default": is_default,
                   "default": DEFAULTS[args.mode], "path": str(guidance_path(args.mode))})
            return 0
        if args.command == "overhaul":
            _emit({"ok": True, **_overhaul(args)})
            return 0
        if args.command == "transcribe":
            _emit({"ok": True, **_transcribe(args)})
            return 0
        if args.command == "import":
            from bass_transcriber.review.importing import import_chart

            request = json.loads(args.request.read_text(encoding="utf-8"))
            _emit({"ok": True, **import_chart(request, args.audio, args.output,
                                              run_of=args.run_of)})
            return 0
        song: Path = args.song
        if not song.is_file():
            raise ValueError(f"song not found: {song}")
        if args.command == "status":
            session_exists = Session.exists_for(song)
            _emit({"ok": True, "status": open_session(song).status()
                   if session_exists else None})
        elif args.command == "comment" and args.action == "add":
            session = open_session(song)
            _emit({"ok": True, "comment": session.add_comment(args.version, args.time, args.text),
                   "status": session.status()})
        elif args.command == "comment":
            session = open_session(song, create=False)
            session.delete_comment(args.id)
            _emit({"ok": True, "status": session.status()})
        elif args.command == "revise":
            from bass_transcriber.review.agent import revise

            session = open_session(song, create=False)
            result = revise(session, args.version, args.comments, progress=_progress)
            _emit({"ok": True, "event": "done", "result": result, "status": session.status()})
        elif args.command == "migrate":
            from bass_transcriber.review.importing import migrate_session

            _emit({"ok": True, **migrate_session(song, args.output)})
        elif args.command == "cancel":
            session = open_session(song, create=False)
            _emit({"ok": True, "cancelled": session.cancel_job()})
        elif args.command == "export":
            from bass_transcriber.review.native_session import NativeSession

            if song.suffix.lower() != ".basstab":
                raise ValueError("only .basstab versions can be exported; a ToneLib version "
                                 "already is a project of its own")
            exported = NativeSession.peek(song).export_version(args.version, args.output)
            _emit({"ok": True, "output": str(exported.output),
                   "project_id": exported.project.project_id})
        else:
            from bass_transcriber.review.agent import apply_manual_edits

            session = open_session(song)
            result = apply_manual_edits(session, args.version, args.edits)
            _emit({"ok": True, "result": result, "status": session.status()})
        return 0
    except Exception as error:  # Report every failure as JSON for the player.
        _emit({"ok": False, "error": str(error) or type(error).__name__})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
