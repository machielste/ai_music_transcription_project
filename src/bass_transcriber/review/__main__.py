"""Command line used by the tab player: ``python -m bass_transcriber.review``.

Every command prints one JSON object on stdout. ``revise`` also prints
progress lines first: ``{"event": "progress", "message": ...}``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

from bass_transcriber.review.guidance import (
    DEFAULTS,
    guidance_path,
    load_guidance,
    save_guidance,
)
from bass_transcriber.review.session import Session, open_session


def _emit(document: dict[str, Any]) -> None:
    # ASCII-only JSON survives any console or pipe encoding on Windows.
    sys.stdout.write(json.dumps(document) + "\n")
    sys.stdout.flush()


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
    for action, text in (("run", "run Claude Code as a pass of its own"),
                         ("prepare", "write a folder for an agent in another app")):
        way = ways.add_parser(action, help=text)
        way.add_argument("song", type=Path)
        way.add_argument("--version", type=int, required=True)
        way.add_argument("--request", default="", help="what you want for this song")
        if action == "prepare":
            way.add_argument("--video", type=Path, help="a local cover video")
    ways.add_parser("publish", help="publish a prepared folder's edited score").add_argument(
        "folder", type=Path)
    ways.add_parser("inputs", help="what a Claude pass would be given").add_argument(
        "song", type=Path)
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


def _progress(message: str) -> None:
    # The player may have been closed meanwhile. The pass goes on, and the
    # player shows its result when it is opened again.
    with contextlib.suppress(OSError):
        _emit({"event": "progress", "message": message})


def _overhaul(args: argparse.Namespace) -> dict[str, Any]:
    from bass_transcriber.review import whole_song
    from bass_transcriber.review.native_session import NativeSession

    if args.action == "publish":
        result = whole_song.publish(args.folder)
        return {"result": result, "status": NativeSession.load(args.folder.resolve().parents[1])
                .status()}
    if not args.song.is_file():
        raise ValueError(f"song not found: {args.song}")
    if args.action == "inputs":
        return {"inputs": whole_song.inputs_of(args.song)}
    session = open_session(args.song)
    if not isinstance(session, NativeSession):
        raise ValueError("an overhaul needs a .basstab project; convert this song first")
    if args.action == "prepare":
        folder = whole_song.prepare(session, args.version, args.request, args.video)
        return {"folder": str(folder)}
    result = whole_song.overhaul(session, args.version, args.request, progress=_progress)
    return {"event": "done", "result": result, "status": session.status()}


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
