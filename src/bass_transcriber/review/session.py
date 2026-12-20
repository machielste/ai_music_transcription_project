"""A review session stored beside a generated project.

:class:`Session` holds what every session shares. :class:`ReviewSession` reviews
ToneLib projects and :mod:`bass_transcriber.review.native_session` native ones.
Use :func:`open_session` and :func:`load_session` to get the right kind.

Layout of ``<song>.review/`` next to ``<song>.song``::

    session.json            immutable metadata, written once
    v1.json                 notes of the original project
    v2.json, v3.json ...    each revision: notes, comments answered, edits, changes
    <song>.v2.song ...      the playable projects for those revisions
    comments/<id>.json      one file per spoken or typed comment
    jobs/<id>/              prompts, tool calls and outputs of each AI pass
    job.json                the current or last AI pass (lock and progress)

Each file has one writer, so adding comments while an AI pass runs is safe.
Starting a pass and publishing a version take ``session.lock``, which the
operating system releases when a process ends, however it ends.
The original project and run folder are never modified.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar, cast

from bass_transcriber.review.edits import NoteChange, RevisionResult, edit_as_dict
from bass_transcriber.review.score import (
    ReviewScore,
    ScoreNote,
    SongScore,
    pitch_name,
    read_song_score,
    validate_score,
    write_song_score,
)
from bass_transcriber.tab.fingering import FINGERING_PROFILES

Document = dict[str, Any]
SESSION_SUFFIX = ".review"
SCHEMA = 1
MAX_COMMENT_CHARS = 2000
HEARTBEAT_STALE_SECONDS = 90
LOCK_SECONDS = 20.0
NATIVE_SUFFIX = ".basstab"
_PROFILE_IN_FOLDER = re.compile(r"\.[45]-string\.(balanced|avoid_open|combined)(?:\.\d+)?$")


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now(UTC):%Y%m%d%H%M%S}-{secrets.token_hex(3)}"


def write_json(path: Path, document: object, *, exclusive: bool = False) -> None:
    """Write atomically; ``exclusive`` refuses to replace an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        temporary.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n",
                             encoding="utf-8")
        if not exclusive:
            _replace(temporary, path)
        elif path.exists():
            raise FileExistsError(f"already exists: {path}")
        else:
            os.rename(temporary, path)  # Windows also refuses an existing target here.
    finally:
        temporary.unlink(missing_ok=True)


def _replace(temporary: Path, path: Path) -> None:
    """Windows refuses to replace a file while another process reads it; wait for that."""
    for attempt in range(40):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.05)


@contextmanager
def exclusive(path: Path) -> Iterator[None]:
    """Hold a lock file against other processes for a short critical section."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as file:
        deadline = time.monotonic() + LOCK_SECONDS
        while True:
            try:
                _lock(file.fileno())
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise ValueError("this song is busy; try again in a moment") from None
                time.sleep(0.05)
        try:
            yield
        finally:
            _unlock(file.fileno())


if sys.platform == "win32":
    import msvcrt

    def _lock(handle: int) -> None:
        os.lseek(handle, 0, os.SEEK_SET)
        msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)

    def _unlock(handle: int) -> None:
        os.lseek(handle, 0, os.SEEK_SET)
        msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(handle: int) -> None:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(handle: int) -> None:
        fcntl.flock(handle, fcntl.LOCK_UN)


def read_json(path: Path) -> Document:
    return cast(Document, json.loads(path.read_text(encoding="utf-8")))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def session_dir_for(song: Path) -> Path:
    """The session folder for an original project or one of its review versions."""
    song = song.resolve()
    if song.suffix.lower() == NATIVE_SUFFIX:
        # With the extension, so that Stay.basstab and Stay.song can both be reviewed.
        return song.with_name(song.name + SESSION_SUFFIX)
    if song.parent.name.endswith(SESSION_SUFFIX) and (song.parent / "session.json").is_file():
        return song.parent
    return song.with_name(song.stem + SESSION_SUFFIX)


def open_session(song: Path, *, create: bool = True) -> Session:
    """The review session of a project, in the class for its format."""
    from bass_transcriber.review.native_session import NativeSession

    if song.suffix.lower() == NATIVE_SUFFIX:
        return NativeSession.open(song, create=create)
    return ReviewSession.open(song, create=create)


def load_session(root: Path) -> Session:
    """An existing session from its folder."""
    from bass_transcriber.review.native_session import NativeSession

    if root.resolve().name.endswith(NATIVE_SUFFIX + SESSION_SUFFIX):
        return NativeSession.load(root)
    return ReviewSession.load(root)


@dataclass
class Session(ABC):
    """Versions, comments and the running pass of one project."""

    root: Path
    meta: Document
    format: ClassVar[str]

    @staticmethod
    def exists_for(song: Path) -> bool:
        return (session_dir_for(song) / "session.json").is_file()

    # What depends on the project's format

    @abstractmethod
    def version_song(self, number: int) -> Path:
        """The project file that plays a version, or that its snapshot belongs to."""

    @abstractmethod
    def version_score(self, number: int) -> ReviewScore: ...

    @abstractmethod
    def _store_score(self, number: int, score: ReviewScore) -> Document:
        """Write what plays a version, and return the fields that record its notes."""

    @abstractmethod
    def backing(self) -> tuple[Path, str]:
        """The archive and entry that hold the original recording."""

    def _status_details(self, number: int, version: Document) -> Document:
        """More about a version, depending on the project's format."""
        return {}

    # The original project and what its run left beside it

    @property
    def original(self) -> Path:
        return self.root.parent / str(self.meta["song"])

    @property
    def profile(self) -> str | None:
        return cast("str | None", self.meta.get("profile"))

    def stem_audio(self) -> Path | None:
        name = self.meta.get("stem")
        return self.root.parent / name if name and (self.root.parent / name).is_file() else None

    def raw_notes(self) -> Path | None:
        name = self.meta.get("raw_notes")
        return self.root.parent / name if name and (self.root.parent / name).is_file() else None

    def original_changed(self) -> bool:
        try:
            stat = self.original.stat()
        except OSError:
            return True
        recorded = (self.meta["song_size"], self.meta["song_mtime_ns"])
        return bool((stat.st_size, stat.st_mtime_ns) != tuple(recorded))

    # Versions

    def version_numbers(self) -> list[int]:
        numbers = []
        for file in self.root.glob("v*.json"):
            match = re.fullmatch(r"v(\d+)\.json", file.name)
            if match:
                numbers.append(int(match[1]))
        return sorted(numbers)

    def version(self, number: int) -> Document:
        path = self.root / f"v{number}.json"
        if not path.is_file():
            raise ValueError(f"version {number} does not exist")
        return read_json(path)

    def write_version(
        self,
        parent: int,
        result: RevisionResult,
        *,
        comments: list[str],
        replies: list[Document],
        summary: str,
        job: str | None,
        own_fixes: list[Document] | None = None,
        guidance: str | None = None,
        details: Document | None = None,
    ) -> Document:
        """Publish the next version. The same job never publishes twice.

        ``details`` adds what a particular kind of pass records, such as its
        mode, model and report.
        """
        with exclusive(self.root / "session.lock"):
            if job is not None:
                for number in self.version_numbers()[1:]:
                    if (done := self.version(number)).get("job") == job:
                        return done
                current = self.job()
                if current is not None and current.get("id") != job:
                    raise ValueError("another pass took over this song; nothing was saved")
            if self.original_changed():
                raise ValueError("the original project changed; nothing was saved")
            number = max(self.version_numbers()) + 1
            document = {
                "schema": SCHEMA, "number": number, "parent": parent, "created": now(),
                "job": job, "comments": comments, "summary": summary,
                "replies": replies, "own_fixes": own_fixes or [], "guidance": guidance,
                **(details or {}),
                "edits": [
                    {**edit_as_dict(o.edit), "applied": o.applied, "result": o.message}
                    for o in result.outcomes
                ],
                "changes": [_describe_change(result.score, change) for change in result.changes],
                **self._store_score(number, result.score),
            }
            write_json(self.root / f"v{number}.json", document, exclusive=True)
            return document

    # Comments

    def comments(self) -> list[Document]:
        answered: dict[str, Document] = {}
        for number in self.version_numbers()[1:]:
            version = self.version(number)
            replies = {r.get("comment"): r for r in version.get("replies", [])}
            for comment_id in version.get("comments", []):
                answered[comment_id] = {"version": number, **replies.get(comment_id, {})}
        items = []
        for file in sorted((self.root / "comments").glob("c-*.json")):
            comment = read_json(file)
            reply = answered.get(comment["id"])
            comment["status"] = "addressed" if reply else "pending"
            if reply:
                comment["answer"] = reply
            items.append(comment)
        items.sort(key=lambda c: (c["created"], c["id"]))
        return items

    def add_comment(self, version: int, seconds: float, text: str) -> Document:
        text = text.strip()
        if not text:
            raise ValueError("the comment is empty")
        if len(text) > MAX_COMMENT_CHARS:
            raise ValueError(f"keep comments under {MAX_COMMENT_CHARS} characters")
        score = self.version_score(version)
        if not 0 <= seconds <= score.duration_seconds + 5:
            raise ValueError("the comment time lies outside the song")
        comment = {
            "id": new_id("c"), "created": now(), "version": version,
            "time": round(seconds, 3), "position": score.describe_time(seconds),
            "text": text,
        }
        write_json(self.root / "comments" / f"{comment['id']}.json", comment, exclusive=True)
        return comment

    def delete_comment(self, comment_id: str) -> None:
        if not re.fullmatch(r"c-[0-9]{14}-[0-9a-f]{6}", comment_id):
            raise ValueError("unknown comment")
        for comment in self.comments():
            if comment["id"] == comment_id:
                if comment["status"] != "pending":
                    raise ValueError("this comment was already used for a revision")
                (self.root / "comments" / f"{comment_id}.json").unlink()
                return
        raise ValueError("unknown comment")

    # The AI pass lock

    def job(self) -> Document | None:
        path = self.root / "job.json"
        if not path.is_file():
            return None
        job = read_json(path)
        if job.get("state") == "running" and time.time() - job.get("heartbeat", 0) > (
            HEARTBEAT_STALE_SECONDS
        ):
            job["state"] = "failed"
            job["message"] = "The AI pass stopped unexpectedly."
        return job

    def begin_job(self, base_version: int, comments: list[str], mode: str = "review") -> Document:
        with exclusive(self.root / "session.lock"):
            current = self.job()
            if current is not None and current.get("state") == "running":
                raise ValueError("an AI pass is already running for this song")
            job = {
                "id": new_id("job"), "state": "running", "message": "Starting", "mode": mode,
                "base_version": base_version, "comments": comments, "started": now(),
                "heartbeat": time.time(), "pid": os.getpid(),
            }
            write_json(self.root / "job.json", job)
            return job

    def update_job(self, job: Document, **changes: object) -> None:
        job.update(changes, heartbeat=time.time())
        path = self.root / "job.json"
        # A pass that was given up as dead must not speak for the one after it.
        if not path.is_file() or read_json(path).get("id") == job["id"]:
            write_json(path, job)

    def cancel_job(self) -> bool:
        """Ask the running pass to stop. It stops within a second or so."""
        job = self.job()
        if job is None or job.get("state") != "running":
            return False
        marker = self._cancel_marker(job)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        return True

    def cancel_requested(self, job: Document) -> bool:
        return self._cancel_marker(job).exists()

    def _cancel_marker(self, job: Document) -> Path:
        return self.root / "jobs" / str(job["id"]) / "cancel"

    # Summary for the player

    def status(self) -> Document:
        versions = []
        for number in self.version_numbers():
            version = self.version(number)
            versions.append({
                "number": number,
                "parent": version.get("parent"),
                "created": version.get("created"),
                "song": str(self.version_song(number)),
                **self._status_details(number, version),
                "summary": version.get("summary", ""),
                "comments": version.get("comments", []),
                "replies": version.get("replies", []),
                "own_fixes": version.get("own_fixes", []),
                "changes": version.get("changes", []),
                "edits_failed": sum(not e.get("applied") for e in version.get("edits", [])),
            })
        return {
            "format": self.format,
            "session": str(self.root),
            "original": str(self.original),
            "original_changed": self.original_changed(),
            "strings": len(self.meta["strings"]),
            "profile": self.profile,
            "stem": bool(self.stem_audio()),
            "versions": versions,
            "comments": self.comments(),
            "job": self.job(),
        }


class ReviewSession(Session):
    """A generated ToneLib project; every version is a playable ``.song`` of its own."""

    format = "tonelib"

    @classmethod
    def open(cls, song: Path, *, create: bool = True) -> ReviewSession:
        root = session_dir_for(song)
        manifest = root / "session.json"
        if manifest.is_file():
            return cls(root, read_json(manifest))
        if not create:
            raise FileNotFoundError(f"no review session for {song}")
        original = song.resolve()
        score = read_song_score(original)  # Rejects unsupported projects early.
        validate_score(score)
        meta = _new_meta(original, score)
        root.mkdir(exist_ok=True)
        session = cls(root, meta)
        try:
            write_json(manifest, meta, exclusive=True)
        except FileExistsError:
            return cls(root, read_json(manifest))  # Another process created it first.
        write_json(root / "v1.json", {
            "schema": SCHEMA, "number": 1, "parent": None, "created": now(),
            "song": meta["song"], "comments": [], "summary": "Original transcription",
            "notes": _encode_notes(score.notes),
        }, exclusive=True)
        return session

    @classmethod
    def load(cls, root: Path) -> ReviewSession:
        return cls(root.resolve(), read_json(root / "session.json"))

    def version_song(self, number: int) -> Path:
        return self.root / str(self.version(number)["song"]) if number > 1 else self.original

    def version_score(self, number: int) -> SongScore:
        base = read_song_score(self.original)
        notes = _decode_notes(self.version(number)["notes"], base)
        return SongScore(base.title, base.strings, base.bar_tempos, notes)

    def _store_score(self, number: int, score: ReviewScore) -> Document:
        assert isinstance(score, SongScore)
        song_name = f"{self.original.stem}.v{number}.song"
        write_song_score(self.original, score, self.root / song_name)
        return {"song": song_name, "notes": _encode_notes(score.notes)}

    def backing(self) -> tuple[Path, str]:
        return self.original, backing_entry(self.original)


def backing_entry(song: Path) -> str:
    """The archive entry with a ToneLib project's embedded recording."""
    with zipfile.ZipFile(song) as archive:
        root = ET.fromstring(archive.read("the_song.dat").rstrip(b"\0"))
    entry = root.findtext("Backing_track1/audio/data_file")
    if not entry:
        raise ValueError("the project has no embedded backing audio")
    return entry


def _new_meta(original: Path, score: SongScore) -> Document:
    stat = original.stat()
    stem, raw_notes = run_files(original)
    profile, source = detect_profile(original)
    return {
        "schema": SCHEMA,
        "created": now(),
        "song": original.name,
        "song_sha256": file_sha256(original),
        "song_size": stat.st_size,
        "song_mtime_ns": stat.st_mtime_ns,
        "title": score.title,
        "strings": [list(item) for item in score.strings],
        "profile": profile,
        "profile_source": source,
        "stem": stem.name if stem else None,
        "raw_notes": raw_notes.name if raw_notes else None,
    }


def run_files(original: Path) -> tuple[Path | None, Path | None]:
    """The bass stem and raw model notes that a generated song's run kept beside it."""
    stem, raw = (
        next((path for name in names if (path := original.with_name(name)).is_file()), None)
        for names in ((f"{original.stem}.stem.wav", f"{original.stem}.stem.mp3"),
                      (f"{original.stem}.raw.notes.json",))
    )
    return stem, raw


def detect_profile(original: Path) -> tuple[str | None, str]:
    """The fingering style the run used, so re-fingering keeps its character."""
    for name, key in (
        (f"{original.stem}.fingering.json", "fingering_profile"),
        (f"{original.stem}.debug.json", None),
    ):
        path = original.with_name(name)
        if not path.is_file():
            continue
        try:
            document = read_json(path)
        except (OSError, ValueError):
            continue
        value = document.get(key) if key else document.get("configuration", {}).get(
            "fingering_profile"
        )
        if value is None or value in FINGERING_PROFILES:
            return value, name
    match = _PROFILE_IN_FOLDER.search(original.parent.name)
    if match:
        return match[1], "run folder name"
    return "balanced", "default"


def _encode_notes(notes: tuple[ScoreNote, ...]) -> list[list[object]]:
    return [
        [n.id, n.pitch, n.start_slot, n.end_slot, n.string, n.fret, int(n.pinned), int(n.kept)]
        for n in notes
    ]


def _decode_notes(rows: list[list[Any]], base: SongScore) -> tuple[ScoreNote, ...]:
    notes = tuple(
        ScoreNote(str(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5]), bool(r[6]),
                  bool(r[7]) if len(r) > 7 else False)  # Versions before "kept" have 7 fields.
        for r in rows
    )
    validate_score(SongScore(base.title, base.strings, base.bar_tempos, notes))
    return notes


def _describe_change(score: ReviewScore, change: NoteChange) -> Document:
    """A change as the player shows it: song time, lane (0 = lowest string) and fret."""
    document: Document = {"kind": change.kind, "origin": change.origin}
    if change.automatic:
        document["automatic"] = True
    for key, note in (("before", change.before), ("after", change.after)):
        if note is None:
            continue
        document[key] = {
            "id": note.id,
            "time": round(score.seconds_at(note.start), 6),
            "end": round(score.seconds_at(note.end), 6),
            "lane": score.lane(note.string),
            "string": note.string,
            "fret": note.fret,
            "pitch": pitch_name(note.pitch),
            **({"techniques": list(note.techniques)} if note.techniques else {}),
            **({} if note.slide_to is None else {"slide_to": note.slide_to}),
            **({} if note.slide_unpitched_to is None
               else {"slide_unpitched_to": note.slide_unpitched_to}),
            **({"slide_path": [{"at": round(at, 6), "fret": fret}
                               for at, fret in note.slide_path]} if note.slide_path else {}),
        }
    return document
