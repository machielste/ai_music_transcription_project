"""Review sessions for native ``.basstab`` projects.

Layout of ``<song>.basstab.review/`` beside the project::

    session.json            which project this is, with its digest, and where the
                            bass stem and raw model notes are
    v2.json, v3.json ...    one revision each: every note, what changed and why
    comments/, jobs/        as for ToneLib sessions
    job.json, session.lock

The project itself is version 1 and is never modified. A revision holds only
notes: tuning, beats and the recording always come from the project. Revisions
may start from any version and are numbered in the order they were made.
"""

from __future__ import annotations

import contextlib
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path

from bass_transcriber.export.basstab import (
    AUDIO_ENTRY,
    BasstabExport,
    BasstabProject,
    read_basstab,
    read_recording,
    write_basstab,
)
from bass_transcriber.review.native import NativeSongScore, decode_notes, encode_notes
from bass_transcriber.review.score import ReviewScore
from bass_transcriber.review.session import (
    SCHEMA,
    Document,
    Session,
    file_sha256,
    now,
    read_json,
    session_dir_for,
    write_json,
)

# Sources whose notes are one transcribed line rather than an authored chart.
TRANSCRIBED = ("transcription", "tonelib")
_REPORT_FIELDS = ("mode", "runner", "model", "codex_session", "usage", "request", "report",
                  "uncertain", "media",
                  "missing", "inputs", "rejected_lines", "protected", "unlinked_marks")


class NativeSession(Session):
    """Versions of a native project, stored as note snapshots over it."""

    format = "basstab"

    @classmethod
    def open(cls, song: Path, *, create: bool = True) -> NativeSession:
        root = session_dir_for(song)
        manifest = root / "session.json"
        if not manifest.is_file():
            if not create:
                raise FileNotFoundError(f"no review session for {song}")
            project = read_basstab(song)  # Rejects damaged projects early.
            root.mkdir(exist_ok=True)
            with contextlib.suppress(FileExistsError):  # Another process created it first.
                write_json(manifest, new_meta(song.resolve(), project), exclusive=True)
        return cls(root, read_json(manifest))

    @classmethod
    def peek(cls, song: Path) -> NativeSession:
        """A project's session, or what it would be, without creating anything."""
        if cls.exists_for(song):
            return cls.open(song)
        song = song.resolve()
        return cls(session_dir_for(song), new_meta(song, read_basstab(song)))

    @classmethod
    def load(cls, root: Path) -> NativeSession:
        return cls(root.resolve(), read_json(root / "session.json"))

    def original_changed(self) -> bool:
        """Whether the project is gone or holds something else; a plain copy is fine."""
        if not super().original_changed():
            return False
        return not self.original.is_file() or file_sha256(self.original) != self.meta["song_sha256"]

    def base(self) -> NativeSongScore:
        return review_score(read_basstab(self.original))

    # Versions

    def version_numbers(self) -> list[int]:
        return sorted({1, *super().version_numbers()})

    def version(self, number: int) -> Document:
        if number == 1:
            return {"number": 1, "parent": None, "created": self.meta["created"],
                    "comments": [], "summary": "Original"}
        return super().version(number)

    def version_song(self, number: int) -> Path:
        return self.original

    def version_score(self, number: int) -> NativeSongScore:
        base = self.base()
        return base if number == 1 else decode_notes(self.version(number)["notes"], base)

    def _store_score(self, number: int, score: ReviewScore) -> Document:
        assert isinstance(score, NativeSongScore)
        return {"project_id": self.meta["project_id"], "project_sha256": self.meta["song_sha256"],
                "notes": encode_notes(score)}

    def _status_details(self, number: int, version: Document) -> Document:
        return {
            "snapshot": str(self.root / f"v{number}.json") if number > 1 else None,
            **{key: version[key] for key in _REPORT_FIELDS if version.get(key)},
        }

    def backing(self) -> tuple[Path, str]:
        return self.original, read_basstab(self.original).audio_entry

    def export_version(self, number: int, output: Path) -> BasstabExport:
        """Write a version as a new, independent project with its own recording."""
        project = read_basstab(self.original)
        score = self.version_score(number)
        with tempfile.TemporaryDirectory(prefix="basstab-export-") as folder:
            # Streamed under a fixed name; the archive's own names are never used as paths.
            audio = Path(folder) / Path(AUDIO_ENTRY).name
            with zipfile.ZipFile(self.original) as archive, \
                    archive.open(project.audio_entry) as source, audio.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
            recording = replace(read_recording(audio), year=project.year)
            return write_basstab(
                output, score.native(), recording, title=project.title, artist=project.artist,
                album=project.album, arrangement=project.arrangement, new_notes=False,
                source={**project.source, "revision_of": project.project_id, "version": number},
            )


def review_score(project: BasstabProject) -> NativeSongScore:
    return NativeSongScore.of(
        project.score, title=project.title, recording_seconds=project.duration,
        monophonic=project.source.get("kind") in TRANSCRIBED,
    )


def new_meta(project_file: Path, project: BasstabProject, *,
             stem: Path | None = None, raw_notes: Path | None = None) -> Document:
    """A session's fixed facts. The stem and raw notes may lie outside its folder."""
    stat = project_file.stat()
    folder = project_file.parent
    name = project_file.stem

    def beside(*names: str) -> str | None:
        return next((item for item in names if (folder / item).is_file()), None)

    return {
        "schema": SCHEMA,
        "format": "basstab",
        "created": now(),
        "song": project_file.name,
        "project_id": project.project_id,
        "song_sha256": file_sha256(project_file),
        "song_size": stat.st_size,
        "song_mtime_ns": stat.st_mtime_ns,
        "title": project.title,
        "strings": [list(item) for item in review_score(project).strings],
        "profile": project.source.get("fingering_profile", "balanced"),
        "stem": str(stem) if stem else beside(f"{name}.bass.stem.wav", f"{name}.bass.stem.mp3"),
        "raw_notes": str(raw_notes) if raw_notes else beside(f"{name}.bass.raw.notes.json"),
    }
