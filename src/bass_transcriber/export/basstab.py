"""Self-contained ``.basstab`` projects: a ZIP with a score and its recording.

``docs/basstab-format.md`` describes the format. The archive holds
``manifest.json``, ``score.json`` and the original FLAC, byte for byte. A
project is written beside its destination, read back, compared with what was
meant to be written, and only then given its name.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import subprocess
import uuid
import zipfile
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Any

import soundfile  # type: ignore[import-untyped]

from bass_transcriber.export.fingering_json import read_fingering_json
from bass_transcriber.native_score import (
    MAX_SECONDS,
    SCHEMA_VERSIONS,
    NativeScore,
    check_new_notes,
    check_tuning,
    is_int,
    parse_score,
    schema_version_for,
    score_from_draft,
    score_payload,
    timing_policy,
)

FORMAT = "basstab"
# The newest version this project reads. A project is written with the oldest
# version that holds its score, so older players keep reading projects without
# hammer-ons, pull-offs or slide paths.
SCHEMA_VERSION = SCHEMA_VERSIONS[-1]
SUFFIX = ".basstab"
MANIFEST_ENTRY = "manifest.json"
SCORE_ENTRY = "score.json"
AUDIO_ENTRY = "audio/original.flac"
MANIFEST_LIMIT = 1024 * 1024
SCORE_LIMIT = 32 * 1024 * 1024
AUDIO_LIMIT = 1024 * 1024 * 1024
FLAC_MAGIC = b"fLaC"
CHUNK = 1024 * 1024
# A quantized last note may end a little after the recording without meaning
# that the wrong recording was chosen.
TAIL_TOLERANCE_SECONDS = 0.25
# Decoding these gives more bits than the recording ever had.
LOSSY_SUFFIXES = (".mp3", ".ogg", ".m4a")


@dataclass(frozen=True, slots=True)
class BasstabProject:
    """A validated project; the recording stays in the archive."""

    project_id: str
    title: str
    artist: str
    album: str
    arrangement: str
    year: int | None
    duration: float
    audio_entry: str
    source: dict[str, object]
    score: NativeScore


@dataclass(frozen=True, slots=True)
class Recording:
    """A FLAC file that decodes completely, with the tags it carries."""

    path: Path
    duration: float
    title: str = ""
    artist: str = ""
    album: str = ""
    year: int | None = None


@dataclass(frozen=True, slots=True)
class BasstabExport:
    """A new project and anything about it the user should know."""

    output: Path
    project: BasstabProject
    warnings: tuple[str, ...]
    dropped_notes: int = 0  # Pitches the draft had already left out.


def export_draft(
    draft: Path, audio: Path | Recording, output: Path, *,
    title: str | None = None, artist: str | None = None, album: str | None = None,
) -> BasstabExport:
    """Package a validated fingering draft with its original recording.

    No model runs, and the draft's strings, frets and slots are used as they
    are. Names come from the recording's tags unless given; the draft's title
    is the fallback. See :func:`prepare_recording` for audio that is not FLAC.
    """
    document = read_fingering_json(draft)
    recording = audio if isinstance(audio, Recording) else read_recording(audio)
    grid = document.rhythm
    result = write_basstab(
        output, score_from_draft(document), recording,
        title=title or recording.title or document.title.removesuffix(" - Bass"),
        artist=recording.artist if artist is None else artist,
        album=recording.album if album is None else album,
        source={
            "kind": "transcription",
            "draft_sha256": _file_sha256(draft),
            "fingering_profile": document.profile,
            "timing": timing_policy(grid),
            "beat_detector": grid.detector,
            "onset_delay_seconds": grid.onset_delay_seconds,
        },
    )
    return replace(result, dropped_notes=len(document.dropped_pitches))


def write_basstab(
    output: Path, score: NativeScore, recording: Recording, *,
    title: str, artist: str = "", album: str = "", arrangement: str = "Bass",
    source: Mapping[str, object], new_notes: bool = True,
) -> BasstabExport:
    """Write a new project. ``new_notes`` applies the stricter rules for notes
    made here; pass False for imported charts and their revisions.

    Never replaces a file, and leaves nothing behind when it fails.
    """
    if output.suffix.lower() != SUFFIX:
        raise ValueError(f"the output name must end in {SUFFIX}")
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    # What a reader will make of this score, which is also what must be in the file.
    score = parse_score(score_payload(score), check_tuning(score.tuning))
    if new_notes:
        check_new_notes(score.notes)
    manifest: dict[str, object] = {
        "format": FORMAT,
        "schema_version": schema_version_for(score),
        "project_id": str(uuid.uuid4()),
        "title": title,
        "artist": artist,
        "album": album,
        "arrangement": arrangement,
        "tuning": list(score.tuning),
        "duration": recording.duration,
        "audio_entry": AUDIO_ENTRY,
        "score_entry": SCORE_ENTRY,
        "source": dict(source),
    }
    if recording.year is not None:
        manifest["year"] = recording.year
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = output.with_name(f".{output.name}.{secrets.token_hex(4)}.partial")
    try:
        with zipfile.ZipFile(staged, "x", zipfile.ZIP_DEFLATED) as archive:
            digest = _store_audio(archive, recording.path)
            manifest["source"] = {**source, "audio_sha256": digest}
            archive.writestr(MANIFEST_ENTRY, _json(manifest, indent=2))
            archive.writestr(SCORE_ENTRY, _json(score_payload(score)))
        project = read_basstab(staged)
        if project.score != score or _entry_sha256(staged, project.audio_entry) != digest:
            raise ValueError("the written project does not match its score and recording")
        _publish(staged, output)
    finally:
        staged.unlink(missing_ok=True)
    return BasstabExport(output, project, _tail_warnings(score, recording.duration))


def read_basstab(path: Path) -> BasstabProject:
    """Read and validate a project without extracting its recording."""
    try:
        with zipfile.ZipFile(path) as archive:
            manifest = _read_json(archive, MANIFEST_ENTRY, MANIFEST_LIMIT)
            if manifest.get("format") != FORMAT:
                raise ValueError("this is not a BassTab project: the manifest format is different")
            version = manifest.get("schema_version")
            if not is_int(version) or version not in SCHEMA_VERSIONS:
                raise ValueError(f"unsupported BassTab schema_version: {version}")
            tuning = check_tuning(manifest.get("tuning"))
            duration = manifest.get("duration")
            if isinstance(duration, bool) or not isinstance(duration, (int, float)) \
                    or not 0 < duration <= MAX_SECONDS:
                raise ValueError("the manifest duration must be a positive number of seconds")
            source = manifest.get("source")
            if not isinstance(source, dict) or not _is_text(source.get("kind")):
                raise ValueError("the manifest source must be an object with a kind")
            audio_entry = _entry_name(manifest, "audio_entry")
            with _open_entry(archive, audio_entry, AUDIO_LIMIT) as audio:
                if audio.read(len(FLAC_MAGIC)) != FLAC_MAGIC:
                    raise ValueError("the audio must be FLAC")
            score_document = _read_json(archive, _entry_name(manifest, "score_entry"), SCORE_LIMIT)
            return BasstabProject(
                project_id=_project_id(manifest.get("project_id")),
                title=_text(manifest, "title"),
                artist=_text(manifest, "artist", optional=True),
                album=_text(manifest, "album", optional=True),
                arrangement=_text(manifest, "arrangement"),
                year=_year(manifest.get("year")),
                duration=float(duration),
                audio_entry=audio_entry,
                source=source,
                score=parse_score(score_document, tuning, version),
            )
    except (zipfile.BadZipFile, EOFError, NotImplementedError, RuntimeError,
            zlib.error) as error:
        raise ValueError(f"the BassTab file is damaged or unsupported: {error}") from error


def read_recording(path: Path) -> Recording:
    """Check that a FLAC file decodes to its end, and measure it."""
    if not path.is_file():
        raise ValueError(f"the audio file does not exist: {path}")
    with path.open("rb") as file:
        if file.read(len(FLAC_MAGIC)) != FLAC_MAGIC:
            raise ValueError("the audio must be a FLAC file; convert other formats to FLAC first")
    if path.stat().st_size > AUDIO_LIMIT:
        raise ValueError("the audio file is larger than 1 GB")
    try:
        with soundfile.SoundFile(str(path)) as audio:
            decoded = sum(len(block) for block in audio.blocks(blocksize=CHUNK, dtype="int32"))
            if decoded == 0 or decoded != audio.frames:
                raise ValueError("the FLAC file is empty or incomplete")
            return Recording(
                path, decoded / audio.samplerate,
                audio.title.strip(), audio.artist.strip(), audio.album.strip(),
                _year(audio.date),
            )
    except soundfile.LibsndfileError as error:
        raise ValueError(f"the FLAC file cannot be decoded: {error}") from error


def prepare_recording(source: Path, folder: Path) -> Recording:
    """The recording as FLAC: the file itself when it is one, else a conversion in ``folder``.

    The pipeline analyses audio that FFmpeg decoded, and FFmpeg decodes it here
    too, so encoder delay and padding are treated the same and times agree.
    """
    with source.open("rb") as file:
        is_flac = file.read(len(FLAC_MAGIC)) == FLAC_MAGIC
    if is_flac:
        try:
            return read_recording(source)
        except ValueError:
            pass  # For example a stream without a length: rewrite it.
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("FFmpeg must be available on PATH to convert the recording to FLAC")
    converted = folder / "recording.flac"
    depth = ["-sample_fmt", "s16"] if source.suffix.lower() in LOSSY_SUFFIXES else []
    try:
        subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(source.resolve()),
             "-map", "0:a:0", "-vn", "-c:a", "flac", *depth, str(converted)],
            check=True, capture_output=True,
        )
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"the recording could not be converted to FLAC: {detail}") from error
    return read_recording(converted)


def _tail_warnings(score: NativeScore, duration: float) -> tuple[str, ...]:
    """Notes after the recording are kept, but they cannot be heard or reached."""
    late = [note for note in score.notes if note.end > duration + TAIL_TOLERANCE_SECONDS]
    if not late:
        return ()
    end = max(note.end for note in late)
    return (f"{len(late)} notes continue past the {duration:.3f}s recording, up to {end:.3f}s; "
            "check that this is the recording the draft was made from",)


def _store_audio(archive: zipfile.ZipFile, audio: Path) -> str:
    """Copy the recording unchanged and return its digest. FLAC is already compressed."""
    digest = hashlib.sha256()
    entry = zipfile.ZipInfo.from_file(audio, AUDIO_ENTRY, strict_timestamps=False)
    entry.compress_type = zipfile.ZIP_STORED
    with audio.open("rb") as source, archive.open(entry, "w") as target:
        while chunk := source.read(CHUNK):
            digest.update(chunk)
            target.write(chunk)
    return digest.hexdigest()


def _publish(staged: Path, output: Path) -> None:
    """Give a finished file its name in one step, refusing to replace another."""
    if os.name == "nt":
        os.rename(staged, output)  # Windows refuses an existing target.
    else:
        os.link(staged, output)


def _open_entry(archive: zipfile.ZipFile, name: str, limit: int) -> IO[bytes]:
    """Open one entry by its exact name; the other entries are never touched."""
    entries = [entry for entry in archive.infolist() if entry.filename == name]
    if len(entries) != 1:
        problem = "is missing from" if not entries else "appears more than once in"
        raise ValueError(f"{name} {problem} the BassTab file")
    if entries[0].file_size > limit:
        raise ValueError(f"{name} is too large")
    return archive.open(entries[0])


def _read_json(archive: zipfile.ZipFile, name: str, limit: int) -> dict[str, Any]:
    with _open_entry(archive, name, limit) as file:
        data = file.read()
    try:
        document = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as error:
        raise ValueError(f"{name} is not valid UTF-8 JSON") from error
    if not isinstance(document, dict):
        raise ValueError(f"{name} must hold a JSON object")
    return document


def _entry_name(manifest: dict[str, Any], key: str) -> str:
    name = manifest.get(key)
    if not isinstance(name, str) or any(mark in name for mark in "\\:\0") \
            or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError(f"the manifest {key} must be a plain path inside the archive")
    return name


def _text(manifest: dict[str, Any], key: str, *, optional: bool = False) -> str:
    value = manifest.get(key, "" if optional else None)
    if not isinstance(value, str) or not (optional or value.strip()):
        raise ValueError(f"the manifest {key} must be text")
    return value


def _year(value: object) -> int | None:
    """A four-digit year from a tag such as ``1990-05-01``, or None; it is only shown."""
    text = str(value)[:4] if isinstance(value, (str, int)) else ""
    return int(text) if text.isdecimal() and 1000 <= int(text) <= 2999 else None


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _project_id(value: object) -> str:
    try:
        if isinstance(value, str) and str(uuid.UUID(value)) == value.lower():
            return value
    except ValueError:
        pass
    raise ValueError("the manifest project_id must be a UUID")


def _json(document: object, indent: int | None = None) -> bytes:
    text = json.dumps(document, ensure_ascii=False, allow_nan=False, indent=indent)
    return (text + "\n").encode("utf-8")


def _sha256(file: IO[bytes]) -> str:
    digest = hashlib.sha256()
    while chunk := file.read(CHUNK):
        digest.update(chunk)
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return _sha256(file)


def _entry_sha256(path: Path, name: str) -> str:
    """The digest of one stored entry; reading it also checks the ZIP's own checksum."""
    with zipfile.ZipFile(path) as archive, archive.open(name) as file:
        return _sha256(file)
