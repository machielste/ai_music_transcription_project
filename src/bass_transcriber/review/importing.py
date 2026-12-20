"""Personal native copies of songs that came from another format.

The Tab Player decodes Rocksmith and ToneLib files. It hands over the chart it
plays and the full backing audio, and :func:`import_chart` packages both as
version 1 of a ``.basstab``. Times, techniques and sustains are taken as they
are: nothing is detected, quantized or re-fingered.

A ToneLib song that already has a review history is converted by
:func:`migrate_session` instead, with every version, comment and pin. The
original song and its ``.review`` folder are only read.
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

from bass_transcriber.export.basstab import (
    BasstabExport,
    Recording,
    prepare_recording,
    read_basstab,
    write_basstab,
)
from bass_transcriber.native_score import (
    TIME_DECIMALS,
    NativeBeat,
    NativeScore,
    check_tuning,
    parse_score,
)
from bass_transcriber.review.native import NativeSongScore, encode_notes
from bass_transcriber.review.native_session import NativeSession, new_meta, review_score
from bass_transcriber.review.score import SLOTS_PER_BAR, SLOTS_PER_BEAT, ScoreNote, SongScore
from bass_transcriber.review.session import (
    Document,
    ReviewSession,
    detect_profile,
    read_json,
    run_files,
    session_dir_for,
    write_json,
)

_NOTE_FIELDS = ("time", "end", "string", "fret", "techniques", "slide_to", "slide_unpitched_to",
                "slide_path")


def import_chart(request: Document, audio: Path, output: Path,
                 *, run_of: Path | None = None) -> Document:
    """Package a player chart and its audio as a new project with a review session.

    ``request`` holds the normalized ``chart``, its ``source`` and optionally
    ``album`` and ``year``. ``run_of`` is a generated song whose bass stem, raw
    notes and fingering style belong to the copy as well.
    """
    chart = request["chart"]
    tuning = check_tuning(chart.get("tuning"))
    beats, skipped = _usable_beats(chart.get("beats") or [])
    notes = [{"id": f"n{index}", **{key: note[key] for key in _NOTE_FIELDS if key in note}}
             for index, note in enumerate(chart.get("notes") or [], start=1)]
    score = parse_score({"beats": beats, "notes": notes}, tuning)
    source = dict(request["source"])
    if run_of is not None:
        source["fingering_profile"] = detect_profile(run_of)[0]
    with tempfile.TemporaryDirectory(prefix="basstab-import-") as folder:
        recording = prepare_recording(audio, Path(folder))
        recording = Recording(recording.path, recording.duration, year=request.get("year"))
        exported = write_basstab(
            output, score, recording, title=chart.get("title") or output.stem,
            artist=chart.get("artist") or "", album=request.get("album") or "",
            arrangement=chart.get("arrangement") or "Bass", source=source, new_notes=False,
        )
    _start_session(exported, run_of)
    warnings = list(exported.warnings)
    if skipped:
        warnings.append(f"{skipped} beat markers were out of order and left out")
    return {"project": str(output), "project_id": exported.project.project_id,
            "notes": len(score.notes), "warnings": warnings}


def migrate_session(song: Path, output: Path) -> Document:
    """Convert a reviewed ToneLib song into a native project with the same history."""
    old = ReviewSession.open(song, create=False)
    if old.original_changed():
        raise ValueError("the original song changed after its review started")
    job = old.job()
    if job is not None and job.get("state") == "running":
        raise ValueError("an AI pass is still running for this song")
    base = old.version_score(1)
    root = session_dir_for(output)
    if root.exists():
        raise FileExistsError(f"a review session already exists: {root}")
    try:
        with tempfile.TemporaryDirectory(prefix="basstab-migrate-") as folder:
            exported = write_basstab(
                output, _as_native(base), _embedded_recording(old, Path(folder)),
                title=base.title.removesuffix(" - Bass"), new_notes=False,
                source={"kind": "tonelib", "fingering_profile": old.profile,
                        "file": old.original.name, "sha256": old.meta["song_sha256"]},
            )
        session = _start_session(exported, old.original, migrated_from=str(old.root))
        score = review_score(exported.project)
        for number in old.version_numbers()[1:]:
            record = old.version(number)
            notes = encode_notes(_native_version(score, old.version_score(number)))
            write_json(session.root / f"v{number}.json", {
                **{key: value for key, value in record.items() if key not in ("song", "notes")},
                "project_id": exported.project.project_id,
                "project_sha256": session.meta["song_sha256"], "notes": notes,
            }, exclusive=True)
        if (old.root / "comments").is_dir():
            shutil.copytree(old.root / "comments", session.root / "comments")
        _check_migration(old, NativeSession.load(session.root))
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        output.unlink(missing_ok=True)
        raise
    return {"project": str(output), "project_id": exported.project.project_id,
            "notes": len(base.notes), "versions": old.version_numbers(),
            "warnings": list(exported.warnings)}


def _start_session(exported: BasstabExport, run_of: Path | None,
                   **details: object) -> NativeSession:
    """Create the copy's session now, so it knows the files of the original run."""
    stem, raw_notes = run_files(run_of) if run_of is not None else (None, None)
    root = session_dir_for(exported.output)
    root.mkdir()
    write_json(root / "session.json", {
        **new_meta(exported.output.resolve(), exported.project, stem=stem, raw_notes=raw_notes),
        **details,
    }, exclusive=True)
    return NativeSession(root, read_json(root / "session.json"))


def _usable_beats(raw: Sequence[Document]) -> tuple[list[Document], int]:
    """Beats in increasing order. A few authored charts repeat or reverse a marker."""
    beats: list[Document] = []
    for beat in raw:
        time = round(float(beat["time"]), TIME_DECIMALS)
        if time >= 0 and (not beats or time > beats[-1]["time"]):
            beats.append({"time": time, "bar": bool(beat["bar"])})
    return beats, len(raw) - len(beats)


def _as_native(score: SongScore) -> NativeScore:
    """A ToneLib score's own playback times, as the player has always shown them."""
    beats = tuple(
        NativeBeat(score.seconds_at(bar * SLOTS_PER_BAR + beat * SLOTS_PER_BEAT), beat == 0)
        for bar in range(len(score.bar_tempos)) for beat in range(4)
    )
    tuning = tuple(pitch for _, pitch in sorted(score.strings, reverse=True))
    empty = NativeSongScore(score.title, score.strings, beats, score.duration_seconds, True,
                            tuple(_in_seconds(score, note) for note in score.notes))
    return NativeScore(tuning, empty.native().notes, beats)


def _in_seconds(score: SongScore, note: ScoreNote) -> ScoreNote:
    return ScoreNote(
        note.id, note.pitch, round(score.seconds_at(note.start), TIME_DECIMALS),
        round(score.seconds_at(note.end), TIME_DECIMALS), note.string, note.fret,
        note.pinned, note.kept,
    )


def _native_version(base: NativeSongScore, version: SongScore) -> NativeSongScore:
    return base.with_notes(_in_seconds(version, note) for note in version.notes)


def _embedded_recording(session: ReviewSession, folder: Path) -> Recording:
    """The song's own recording; ToneLib stores it unchanged under an opaque name."""
    path, entry = session.backing()
    audio = folder / "embedded"
    with zipfile.ZipFile(path) as archive, archive.open(entry) as source, \
            audio.open("wb") as target:
        shutil.copyfileobj(source, target)
    recording = prepare_recording(audio, folder)
    return Recording(recording.path, recording.duration, year=recording.year)


def _check_migration(old: ReviewSession, new: NativeSession) -> None:
    """Compare every version, pin, comment and reply before anyone relies on the copy."""
    if new.version_numbers() != old.version_numbers():
        raise ValueError("the converted history misses a version")
    for number in old.version_numbers():
        before, after = old.version_score(number), new.version_score(number)
        expected = {n.id: _in_seconds(before, n) for n in before.notes}
        if {n.id: n for n in after.notes} != expected:
            raise ValueError(f"the converted version {number} differs from the original")
        kept = ("parent", "created", "comments", "replies", "summary", "own_fixes", "changes")
        if number > 1 and any(old.version(number).get(key) != new.version(number).get(key)
                              for key in kept):
            raise ValueError(f"the converted history of version {number} is incomplete")
    if new.comments() != old.comments():
        raise ValueError("the converted comments differ from the original")
    times = [beat.time for beat in read_basstab(new.original).score.beats]
    if any(b <= a for a, b in pairwise(times)):
        raise ValueError("the converted beats are out of order")
