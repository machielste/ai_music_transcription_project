"""Local V1 overhaul trial. The agent edits a complete text score in place."""

import argparse
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import replace
from pathlib import Path

from bass_transcriber.review.edits import RevisionResult, _changes
from bass_transcriber.review.score import SLOTS_PER_BAR, ScoreNote, SongScore, validate_score
from bass_transcriber.review.session import ReviewSession, file_sha256, new_id


def header(score: SongScore, index: int) -> str:
    return f"b{index + 1} {score.seconds_at(index * SLOTS_PER_BAR):.3f}s |"


def render(score: SongScore) -> str:
    bars: list[list[str]] = [[] for _ in score.bar_tempos]
    for n in score.notes:
        bar, offset = divmod(n.start_slot, SLOTS_PER_BAR)
        bars[bar].append(f"{offset}:{score.string_name(n.string)}{n.fret}/{n.end_slot-n.start_slot}")
    return "".join(f"{header(score, i)} {' '.join(row) or '-'}\n" for i, row in enumerate(bars))


def revision(base: SongScore, text: str, number: int) -> RevisionResult:
    rows = text.splitlines()
    if len(rows) != len(base.bar_tempos):
        raise ValueError("Keep every bar, including silent bars")
    old = {(n.start_slot, n.string): n for n in base.notes}
    notes: list[ScoreNote] = []
    for i, line in enumerate(rows):
        prefix = header(base, i)
        if not line.startswith(prefix):
            raise ValueError(f"Expected {prefix}")
        body = line[len(prefix):].strip()
        if body == "-":
            continue
        if not body:
            raise ValueError(f"Use - for an empty bar at b{i+1}")
        for token in body.split():
            match = re.fullmatch(r"(\d+):([A-G])(\d+)/(\d+)", token)
            if not match or match[2] not in base.string_numbers or int(match[1]) >= SLOTS_PER_BAR:
                raise ValueError(f"Bad note at b{i+1}: {token}")
            start = i * SLOTS_PER_BAR + int(match[1])
            string = base.string_numbers[match[2]]
            fret = int(match[3])
            previous = old.get((start, string))
            note_id = previous.id if previous else f"v{number}-{len(notes)+1}"
            notes.append(ScoreNote(note_id, base.open_pitch(string)+fret, start,
                                   start+int(match[4]), string, fret,
                                   kept=previous is None or previous.fret != fret))
    if not notes:
        raise ValueError("Empty transcription")
    notes.sort(key=lambda n: (n.start_slot, n.string))
    score = replace(base, notes=tuple(notes))
    validate_score(score)
    changes = _changes(base, score, {n.id: "own" for n in (*base.notes, *notes)}, [])
    return RevisionResult(score, (), changes)


def prepare(song: Path, video: Path | None, instructions: str) -> Path:
    if video and not video.is_file():
        raise FileNotFoundError(video)
    session = ReviewSession.open(song)
    if session.original_changed():
        raise ValueError("Original song changed since review began")
    score = session.version_score(1)
    folder = session.root / "trials" / new_id("overhaul")
    folder.mkdir(parents=True)
    with zipfile.ZipFile(session.original) as archive:
        root = ET.fromstring(archive.read("the_song.dat").rstrip(b"\0"))
        entry = root.findtext("Backing_track1/audio/data_file")
        if not entry:
            raise ValueError("Missing embedded recording")
        suffix = Path(root.findtext("Backing_track1/audio/name") or "").suffix
        mix = folder / ("mix" + (suffix if re.fullmatch(r"\.\w{1,8}", suffix) else ".snd"))
        with archive.open(entry) as src, mix.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    (folder / "score.txt").write_text(render(score), encoding="utf-8")
    prompt = f"""Improve this entire bass transcription for accuracy and playability.
Edit score.txt directly. Rewrite as much or as little as you find justified.
Original recording: {mix.name}. Use it as the musical reference.
"""
    if stem := session.stem_audio():
        prompt += f"Separated bass: {stem.resolve()}\n"
    if video:
        prompt += f"Cover: {video.resolve()} (timing and performance may differ).\n"
    prompt += f"""
{score.title}, {score.tuning_name}, fingering style {session.profile or 'lowest fret'}.
Keep all bar headers (bar number and song seconds). Each 4/4 bar has 32 slots.
0:A5/8 means start at offset 0, A string fret 5, sustain 8 slots.
Offsets 0-31, frets 0-24. Durations can cross bars. Use - for no new attacks.
In your reply mention uncertainties, any media you could not inspect and anything
you needed but lacked.

{instructions}
"""
    (folder / "prompt.txt").write_text(prompt, encoding="utf-8")
    return folder


def publish(folder: Path) -> Path | None:
    session = ReviewSession.load(folder.resolve().parents[1])
    if file_sha256(session.original) != session.meta["song_sha256"]:
        raise ValueError("Original song changed since review began")
    text = (folder / "score.txt").read_text(encoding="utf-8-sig")
    job = session.begin_job(1, [])
    try:
        result = revision(session.version_score(1), text, max(session.version_numbers()) + 1)
        path = None
        if result.changes:
            version = session.write_version(1, result, comments=[], replies=[],
                                            summary=f"AI overhaul from V1 ({folder.name})",
                                            job=None)
            path = session.version_song(version["number"])
        session.update_job(job, state="done", message="Overhaul complete")
        return path
    except BaseException as exc:
        session.update_job(job, state="failed", message=str(exc))
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    start = commands.add_parser("prepare")
    start.add_argument("song", type=Path)
    start.add_argument("--video", type=Path)
    start.add_argument("--prompt", default="")
    commands.add_parser("publish").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        print(prepare(args.song, args.video, args.prompt))
    else:
        print(publish(args.folder) or "No changes")


if __name__ == "__main__":
    main()
