"""Compare saved ToneLib placements in the existing browser debugger."""

from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

from bass_transcriber.fingering_debug import (
    _STRING_NAMES_BY_OPEN_PITCH,
    _timeline_metrics,
    start_comparison_debugger,
)
from bass_transcriber.fingering_experiment import _invariant_score, _read_score
from bass_transcriber.tab.timeline import ResolvedTabNote


def build_project_comparison(
    reference: Path, alternative: Path, *, labels: tuple[str, str] = ("Combined", "ML-assisted"),
) -> dict[str, object]:
    """Read exact saved attacks and ties, using each bar's tempo for playback."""
    roots = []
    for project in (reference, alternative):
        with ZipFile(project) as archive:
            roots.append(ET.fromstring(archive.read("the_song.dat").rstrip(b"\0")))
    if _invariant_score(roots[0]) != _invariant_score(roots[1]):
        raise ValueError("comparison projects must differ only in title and placements")

    headers = roots[0].findall("BarIndex/Bar")
    bar_times = [0.0]
    for header in headers:
        bar_times.append(bar_times[-1] + 240 / int(header.attrib["tempo"]))

    def seconds(slot: int) -> float:
        bar, offset = divmod(slot, 32)
        if bar == len(headers) and offset == 0:
            return bar_times[-1]
        return bar_times[bar] + offset * 7.5 / int(headers[bar].attrib["tempo"])

    strategies: list[dict[str, object]] = []
    playback: list[dict[str, object]] = []
    expected: list[tuple[int, int, int]] | None = None
    for index, (root, label) in enumerate(zip(roots, labels, strict=True)):
        notes, strings, _ = _read_score(root)
        events = [(n.event.pitch, n.event.start_slot, n.event.end_slot) for n in notes]
        if expected is not None and events != expected:
            raise ValueError("comparison projects have different sounding pitches or ties")
        expected = events
        resolved = [ResolvedTabNote(*event, n.string, n.fret)
                    for event, n in zip(events, notes, strict=True)]
        note_documents = [{
            "pitch": n.pitch, "start_slot": n.start_slot, "end_slot": n.end_slot,
            "start_seconds": seconds(n.start_slot), "end_seconds": seconds(n.end_slot),
            "string": n.string, "fret": n.fret,
        } for n in resolved]
        if index == 0:
            playback = [{"pitch": n.pitch, "start_seconds": seconds(n.start_slot),
                         "end_seconds": seconds(n.end_slot)} for n in resolved]
        strategies.append({
            "profile": "reference" if index == 0 else "alternative", "label": label,
            "notes": note_documents, "metrics": _timeline_metrics(resolved),
            "dropped_pitches": [], "pruned_chords": [],
        })
    return {
        "schema_version": 1, "document_type": "bass_fingering_comparison",
        "source_name": roots[0].findtext("info/name", reference.stem),
        "bpm": 240 * len(headers) / bar_times[-1], "onset_delay_seconds": 0.0,
        "duration_seconds": bar_times[-1], "reference_profile": "reference",
        "strings": [{"number": number, "name": _STRING_NAMES_BY_OPEN_PITCH[pitch],
                     "open_pitch": pitch} for number, pitch in strings],
        "playback_notes": playback, "strategies": strategies,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("alternative", type=Path)
    parser.add_argument("--session-dir", type=Path, required=True,
                        help="new folder for backing audio and the comparison document")
    parser.add_argument("--reference-label", default="Combined")
    parser.add_argument("--alternative-label", default="ML-assisted")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    comparison = build_project_comparison(
        args.reference, args.alternative,
        labels=(args.reference_label, args.alternative_label),
    )
    args.session_dir.mkdir(parents=True, exist_ok=False)
    audio = args.session_dir / "backing.flac"
    with ZipFile(args.reference) as archive:
        root = ET.fromstring(archive.read("the_song.dat").rstrip(b"\0"))
        entry = root.findtext("Backing_track1/audio/data_file")
        if entry is None:
            raise ValueError("reference project has no embedded backing audio")
        with archive.open(entry) as source, audio.open("xb") as destination:
            if source.read(4) != b"fLaC":
                raise ValueError("expected FLAC backing audio in the generated project")
            destination.write(b"fLaC")
            shutil.copyfileobj(source, destination)
    (args.session_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8",
    )
    session = start_comparison_debugger(
        audio, comparison, port=args.port, open_browser=not args.no_open,
    )
    (args.session_dir / "url.txt").write_text(session.url, encoding="utf-8")
    print(f"Fingering debugger: {session.url}", flush=True)
    try:
        session.wait()
    except KeyboardInterrupt:
        pass
    finally:
        session.stop()


if __name__ == "__main__":
    main()
