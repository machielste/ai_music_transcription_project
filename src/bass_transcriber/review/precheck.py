"""Check an Astra pass's edited score before it finishes, with the reader that publishes it.

An Astra job folder gets ``check-base.json``: the exact score the pass started
from (every note with its id, full-precision times and player-requested marks,
the beats, the tuning) and the prefix for new note ids. It is written from the
score in memory and holds no paths. This command reads that snapshot and
``score.txt`` and runs :func:`bass_transcriber.review.rewrite.read_rewrite`
exactly as publishing will, then says what would happen::

    python -I -B -m bass_transcriber.review.precheck [job folder]

It writes nothing, takes no lock and never publishes: the publisher stays the
final authority. Exit status 0 means the edits would all apply, 1 that a
version would be published without some of them, and 2 that nothing would be.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bass_transcriber.native_score import NativeBeat
from bass_transcriber.review.native import NativeSongScore, label
from bass_transcriber.review.rewrite import Rewrite, RewriteError, read_rewrite
from bass_transcriber.review.score import ScoreNote

SNAPSHOT = "check-base.json"
FORMAT = "bass-transcriber whole-song check"
MATERIAL_TRIM_SECONDS = 0.03  # Smaller trims come from rounding in the text.
MAX_ITEMS = 12

OK, NOT_CLEAN, FAILED = 0, 1, 2


def write_snapshot(folder: Path, score: NativeSongScore, base_version: int,
                   new_id_prefix: str) -> None:
    """Save the starting score for the check, and make sure it reads back identically."""
    document = {
        "format": FORMAT, "base_version": base_version, "new_id_prefix": new_id_prefix,
        "complete": True,
        "title": score.title, "strings": [list(item) for item in score.strings],
        "recording_seconds": score.recording_seconds, "monophonic": score.monophonic,
        "beats": [[beat.time, beat.bar] for beat in score.beats],
        "notes": [[n.id, n.pitch, n.start, n.end, n.string, n.fret, n.pinned, n.kept,
                   list(n.techniques), n.slide_to, n.slide_unpitched_to,
                   [list(point) for point in n.slide_path]] for n in score.notes],
    }
    # Python writes floats so that they read back to the same value.
    text = json.dumps(document, ensure_ascii=False, separators=(",", ":"))
    if _score(json.loads(text)) != score:
        raise ValueError("the starting score does not survive its check snapshot")
    (folder / SNAPSHOT).write_text(text + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Snapshot:
    score: NativeSongScore
    base_version: int
    new_id_prefix: str
    complete: bool


def read_snapshot(folder: Path) -> Snapshot:
    document = json.loads((folder / SNAPSHOT).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise ValueError(f"{SNAPSHOT} is not a check snapshot")
    return Snapshot(_score(document), int(document["base_version"]),
                    str(document["new_id_prefix"]), bool(document["complete"]))


def _score(document: dict[str, Any]) -> NativeSongScore:
    # Snapshots from before slide paths have eleven fields per note.
    notes = tuple(
        ScoreNote(str(i), int(p), float(s), float(e), int(st), int(f), bool(pin), bool(kept),
                  tuple(str(t) for t in tech), _fret(slide), _fret(trail),
                  tuple((float(at), int(fret)) for at, fret in (path[0] if path else ())))
        for i, p, s, e, st, f, pin, kept, tech, slide, trail, *path in document["notes"])
    return NativeSongScore(
        str(document["title"]), tuple((int(a), int(b)) for a, b in document["strings"]),
        tuple(NativeBeat(float(t), bool(bar)) for t, bar in document["beats"]),
        float(document["recording_seconds"]), bool(document["monophonic"]), notes,
    )


def _fret(value: object) -> int | None:
    return None if value is None else int(value)  # type: ignore[call-overload]


@dataclass
class Outcome:
    """What publishing the folder's score would do."""

    status: int
    headline: str
    sections: list[tuple[str, list[str]]] = field(default_factory=list)
    summary: str = ""
    rewrite: Rewrite | None = None  # What the reader made of the score, when it could.

    def text(self) -> str:
        parts = [self.headline]
        for title, items in self.sections:
            if items:
                shown = items[:MAX_ITEMS]
                more = [f"  ... and {len(items) - len(shown)} more"] if len(items) > len(shown) \
                    else []
                parts += [title, *(f"  - {item}" for item in shown), *more]
        if self.summary:
            parts.append(self.summary)
        parts.append("Nothing was written; publishing reads score.txt again when you finish.")
        return "\n".join(parts)


def check(folder: Path) -> Outcome:
    """Read the folder's score as publishing would, without changing anything."""
    try:
        snapshot = read_snapshot(folder)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return Outcome(FAILED, f"CHECK UNAVAILABLE - {SNAPSHOT} cannot be read ({error}).")
    try:
        lines = (folder / "score.txt").read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        return Outcome(FAILED, f"CHECK FAILED - score.txt cannot be read ({error}).")
    outcome = check_lines(snapshot, lines)
    if report := _report_problem(folder):
        outcome.sections.insert(0, ("report.json (the whole pass fails without a readable one):",
                                    [report]))
        if outcome.status != FAILED:
            outcome.status = FAILED
            score = outcome.headline.removeprefix("CHECK ")
            outcome.headline = f"CHECK FAILED - report.json is not usable. Score: {score}"
    return outcome


def check_lines(snapshot: Snapshot, lines: Sequence[str]) -> Outcome:
    """The verdict for these lines, following the publisher's steps one by one."""
    base = snapshot.score
    if not lines:
        return Outcome(OK, "CHECK OK - score.txt is empty, so no new version would be "
                           "published.")
    try:
        rewrite = read_rewrite(base, lines, new_id_prefix=snapshot.new_id_prefix,
                               complete=snapshot.complete)
    except RewriteError as error:
        head, *_ = str(error).split("\n", 1)
        return Outcome(FAILED, "CHECK FAILED - nothing would be published. Fix this and run "
                               "the check again.",
                       [(f"Fatal: {head}", list(error.problems))])
    except ValueError as error:  # The finished score itself is invalid.
        return Outcome(FAILED, "CHECK FAILED - nothing would be published. Fix this and run "
                               "the check again.", [(f"Fatal: {error}", [])])
    return _verdict(base, rewrite)


def _verdict(base: NativeSongScore, rewrite: Rewrite) -> Outcome:
    clashes = set(rewrite.clashes)
    rejected = [line for line in rewrite.rejected if line not in clashes]
    trims = [f"{trim.note} at {base.position(trim.start)} loses {trim.seconds:.3f} s at "
             f"{trim.next_note}"
             for trim in rewrite.trims if trim.seconds >= MATERIAL_TRIM_SECONDS]
    sections = [
        ("Rejected lines; each bar keeps its current notes. A line shows its first problem "
         "only (fix and recheck):", rejected),
        ("Clashes; the second note was dropped:", list(rewrite.clashes)),
        ("Player-requested notes (*) stay as they are; your edit there does not apply:",
         list(rewrite.protected)),
        ("Hammer-on and pull-off marks that would be dropped; the notes stay:",
         list(rewrite.unlinked)),
        (f"Advisory: sustains cut short at the next note on their string (over "
         f"{MATERIAL_TRIM_SECONDS * 1000:.0f} ms):", trims),
    ]
    summary = _summary(base, rewrite)
    if rejected or rewrite.clashes or rewrite.unlinked:
        lost = len(rejected) + len(rewrite.clashes) + len(rewrite.unlinked)
        then = ("A version would still be published without those lines." if rewrite.changes else
                "No version would be published, since nothing else changes.")
        headline = f"CHECK NOT CLEAN - {lost} edit{'s' * (lost != 1)} would be lost. {then}"
        return Outcome(NOT_CLEAN, headline, sections, summary, rewrite)
    note = " (see the notes above)" if rewrite.protected else ""
    if not rewrite.changes:
        return Outcome(OK, "CHECK OK - nothing would change, so no new version would be "
                           f"published{note}.", sections, rewrite=rewrite)
    return Outcome(OK, f"CHECK OK - every line reads back{note}.", sections, summary, rewrite)


def _summary(base: NativeSongScore, rewrite: Rewrite) -> str:
    if not rewrite.changes:
        return "Would apply: nothing; the score stays as it is."
    kinds = [change.kind for change in rewrite.changes]
    bars = sorted({base.bar_of(note.start) for change in rewrite.changes
                   for note in (change.before, change.after) if note is not None})
    names = [label(base, bar) for bar in bars]
    shown = ", ".join(names[:20]) + (f" and {len(names) - 20} more" if len(names) > 20 else "")
    counts = ", ".join(f"{kind} {kinds.count(kind)}" for kind in sorted(set(kinds)))
    return (f"Would apply: {len(kinds)} note change{'s' * (len(kinds) != 1)} in "
            f"{len(bars)} bar{'s' * (len(bars) != 1)} ({counts}): {shown}.")


def _report_problem(folder: Path) -> str:
    path = folder / "report.json"
    if not path.exists():
        return ""  # Usually written last.
    try:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        return f"not valid JSON: {error}"
    return "" if isinstance(report, dict) else "not a JSON object"


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) > 1 or any(a in ("-h", "--help") for a in arguments):
        print(__doc__)
        return FAILED if len(arguments) > 1 else OK
    outcome = check(Path(arguments[0] if arguments else "."))
    sys.stdout.write(outcome.text() + "\n")
    return outcome.status


if __name__ == "__main__":
    raise SystemExit(main())
