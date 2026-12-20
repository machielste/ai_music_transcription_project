"""Astra's check of its own score, against the reader that publishes it.

The one-beat bars repeat ALL IS VANITY's two lost edits (bars 118 and 125 of its
whole-song V2): an attack written past the end of a bar one beat long.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile
from test_native_review import EADG, _private_guidance, edit, song_score  # noqa: F401

from bass_transcriber.export.basstab import read_recording, write_basstab
from bass_transcriber.native_score import NativeBeat, NativeNote, NativeScore
from bass_transcriber.review import astra, precheck, whole_song
from bass_transcriber.review.native import NativeSongScore, encode_notes, view
from bass_transcriber.review.native_session import NativeSession
from bass_transcriber.review.precheck import FAILED, NOT_CLEAN, OK, Snapshot, check_lines
from bass_transcriber.review.session import open_session

# Bars of 4, 1, 4, 4 and 4 beats at 600 ms a beat; bar 2 is one beat long.
DOWNBEATS = (0, 4, 5, 9, 13)
ODD_BEATS = tuple(NativeBeat(round(0.4 + i * 0.6, 6), i in DOWNBEATS) for i in range(18))
NOTES = (
    NativeNote("a1", 0.4, 1.0, 0, 5), NativeNote("a2", 1.0, 1.6, 1, 4),
    NativeNote("a3", 1.6, 2.2, 1, 7), NativeNote("a4", 2.2, 2.8, 2, 5),
    NativeNote("m1", 2.8, 2.968, 2, 12),  # Bar 2, the one-beat bar.
    NativeNote("c1", 3.4, 4.0, 0, 5), NativeNote("c2", 4.0, 4.6, 1, 4),
    NativeNote("c3", 4.6, 5.2, 1, 7), NativeNote("c4", 5.2, 5.8, 2, 5),
    NativeNote("d1", 5.8, 6.4, 0, 3), NativeNote("e1", 8.2, 8.8, 0, 3),
)
VANITY_118 = "b2 | 1@D:12/0.28#m1 2.28@G:7/0.25"
VANITY_125 = "b2 | 1@D:12/0.28#m1 2.06@G:9/0.25 2.32@A:12/0.25"
REPAIRED = "b2 | 1@D:12/0.28#m1 1.28@G:7/0.25 1.56@G:9/0.25"


def odd_score(notes: tuple[NativeNote, ...] = NOTES) -> NativeSongScore:
    return song_score(notes, beats=ODD_BEATS)


def snapshot(score: NativeSongScore) -> Snapshot:
    return Snapshot(score, 1, "v2-", True)


def lines_with(score: NativeSongScore, *replacements: str) -> list[str]:
    """The full view with some bars' lines replaced."""
    lines = view(score).splitlines()
    for new in replacements:
        head = new.partition("|")[0].split()[0] + " "
        lines = [new if text.startswith(head) else text for text in lines]
    return lines


def section(outcome: precheck.Outcome, start: str) -> list[str]:
    return next((items for title, items in outcome.sections if title.startswith(start)), [])


# The two failure patterns and their repair


@pytest.mark.parametrize("bad", [VANITY_118, VANITY_125], ids=["bar 118", "bar 125"])
def test_an_attack_past_a_one_beat_bar_is_reported_with_the_bars_span(bad: str) -> None:
    score = odd_score()
    outcome = check_lines(snapshot(score), lines_with(score, bad))
    assert outcome.status == NOT_CLEAN
    assert outcome.headline.startswith("CHECK NOT CLEAN - 1 edit would be lost")
    [rejected] = section(outcome, "Rejected lines")
    assert rejected.startswith("b2 | 1@D:12/0.28#m1")
    assert "b2 has 1 beat, so its attacks are from 1 to below 2 (2.800-3.400 s" in rejected
    assert "the next line starts at 3.400 s" in rejected and "bar 3 beat 1." in rejected
    assert outcome.rewrite is not None and not outcome.rewrite.changes
    assert "No version would be published" in outcome.headline


def test_the_repaired_bar_reads_back_and_says_what_would_apply() -> None:
    score = odd_score()
    outcome = check_lines(snapshot(score), lines_with(score, REPAIRED))
    assert outcome.status == OK and outcome.headline == "CHECK OK - every line reads back."
    assert outcome.rewrite is not None
    assert {n.id for n in outcome.rewrite.score.notes} - {n.id for n in score.notes} == {
        "v2-1", "v2-2"}
    assert outcome.summary == "Would apply: 2 note changes in 1 bar (added 2): b2."
    assert not any(items for _, items in outcome.sections)
    assert "Nothing was written" in outcome.text()


def test_an_unchanged_score_keeps_every_exact_time() -> None:
    odd = (*NOTES, NativeNote("x", 6.4123456, 6.5000001, 3, 9, ("slap", "ghost"), None, 3))
    score = odd_score(tuple(sorted(odd, key=lambda n: n.time)))
    outcome = check_lines(snapshot(score), view(score).splitlines())
    assert outcome.status == OK and "nothing would change" in outcome.headline
    assert outcome.rewrite is not None and outcome.rewrite.score == score
    assert check_lines(snapshot(score), []).headline.startswith("CHECK OK - score.txt is empty")


@pytest.mark.parametrize("beats_per_bar", [2, 4])
def test_the_near_boundary_rule_still_holds(beats_per_bar: int) -> None:
    beats = tuple(NativeBeat(round(i * 0.58, 2), i % beats_per_bar == 0)
                  for i in range(2 * beats_per_bar + 1))
    boundary = beats[beats_per_bar].time
    score = song_score((NativeNote("a", 0.0, 0.29, 0, 3),
                        NativeNote("b", boundary, boundary + 0.29, 1, 4)), beats=beats)
    inside = lines_with(score, f"b1 | 1@E:3/0.5#a {beats_per_bar}.996@D:5/0.25")
    assert check_lines(snapshot(score), inside).status == OK
    for outside in (str(beats_per_bar + 1), f"{beats_per_bar + 1}.004"):
        outcome = check_lines(snapshot(score), lines_with(score, f"b1 | 1@E:3/0.5#a "
                                                                f"{outside}@D:5/0.25"))
        assert outcome.status == NOT_CLEAN
        assert f"from 1 to below {beats_per_bar + 1}" in section(outcome, "Rejected")[0]


def test_without_bar_lines_the_line_span_is_given() -> None:
    beats = tuple(replace(beat, bar=False) for beat in ODD_BEATS)
    score = song_score(NOTES, beats=beats)
    first = view(score).splitlines()[0]
    outcome = check_lines(snapshot(score), lines_with(score, first.replace("#a1", "#a1 7@G:2/1")))
    assert outcome.status == NOT_CLEAN
    expected = "beats1 covers (0.400-2.800 s, the next line starts at 2.800 s); 7 falls at 4.000 s"
    assert expected in section(outcome, "Rejected")[0]


# Fatal answers, and what is not fatal


def test_a_missing_bar_fails_but_an_emptied_one_is_an_edit() -> None:
    score = odd_score()
    missing = [text for text in view(score).splitlines() if not text.startswith("b3 ")]
    outcome = check_lines(snapshot(score), missing)
    assert outcome.status == FAILED and outcome.headline.startswith("CHECK FAILED")
    assert outcome.sections[0] == ("Fatal: 1 bars with notes are missing; keep every line, "
                                   "also unchanged ones", ["b3"])
    emptied = check_lines(snapshot(score), lines_with(score, "b3 | -"))
    assert emptied.status == OK and "removed 4" in emptied.summary


@pytest.mark.parametrize("lines, fatal", [
    (["", "   "], "5 bars with notes are missing"),
    (["b1 | ?", "b2 | ?", "b3 | ?"], "lines could not be read"),
    (["b1 to b9 | -"], "the rewrite would leave no notes"),
])
def test_malformed_answers_fail(lines: list[str], fatal: str) -> None:
    score = odd_score()
    if fatal == "lines could not be read":
        lines = lines_with(score, *lines)
    outcome = check_lines(snapshot(score), lines)
    assert outcome.status == FAILED and fatal in outcome.sections[0][0]


def test_a_note_moved_to_another_bar_must_leave_its_old_one() -> None:
    score = odd_score()
    copied = check_lines(snapshot(score), lines_with(score, "b4 | 1@E:3/1#d1 2@E:5/1#a1"))
    assert copied.status == NOT_CLEAN
    [rejected] = section(copied, "Rejected")
    assert "a note id appears twice: #a1; a moved note leaves its old bar" in rejected
    original_b1 = next(t for t in view(score).splitlines() if t.startswith("b1 "))
    moved = check_lines(snapshot(score), lines_with(
        score, original_b1.replace(" 1@E:5/1#a1", ""), "b4 | 1@E:3/1#d1 2@E:5/1#a1"))
    assert moved.status == OK and "changed 1" in moved.summary


def test_clashes_fail_and_player_requested_notes_are_reported() -> None:
    score = odd_score()
    clash = check_lines(snapshot(score), lines_with(score, "b4 | 1@E:3/1#d1 1@E:5/1"))
    assert clash.status == NOT_CLEAN
    assert section(clash, "Clashes") == [
        "v2-1 and d1 start together on one string at bar 4 beat 1; kept d1"]
    pinned = edit(score, {"op": "change", "note": "d1", "techniques": ["pop"]}).score
    undone = check_lines(snapshot(pinned), lines_with(pinned, "b4 | 1@E:3/1#d1"))
    assert undone.status == OK and undone.headline.endswith("published (see the notes above).")
    assert section(undone, "Player-requested")[0].startswith("d1 at bar 4 beat 1 stays")
    outcome = check_lines(snapshot(pinned), lines_with(pinned, "b4 | 1@E:3/1#d1", "b5 | -"))
    assert outcome.headline == "CHECK OK - every line reads back (see the notes above)."


def test_only_material_sustain_trims_are_advised() -> None:
    score = odd_score()
    long = check_lines(snapshot(score), lines_with(score, "b4 | 1@E:3/2#d1 1.5@E:5/0.5"))
    assert long.status == OK
    assert section(long, "Advisory") == ["d1 at bar 4 beat 1 loses 0.900 s at v2-1"]
    tiny = (*NOTES[:-2], NativeNote("d1", 5.8, 6.403, 0, 3), NativeNote("d2", 6.4, 6.6, 0, 5),
            NOTES[-1])
    small = odd_score(tiny)
    b4 = next(t for t in view(small).splitlines() if t.startswith("b4 "))
    outcome = check_lines(snapshot(small), lines_with(small, b4.replace("@E:5/", "@E:7/")))
    assert outcome.rewrite is not None and outcome.rewrite.trims
    assert outcome.status == OK and not section(outcome, "Advisory")


# The snapshot, the folder and the command


def test_the_snapshot_is_exact_and_names_no_paths(tmp_path: Path) -> None:
    score = edit(odd_score(), {"op": "change", "note": "d1", "techniques": ["pop"]}).score
    score = score.with_notes([replace(n, start=n.start + 1e-7, kept=True) if n.id == "a2" else n
                              for n in score.notes])
    precheck.write_snapshot(tmp_path, score, 3, "v4-")
    read = precheck.read_snapshot(tmp_path)
    assert (read.score, read.base_version, read.new_id_prefix, read.complete) == (
        score, 3, "v4-", True)
    text = (tmp_path / precheck.SNAPSHOT).read_text(encoding="utf-8")
    assert str(tmp_path) not in text and ":\\\\" not in text and "/" not in text


def test_the_folder_check_needs_its_snapshot_and_a_usable_report(tmp_path: Path) -> None:
    assert precheck.check(tmp_path).status == FAILED
    assert precheck.check(tmp_path).headline.startswith("CHECK UNAVAILABLE")
    score = odd_score()
    precheck.write_snapshot(tmp_path, score, 1, "v2-")
    assert precheck.check(tmp_path).headline.startswith("CHECK FAILED - score.txt cannot")
    (tmp_path / "score.txt").write_text("\n".join(lines_with(score, REPAIRED)) + "\n",
                                        encoding="utf-8")
    assert precheck.check(tmp_path).status == OK
    (tmp_path / "report.json").write_text("{not json", encoding="utf-8")
    broken = precheck.check(tmp_path)
    assert broken.status == FAILED and broken.headline.startswith(
        "CHECK FAILED - report.json is not usable. Score: OK")


def tree(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def run_command(folder: Path) -> subprocess.CompletedProcess[str]:
    """The command Astra is given, run as Astra would: isolated, in the job folder."""
    return subprocess.run([sys.executable, "-I", "-B", "-m", "bass_transcriber.review.precheck"],
                          cwd=folder, capture_output=True, text=True, encoding="utf-8",
                          timeout=120, check=False)


@pytest.fixture
def odd_project(tmp_path: Path) -> Path:
    audio = tmp_path / "take.flac"
    noise = np.random.default_rng(3).integers(-8000, 8000, 8000 * 12, dtype="int16")
    soundfile.write(audio, noise, 8000)
    folder = tmp_path / "music"
    write_basstab(folder / "Odd.basstab", NativeScore(EADG, NOTES, ODD_BEATS),
                  read_recording(audio), title="Odd", artist="Somebody",
                  source={"kind": "transcription", "fingering_profile": "combined"})
    return folder / "Odd.basstab"


@pytest.mark.parametrize("repair", [False, True], ids=["left as is", "repaired"])
def test_the_check_agrees_with_publishing_before_and_after_repair(
    odd_project: Path, repair: bool,
) -> None:
    session = open_session(odd_project)
    assert isinstance(session, NativeSession)
    before = tree(session.root.parent)
    seen: dict[str, Any] = {}

    def fake(folder: Path, instructions: str, progress: Any) -> dict[str, Any]:
        assert astra.check_command(sys.executable) in instructions
        assert "Recheck at most three times" in instructions
        score = folder / "score.txt"
        score.write_text("\n".join(
            lines_with(session.version_score(1), VANITY_118, "b4 | 1@E:3/1[S]#d1")) + "\n",
            encoding="utf-8")
        files = tree(folder)
        first = run_command(folder)
        assert first.returncode == NOT_CLEAN, first.stderr
        assert "b2 has 1 beat" in first.stdout and len(first.stdout) < 3000
        assert run_command(folder).stdout == first.stdout  # Repeatable,
        assert tree(folder) == files  # and nothing was written.
        seen["first"] = precheck.check(folder)
        if repair:
            score.write_text(score.read_text(encoding="utf-8").replace(VANITY_118, REPAIRED),
                             encoding="utf-8")
            again = run_command(folder)
            assert again.returncode == OK and again.stdout.startswith("CHECK OK"), again.stdout
            seen["last"] = precheck.check(folder)
        else:
            seen["last"] = seen["first"]
        return {"summary": "The one-beat bar"}

    result = whole_song.overhaul(session, 1, agent="astra", runner=fake)
    predicted = seen["last"].rewrite
    assert result["state"] == "done" and result["version"] == 2
    assert result["rejected_lines"] == list(predicted.rejected)
    assert bool(result["rejected_lines"]) is not repair
    assert result["changes"] == len(predicted.changes)
    assert encode_notes(session.version_score(2)) == encode_notes(predicted.score)
    assert seen["first"].rewrite.rejected[0].startswith(VANITY_118)
    # The song and its earlier files are untouched; the pass added a version and a job.
    after = tree(session.root.parent)
    assert {k: v for k, v in after.items() if k in before} == before
    job = next((session.root / "jobs").iterdir())
    assert json.loads((job / precheck.SNAPSHOT).read_text(encoding="utf-8"))["new_id_prefix"] \
        == "v2-"


def test_the_command_prints_help_and_refuses_extra_arguments(tmp_path: Path) -> None:
    assert precheck.main(["--help"]) == OK
    assert precheck.main(["a", "b"]) == FAILED


def test_the_checker_ships_inside_the_package() -> None:
    import importlib.util

    spec = importlib.util.find_spec("bass_transcriber.review.precheck")
    assert spec is not None and spec.origin is not None
    assert Path(spec.origin).parent == Path(whole_song.__file__).parent
