"""Comment-driven review sessions: score round trips, edits, versions and AI passes."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from bass_transcriber.review import agent
from bass_transcriber.review.__main__ import main as review_cli
from bass_transcriber.review.edits import Edit, apply_edits, parse_edits
from bass_transcriber.review.score import (
    read_song_score,
    validate_score,
    write_song_score,
)
from bass_transcriber.review.session import ReviewSession, session_dir_for
from bass_transcriber.review.tools import ReviewTools, bar_view
from bass_transcriber.tab import FingeringCandidate, FingeringEvent, optimize_fingering

AUDIO = b"unchanged audio bytes" * 50
STRINGS = (
    '<String id="1" tuning="43"/><String id="2" tuning="38"/>'
    '<String id="3" tuning="33"/><String id="4" tuning="28"/>'
)


def _bar(number: int, beats: str) -> str:
    return f'<Bar id="{number}">{beats}<Beats/></Bar>'


def _note(duration: int, *notes: tuple[int, int, bool]) -> str:
    inner = "".join(
        f'<Note fret="{fret}" string="{string}"{" tied=\"yes\"" if tied else ""}/>'
        for string, fret, tied in notes
    )
    return f'<Beat duration="{duration}" dyn="mf">{inner}</Beat>'


def _rest(duration: int) -> str:
    return f'<Beat duration="{duration}" dyn="mf"/>'


# Bar 1: A1 quarter, rest, a tied C#2 (8th + 8th), E2+A2 double stop (half).
# Bars 2-5: the same four-quarter-note riff each bar, bar 5 a tone higher.
RIFF = (
    _note(4, (4, 5, False)) + _note(4, (3, 4, False))
    + _note(4, (3, 7, False)) + _note(4, (2, 5, False))
)
RIFF_UP = (
    _note(4, (4, 7, False)) + _note(4, (3, 6, False))
    + _note(4, (3, 9, False)) + _note(4, (2, 7, False))
)
BARS = [
    _bar(1, _note(4, (3, 0, False)) + _rest(4) + _note(8, (3, 4, False))
         + _note(8, (3, 4, True)) + _note(4, (2, 2, False), (1, 2, False))),
    _bar(2, RIFF), _bar(3, RIFF), _bar(4, RIFF), _bar(5, RIFF_UP), _bar(6, _rest(1)),
]


PREAMBLE = '<Clef value="2"/><KeySign value="0"/>'


def make_song(path: Path, *, tempos: tuple[int, ...] = (120,) * 6, bars: list[str] = BARS,
              signature: str = '<time_sign numerator="4" duration="4"/>') -> Path:
    headers = "".join(
        f'<Bar id="{i}" jam_set="0" tempo="{tempo}">{signature if i == 1 else ""}</Bar>'
        for i, tempo in enumerate(tempos, start=1)
    )
    xml = (
        "<Score><info><name>Example - Bass</name></info>"
        f"<BarIndex>{headers}</BarIndex><Tracks><Track name=\"Bass\" mute=\"1\">"
        f"<Strings>{STRINGS}</Strings><Bars>"
        + "".join(bars).replace('<Bar id="1">', f'<Bar id="1">{PREAMBLE}', 1)
        + "</Bars></Track></Tracks><Backing_track1 mute=\"0\"><audio><name>song.mp3</name>"
        "<data_file>audio/abc.snd</data_file></audio></Backing_track1></Score>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("version.info", b"3.1\0", compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("audio/abc.snd", AUDIO, compress_type=zipfile.ZIP_STORED)
        archive.writestr("plg_set_list.dat", b"settings", compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("the_song.dat", xml.encode() + b"\0", compress_type=zipfile.ZIP_DEFLATED)
    return path


@pytest.fixture
def song(tmp_path: Path) -> Path:
    folder = tmp_path / "Example.4-string.combined"
    folder.mkdir()
    return make_song(folder / "Example.bass.song")


# Score model


def test_score_reads_ties_chords_and_rests(song: Path) -> None:
    score = read_song_score(song)
    first = [(n.pitch, n.start_slot, n.end_slot, n.string, n.fret) for n in score.notes[:4]]
    assert first == [(33, 0, 8, 3, 0), (37, 16, 24, 3, 4), (40, 24, 32, 2, 2), (45, 24, 32, 1, 2)]
    assert [n.id for n in score.notes[:3]] == ["n1", "n2", "n3"]
    assert score.tuning_name == "EADG" and score.total_slots == 6 * 32


def test_round_trip_keeps_notes_and_copies_other_entries_byte_for_byte(
    song: Path, tmp_path: Path,
) -> None:
    score = read_song_score(song)
    output = tmp_path / "copy.song"
    write_song_score(song, score, output)
    assert read_song_score(output).notes == score.notes
    with zipfile.ZipFile(song) as before, zipfile.ZipFile(output) as after:
        assert before.namelist() == after.namelist()
        for name in before.namelist():
            if name != "the_song.dat":
                assert before.read(name) == after.read(name)
        assert after.getinfo("audio/abc.snd").compress_type == zipfile.ZIP_STORED
    with pytest.raises(FileExistsError):
        write_song_score(song, score, output)


def test_seconds_follow_each_bars_tempo(tmp_path: Path) -> None:
    score = read_song_score(make_song(tmp_path / "t.song", tempos=(120, 60, 120, 120, 120, 120)))
    assert score.seconds_at(32) == pytest.approx(2.0)
    assert score.seconds_at(48) == pytest.approx(4.0)  # Half a 60 BPM bar.
    assert score.slot_at(4.0) == pytest.approx(48)
    assert score.position(0) == "bar 1 beat 1"
    assert score.position(45) == "bar 2 beat 2 +5/8"


@pytest.mark.parametrize(
    ("bars", "signature", "message"),
    [
        ([_bar(1, '<Beat duration="4" dotted="1"/>' + _rest(4) + _rest(2))], None, "plain"),
        ([_bar(1, _rest(2))], None, "complete"),
        ([_bar(1, _rest(1))], '<time_sign numerator="3" duration="4"/>', "4/4"),
    ],
)
def test_unsupported_notation_is_rejected(
    tmp_path: Path, bars: list[str], signature: str | None, message: str,
) -> None:
    kwargs: dict[str, Any] = {"tempos": (120,), "bars": bars}
    if signature:
        kwargs["signature"] = signature
    with pytest.raises(ValueError, match=message):
        read_song_score(make_song(tmp_path / "bad.song", **kwargs))


# Edits and re-fingering


def test_edits_apply_independently_and_report_each_change(song: Path) -> None:
    score = read_song_score(song)
    result = apply_edits(score, [
        Edit("delete", note="n1"),
        Edit("add", pitch=38, start_slot=4, end_slot=8),
        Edit("change", note="n2", string=4, fret=9),
        Edit("change", note="n2", string=4, fret=8),  # E string fret 8 is not C#2.
        Edit("delete", note="n999"),
    ], profile="balanced", new_id_prefix="v2-")
    applied = [o.applied for o in result.outcomes]
    assert applied == [True, True, True, False, False]
    assert "sounds C2" in result.outcomes[3].message
    kinds = {(c.kind, (c.after or c.before).id) for c in result.changes}  # type: ignore
    assert ("removed", "n1") in kinds and ("added", "v2-1") in kinds
    moved = next(n for n in result.score.notes if n.id == "n2")
    assert (moved.string, moved.fret, moved.pinned) == (4, 9, True)
    validate_score(result.score)


def test_a_new_attack_ends_the_note_sounding_through_it(song: Path) -> None:
    score = read_song_score(song)
    result = apply_edits(score, [Edit("add", pitch=40, start_slot=20, end_slot=24)],
                         profile="balanced", new_id_prefix="x")
    tied = next(n for n in result.score.notes if n.id == "n2")
    assert (tied.start_slot, tied.end_slot) == (16, 20)


def test_refingering_stays_near_the_edit_and_keeps_pinned_notes(song: Path) -> None:
    score = read_song_score(song)
    # Bar 4's A1 moves to the open A string and is pinned there.
    pinned = apply_edits(score, [Edit("change", note="n13", string=3, fret=0)],
                         profile="balanced", new_id_prefix="a").score
    far_before = [n for n in pinned.notes if n.start_slot < 96]
    result = apply_edits(pinned, [Edit("change", note="n17", pitch=36)],
                         profile="balanced", new_id_prefix="b")
    assert result.applied_count == 1
    assert [n for n in result.score.notes if n.start_slot < 96] == far_before
    kept = next(n for n in result.score.notes if n.id == "n13")
    assert (kept.string, kept.fret, kept.pinned) == (3, 0, True)


def test_fixed_placements_constrain_the_optimizer() -> None:
    events = [FingeringEvent(43, 0, 4), FingeringEvent(45, 4, 8), FingeringEvent(47, 8, 12)]
    fixed = {1: FingeringCandidate(2, 7)}
    path = optimize_fingering(events, "balanced", fixed=fixed)
    assert path[1] == FingeringCandidate(2, 7)
    with pytest.raises(ValueError, match="cannot play"):
        optimize_fingering(events, "balanced", fixed={0: FingeringCandidate(1, 5)})


def test_edit_parsing_rejects_unknown_fields() -> None:
    assert parse_edits([{"op": "delete", "note": "n1"}]) == [Edit("delete", note="n1")]
    with pytest.raises(ValueError, match="unknown fields"):
        parse_edits([{"op": "delete", "note": "n1", "velocity": 3}])


def test_edits_name_strings_by_letter(song: Path) -> None:
    letters = read_song_score(song).string_numbers
    assert letters == {"G": 1, "D": 2, "A": 3, "E": 4}
    edits = parse_edits([{"op": "change", "note": "n5", "string": "A", "fret": 0},
                         {"op": "change", "note": "n6", "string": 2, "fret": 0}], letters)
    assert [e.string for e in edits] == [3, 2]
    with pytest.raises(ValueError, match="G, D, A, E"):
        parse_edits([{"op": "change", "note": "n5", "string": "B", "fret": 0}], letters)


def test_own_placements_stay_put_in_later_rounds(song: Path) -> None:
    score = read_song_score(song)
    # Bar 4's A1 moves to the open A string on Claude's own initiative.
    first = apply_edits(score, [Edit("change", note="n13", string=3, fret=0, origin="own")],
                        profile="balanced", new_id_prefix="a").score
    moved = next(n for n in first.notes if n.id == "n13")
    assert (moved.string, moved.fret, moved.pinned, moved.kept) == (3, 0, False, True)
    # A later edit in bar 5 re-fingers its neighbours but leaves the kept note alone.
    result = apply_edits(first, [Edit("change", note="n17", pitch=36)],
                         profile="balanced", new_id_prefix="b")
    assert next(n for n in result.score.notes if n.id == "n13") == moved
    # An own edit may still move it explicitly.
    again = apply_edits(first, [Edit("change", note="n13", string=4, fret=5, origin="own")],
                        profile="balanced", new_id_prefix="c")
    assert again.applied_count == 1


def test_an_edit_can_keep_a_note_where_it_is(song: Path) -> None:
    score = read_song_score(song)
    n10 = next(n for n in score.notes if n.id == "n10")
    keep = Edit("change", note="n10", string=n10.string, fret=n10.fret, origin="own")
    result = apply_edits(score, [keep], profile="balanced", new_id_prefix="x")
    assert result.outcomes[0].applied and result.outcomes[0].message.startswith("kept C#2")
    assert result.changes == ()  # Keeping a note re-fingers nothing around it.
    assert next(n for n in result.score.notes if n.id == "n10").kept
    # A neighbouring edit then leaves it where it is.
    later = apply_edits(result.score, [Edit("change", note="n9", pitch=35)],
                        profile="balanced", new_id_prefix="y")
    assert next(n for n in later.score.notes if n.id == "n10") == replace(n10, kept=True)
    assert all(c.automatic for c in later.changes if (c.after or c.before).id != "n9")  # type: ignore
    # A change without a placement that alters nothing is still refused.
    same = apply_edits(score, [Edit("change", note="n10", pitch=n10.pitch)],
                       profile="balanced", new_id_prefix="z")
    assert "leaves the note as it was" in same.outcomes[0].message


def test_a_placement_moves_its_chord_partner_instead_of_being_undone(song: Path) -> None:
    score = read_song_score(song)
    # Bar 1 ends with E2 on D:2 and A2 on G:2 together. A2 moves to the D string.
    result = apply_edits(score, [Edit("change", note="n4", string=2, fret=7, origin="own")],
                         profile="balanced", new_id_prefix="x")
    assert result.outcomes[0].applied
    placed = next(n for n in result.score.notes if n.id == "n4")
    partner = next(n for n in result.score.notes if n.id == "n3")
    assert (placed.string, placed.fret) == (2, 7)
    assert partner.string != 2 and partner.pitch == 40
    assert any(c.automatic and (c.after or c.before).id == "n3"  # type: ignore[union-attr]
               for c in result.changes)


def test_a_placement_cannot_take_a_string_a_chord_partner_keeps(song: Path) -> None:
    score = read_song_score(song)
    result = apply_edits(score, [
        Edit("change", note="n3", string=2, fret=2, origin="own"),  # Keep E2 on D:2.
        Edit("change", note="n4", string=2, fret=7, origin="own"),  # A2 wants D:7 too.
    ], profile="balanced", new_id_prefix="x")
    assert [o.applied for o in result.outcomes] == [True, False]
    assert "starts at the same time on the same string" in result.outcomes[1].message
    assert next(n for n in result.score.notes if n.id == "n4").string == 1


def test_kept_placements_survive_saving_a_version(song: Path, tmp_path: Path) -> None:
    session = ReviewSession.open(song)
    edits = tmp_path / "edits.json"
    edits.write_text(json.dumps([{"op": "change", "note": "n13", "string": "A", "fret": 0,
                                  "origin": "own"}]), encoding="utf-8")
    assert agent.apply_manual_edits(session, 1, edits)["version"] == 2
    kept = next(n for n in session.version_score(2).notes if n.id == "n13")
    assert (kept.string, kept.fret, kept.pinned, kept.kept) == (3, 0, False, True)


# Tools


def test_bar_view_makes_repeated_bars_read_alike(song: Path) -> None:
    score = read_song_score(song)
    notes = tuple(
        replace(n, string=3, fret=0, pinned=True) if n.id == "n13" else n for n in score.notes
    )
    lines = bar_view(replace(score, notes=notes)).splitlines()
    assert lines[0] == "b1 0:00.0 | 1:A1@A:0/8 3:C#2@A:4/8 4:E2@D:2/8 4:A2@G:2/8 | n1 n2 n3 n4"
    music = [line.split(" | ")[1] for line in lines[1:5]]
    assert music[0] == music[1] == "1:A1@E:5/8 2:C#2@A:4/8 3:E2@A:7/8 4:G2@D:5/8"
    assert music[2].startswith("1:A1@A:0*/8")  # Pinned placements are marked.
    assert music[3].startswith("1:B1@E:7/8")  # The transposed repeat reads alike too.
    assert lines[1].endswith("| n5 n6 n7 n8")
    assert lines[5] == "b6 0:10.0 | -"


def test_check_edits_is_a_dry_run(song: Path) -> None:
    session = ReviewSession.open(song)
    tools = ReviewTools(session, 1)
    files = sorted(p.name for p in session.root.rglob("*"))
    report = tools.call("check_edits", {"edits": [{"op": "delete", "note": "n1", "pitch": None}]})
    assert report["applied"] == 1 and report["edits"][0].startswith("#1 ok: deleted A1")
    assert report["bars_after"][0].startswith("b1 0:00.0 | 3:C#2@A:4/8 4:E2@")
    assert report["bars_after"][0].endswith("| n2 n3 n4")
    assert sorted(p.name for p in session.root.rglob("*")) == files


def test_check_edits_reports_side_effects_compactly(song: Path) -> None:
    tools = ReviewTools(ReviewSession.open(song), 1)
    report = tools.call("check_edits", {"edits": [
        {"op": "change", "note": "n17", "pitch": 36, "origin": "own"},  # Bar 5: B1 to C2.
        {"op": "add", "pitch": 40, "start_slot": 20, "end_slot": 24, "origin": "own"},
        {"op": "change", "note": "n17", "string": 4, "fret": 9, "origin": "own"},
    ]})
    assert report["applied"] == 2 and report["rejected"] == 1
    assert report["edits"][2].startswith("#3 REJECTED: string 4 fret 9 sounds C#2")
    effects = report["side_effects"]
    assert "n2 C#2 bar 1 beat 3: length 8 -> 4 slots (a new attack ends it)" in effects
    assert any("re-fingered" in line for line in effects)
    assert not any(line.startswith("n17 ") for line in effects)  # Named by an edit.
    assert [line.split()[0] for line in report["bars_after"]][0] == "b1"
    assert all("@" in line for line in report["bars_after"])


def test_tools_accept_seconds_and_clock_times(song: Path) -> None:
    tools = ReviewTools(ReviewSession.open(song), 1)
    by_seconds = tools.call("notes_in_range", {"start_seconds": 2, "end_seconds": 3.5})
    by_clock = tools.call("notes_in_range", {"start_seconds": "0:02", "end_seconds": "0:03.5"})
    assert by_clock == by_seconds and by_seconds["notes"]
    # Seen in a real pass: the quotes ended up inside the string.
    quoted = tools.call("notes_in_range", {"start_seconds": '"0:02"', "end_seconds": 3.5})
    assert quoted == by_seconds
    with pytest.raises(ValueError, match="m:ss"):
        tools.call("notes_in_range", {"start_seconds": "two", "end_seconds": 3})


def test_tool_server_speaks_mcp_over_stdio(song: Path) -> None:
    session = ReviewSession.open(song)
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "notes_in_range", "arguments": {"start_seconds": 0, "end_seconds": 1}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
         "params": {"name": "find_similar", "arguments": {"note_ids": ["n1"]}}},
    ]
    completed = subprocess.run(
        [sys.executable, "-m", "bass_transcriber.review.tools", "--session", str(session.root),
         "--version", "1"],
        input="\n".join(json.dumps(r) for r in requests) + "\n",
        capture_output=True, text=True, timeout=60, check=True,
    )
    replies = [json.loads(line) for line in completed.stdout.splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3, 4]
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    assert {t["name"] for t in replies[1]["result"]["tools"]} == {
        "notes_in_range", "audio_evidence", "model_notes", "check_edits"}
    notes = json.loads(replies[2]["result"]["content"][0]["text"])["notes"]
    assert [n["id"] for n in notes] == ["n1"]
    assert replies[3]["result"]["isError"] is True  # The repeat finder was removed.


# Sessions, the command line and AI passes


def _cli(capsys: pytest.CaptureFixture[str], *arguments: str) -> dict[str, Any]:
    code = review_cli(list(arguments))
    output: dict[str, Any] = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert (code == 0) == output["ok"], output
    return output


def test_comments_and_manual_versions_never_touch_the_original(
    song: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    digest = hashlib.sha256(song.read_bytes()).hexdigest()
    assert _cli(capsys, "status", str(song))["status"] is None
    added = _cli(capsys, "comment", "add", str(song), "--version", "1", "--time", "2.5",
                 "--text", "too many notes here")
    comment = added["comment"]
    assert comment["position"] == "bar 2 beat 2"
    assert added["status"]["profile"] == "combined"  # From the run folder name.
    edits = tmp_path / "edits.json"
    edits.write_text(json.dumps([{"op": "delete", "note": "n1"}]))
    applied = _cli(capsys, "apply", str(song), "--version", "1", "--edits", str(edits))
    assert applied["result"]["version"] == 2
    version = applied["status"]["versions"][1]
    assert version["changes"][0]["kind"] == "removed"
    assert version["changes"][0]["before"]["lane"] == 1  # A string, zero = lowest.
    assert Path(version["song"]).name == "Example.bass.v2.song"
    assert read_song_score(Path(version["song"])).notes[0].pitch == 37
    # A version file finds the same session.
    assert session_dir_for(Path(version["song"])) == session_dir_for(song)
    _cli(capsys, "comment", "delete", str(song), comment["id"])
    assert _cli(capsys, "status", str(song))["status"]["comments"] == []
    assert hashlib.sha256(song.read_bytes()).hexdigest() == digest


def test_revise_writes_a_version_with_replies(song: Path) -> None:
    session = ReviewSession.open(song)
    comment = session.add_comment(1, 2.9, "the riff in bar two should start an octave up")
    seen: dict[str, Any] = {}

    def runner(folder: Path, prompt: str, tools: dict[str, Any], progress: Any) -> dict[str, Any]:
        seen.update(prompt=prompt, tools=tools)
        progress("Listening to the bass 0:01.0-0:03.0")
        return {
            "summary": "Raised the first riff note an octave",
            "replies": [{"comment": comment["id"], "status": "done", "reply": "Raised it."},
                        {"comment": "c-unknown", "status": "done", "reply": "ignored"}],
            "edits": [{"op": "change", "note": "n5", "pitch": 40, "string": None,
                       "comment": comment["id"], "reason": "octave"},
                      {"op": "delete", "note": "n404", "comment": comment["id"]}],
        }

    messages: list[str] = []
    result = agent.revise(session, 1, runner=runner, progress=messages.append)
    assert result["state"] == "done" and result["version"] == 2
    assert result["failed_edits"][0]["edit"] == 2
    assert "the riff in bar two" in seen["prompt"] and "n5" in seen["prompt"]
    # The whole song is in the prompt, through the last bar with notes.
    assert "b5 0:08.0 | 1:B1@E:7/8" in seen["prompt"]
    assert seen["tools"]["mcpServers"]["review"]["args"][-4:-2] == ["--version", "1"]
    assert "Listening to the bass 0:01.0-0:03.0" in messages
    status = session.status()
    assert status["comments"][0]["status"] == "addressed"
    assert status["versions"][1]["replies"] == [
        {"comment": comment["id"], "status": "done", "reply": "Raised it."}
    ]
    assert status["job"]["state"] == "done"
    assert next(n for n in session.version_score(2).notes if n.id == "n5").pitch == 40
    # The next pass on version 2 sees the earlier round.
    session.add_comment(2, 4.0, "good, now the same for bar three")
    prompt = agent.build_prompt(session, session.version_score(2), 2,
                                [c for c in session.comments() if c["status"] == "pending"])
    assert "Raised it." in prompt and "Version 2 (from version 1)" in prompt


def test_a_pass_without_changes_keeps_comments_pending(song: Path) -> None:
    session = ReviewSession.open(song)
    session.add_comment(1, 1.0, "something sounds off")

    def runner(*_: Any) -> dict[str, Any]:
        return {"summary": "", "edits": [], "replies": [
            {"comment": session.comments()[0]["id"], "status": "question",
             "reply": "Which note do you mean?"}]}

    result = agent.revise(session, 1, runner=runner)
    assert result["state"] == "no_changes" and result["replies"][0]["status"] == "question"
    assert session.comments()[0]["status"] == "pending"
    assert session.version_numbers() == [1]


def test_failed_pass_releases_the_lock(song: Path) -> None:
    session = ReviewSession.open(song)
    session.add_comment(1, 1.0, "fix it")

    def runner(*_: Any) -> dict[str, Any]:
        raise RuntimeError("Claude ended without an answer")

    with pytest.raises(RuntimeError):
        agent.revise(session, 1, runner=runner)
    job = session.job()
    assert job is not None and job["state"] == "failed"
    session.begin_job(1, [])  # Not blocked by the failed pass.


def test_claude_runs_with_only_the_review_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    stream = [
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "mcp__review__audio_evidence",
             "input": {"start_seconds": 61.5, "end_seconds": 70}},
            {"type": "tool_use", "name": "Unknown", "input": {}}]}},
        {"type": "result", "is_error": False,
         "structured_output": {"summary": "s", "replies": [], "edits": []}},
    ]

    class FakeProcess:
        def __init__(self, command: list[str], **_: Any) -> None:
            calls.append(command)
            self.stdin = io.StringIO()
            self.stdout = io.StringIO("".join(json.dumps(e) + "\n" for e in stream))

        def wait(self) -> int:
            return 0

        def poll(self) -> int:
            return 0

        def kill(self) -> None:
            pass

    monkeypatch.setattr(agent.subprocess, "Popen", FakeProcess)
    monkeypatch.setenv("BASS_REVIEW_CLAUDE", "claude-test")
    monkeypatch.delenv("BASS_REVIEW_MODEL", raising=False)
    monkeypatch.delenv("BASS_REVIEW_EFFORT", raising=False)
    messages: list[str] = []
    answer = agent.run_claude(tmp_path, "prompt", {"mcpServers": {}}, messages.append)
    assert answer == {"summary": "s", "replies": [], "edits": []}
    command = calls[0]
    assert command[:2] == ["claude-test", "-p"]
    assert command[command.index("--tools") + 1] == ""
    assert command[command.index("--allowedTools") + 1] == "mcp__review"
    assert "--strict-mcp-config" in command and "--json-schema" in command
    assert command[command.index("--effort") + 1] == "high"
    assert messages == ["Listening to the bass 1:01.5–1:10.0"]
    assert json.loads((tmp_path / "mcp.json").read_text()) == {"mcpServers": {}}
    monkeypatch.setenv("BASS_REVIEW_EFFORT", "default")
    agent.run_claude(tmp_path, "prompt", {"mcpServers": {}}, lambda message: None)
    assert "--effort" not in calls[1]


def test_audio_evidence_finds_attacks_and_their_pitch(song: Path) -> None:
    import numpy as np

    from bass_transcriber.review.evidence import SAMPLE_RATE, analyze

    score = read_song_score(song)
    time = np.arange(int(SAMPLE_RATE * 2.0)) / SAMPLE_RATE
    samples = np.zeros_like(time)
    for start, frequency in ((0.1, 55.0), (1.0, 82.41)):  # A1, then E2
        segment = (time >= start) & (time < start + 0.8)
        local = time[segment] - start
        tone = sum(np.sin(2 * np.pi * frequency * k * local) / k for k in range(1, 6))
        samples[segment] = tone * np.exp(-3 * local)
    result = analyze(samples.astype(np.float32), 0.0, score, [])
    found = [{p["midi"] for p in onset["pitches"]} for onset in result["onsets"]]
    assert any(33 in pitches for pitches in found)
    assert any(40 in pitches for pitches in found)


def test_sessions_need_a_supported_song(tmp_path: Path) -> None:
    song = make_song(tmp_path / "x.song", tempos=(120,), bars=[_bar(1, _rest(2))])
    with pytest.raises(ValueError):
        ReviewSession.open(song)
    assert not session_dir_for(song).exists()



# Requested changes and Claude's own fixes


@pytest.fixture(autouse=True)
def _private_guidance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "settings" / "review-guidance.md"
    monkeypatch.setenv("BASS_REVIEW_GUIDANCE", str(path))
    return path


def test_own_fixes_are_kept_this_round_but_not_pinned(song: Path) -> None:
    score = read_song_score(song)
    result = apply_edits(score, [
        Edit("change", note="n9", string=3, fret=0, origin="own"),  # Bar 3: open A.
        Edit("change", note="n5", string=3, fret=0, origin="requested"),  # Bar 2.
    ], profile="balanced", new_id_prefix="x")
    own = next(n for n in result.score.notes if n.id == "n9")
    requested = next(n for n in result.score.notes if n.id == "n5")
    assert (own.string, own.fret, own.pinned) == (3, 0, False)
    assert (requested.string, requested.fret, requested.pinned) == (3, 0, True)
    origins = {(c.after or c.before).id: c.origin for c in result.changes}  # type: ignore
    assert origins["n9"] == "own" and origins["n5"] == "requested"


def test_automatic_consequences_take_the_nearest_edits_origin(song: Path) -> None:
    score = read_song_score(song)
    # An own fix in bar 5 re-fingers its neighbours; they count as own changes.
    result = apply_edits(score, [Edit("change", note="n17", pitch=36, origin="own")],
                         profile="balanced", new_id_prefix="x")
    assert result.changes and all(change.origin == "own" for change in result.changes)


def test_own_fixes_cannot_change_what_the_player_asked_for(song: Path) -> None:
    score = read_song_score(song)
    pinned = apply_edits(score, [Edit("change", note="n5", string=3, fret=0)],
                         profile="balanced", new_id_prefix="a").score
    result = apply_edits(pinned, [
        Edit("change", note="n5", string=4, fret=5, origin="own"),
        Edit("delete", note="n5", origin="own"),
    ], profile="balanced", new_id_prefix="b")
    assert [o.applied for o in result.outcomes] == [False, False]
    assert "player's request" in result.outcomes[0].message
    assert parse_edits([{"op": "delete", "note": "n1", "origin": "own"}])[0].origin == "own"
    with pytest.raises(ValueError, match="origin"):
        parse_edits([{"op": "delete", "note": "n1", "origin": "maybe"}])


def test_revise_records_own_fixes_and_the_guidance_used(
    song: Path, _private_guidance: Path,
) -> None:
    from bass_transcriber.review.guidance import save_guidance

    save_guidance("Prefer positions 5-9.\nLeave the slap section alone.")
    session = ReviewSession.open(song)
    comment = session.add_comment(1, 2.9, "drop the first note of bar two")
    seen: dict[str, str] = {}

    def runner(folder: Path, prompt: str, *_: Any) -> dict[str, Any]:
        seen["prompt"] = prompt
        return {
            "summary": "Removed a note and evened out bar 4",
            "replies": [{"comment": comment["id"], "status": "done", "reply": "Removed it."}],
            "edits": [
                {"op": "delete", "note": "n5", "origin": "requested", "comment": comment["id"],
                 "reason": "asked"},
                {"op": "change", "note": "n13", "string": 3, "fret": 0, "origin": "own",
                 "comment": None, "reason": "same riff, same place"},
            ],
            "own_fixes": [{"where": "bar 4 (0:06)", "what": "Open A like bar 3."}],
        }

    result = agent.revise(session, 1, runner=runner)
    assert "> Prefer positions 5-9." in seen["prompt"]
    assert "> Leave the slap section alone." in seen["prompt"]
    assert result["own_fixes"] == [{"where": "bar 4 (0:06)", "what": "Open A like bar 3."}]
    assert result["own_changes"] >= 1
    record = session.version(2)
    assert record["guidance"].startswith("Prefer positions 5-9.")
    version = session.status()["versions"][1]
    assert version["own_fixes"][0]["where"] == "bar 4 (0:06)"
    kinds = {(c["kind"], c["origin"]) for c in version["changes"]}
    assert ("removed", "requested") in kinds and ("refingered", "own") in kinds
    # The next round knows what was fixed without being asked.
    session.add_comment(2, 4.0, "bar three too")
    later = agent.build_prompt(session, session.version_score(2), 2,
                               [c for c in session.comments() if c["status"] == "pending"])
    assert "Fixed on your own, bar 4 (0:06): Open A like bar 3." in later


def test_guidance_defaults_and_can_be_changed_from_the_command_line(
    capsys: pytest.CaptureFixture[str], _private_guidance: Path,
) -> None:
    shown = _cli(capsys, "guidance", "show")
    assert shown["is_default"] and shown["guidance"] == shown["default"]
    assert "fix things on your own" in shown["default"]
    changed = _cli(capsys, "guidance", "set", "--text=Be aggressive about ghost notes.")
    assert changed["guidance"] == "Be aggressive about ghost notes." and not changed["is_default"]
    assert _private_guidance.read_text(encoding="utf-8").strip() == changed["guidance"]
    assert _cli(capsys, "guidance", "reset")["is_default"]
    assert not _private_guidance.exists()
    code = review_cli(["guidance", "set", "--text=" + "x" * 5000])
    assert code == 1 and "under 4000" in capsys.readouterr().out


def test_overhaul_trial(song: Path) -> None:
    from bass_transcriber.review.overhaul import prepare, publish

    original = song.read_bytes()
    video = song.with_suffix(".mp4")
    video.touch()
    session = ReviewSession.open(song)
    session.add_comment(1, 0.1, "check opening")
    folder = prepare(song, video, "Check the cover")
    prompt = (folder / "prompt.txt").read_text(encoding="utf-8")
    assert str(video.resolve()) in prompt and "Check the cover" in prompt
    assert (folder / "mix.mp3").read_bytes() == AUDIO
    assert publish(folder) is None
    score = folder / "score.txt"
    draft = score.read_text(encoding="utf-8")
    score.write_text(draft.replace("0:A0/8", "0:E5/4 4:A2/4"), encoding="utf-8")
    assert publish(folder) == session.version_song(2)
    assert session.version(2)["parent"] == 1
    assert all(c["origin"] == "own" for c in session.version(2)["changes"])
    assert session.comments()[0]["status"] == "pending"
    updated = read_song_score(session.version_song(2))
    assert [(n.string, n.fret) for n in updated.notes[:2]] == [(4, 5), (3, 2)]
    assert song.read_bytes() == original
    with zipfile.ZipFile(session.version_song(2)) as archive:
        assert archive.read("audio/abc.snd") == AUDIO


def test_overhaul_invalid_draft(song: Path) -> None:
    from bass_transcriber.review.overhaul import prepare, publish

    folder = prepare(song, None, "")
    score = folder / "score.txt"
    draft = score.read_text(encoding="utf-8")
    for bad in (draft.splitlines()[0], draft.replace("0:A0/8", "0:A0/8 4:A2/4")):
        score.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            publish(folder)
    assert ReviewSession.open(song).version_numbers() == [1]
