"""Native .basstab projects: the shared format contract, draft timing and safe writing."""

import base64
import bisect
import copy
import json
import shutil
import subprocess
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile

import bass_transcriber.pipeline as pipeline
from bass_transcriber.cli import main
from bass_transcriber.export.basstab import (
    export_draft,
    prepare_recording,
    read_basstab,
    read_recording,
    write_basstab,
)
from bass_transcriber.export.fingering_json import read_fingering_json, write_fingering_json
from bass_transcriber.models import BassNote, RhythmGrid
from bass_transcriber.native_score import (
    NativeBeat,
    NativeNote,
    NativeScore,
    check_new_notes,
    score_from_draft,
    score_payload,
)
from bass_transcriber.tab import (
    BEADG_STRINGS,
    EADG_STRINGS,
    FingeringTimeline,
    ResolvedTabNote,
    build_fingering_timeline,
)
from bass_transcriber.tab.clock import BeatClock, slot_clock

CONTRACT = json.loads(
    (Path(__file__).parent / "fixtures/basstab_contract.json").read_text(encoding="utf-8")
)
FLAC = base64.b64decode(CONTRACT["flac_base64"])
EADG = (28, 33, 38, 43)


def _archive(path: Path, documents: dict[str, Any], audio: bytes = FLAC) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(documents["manifest"]))
        archive.writestr("score.json", json.dumps(documents["score"]))
        archive.writestr("audio/original.flac", audio)
    return path


def _documents(case: dict[str, Any]) -> dict[str, Any]:
    """The contract's base project with one case's changes."""
    documents = {
        "manifest": {**copy.deepcopy(CONTRACT["manifest"]), **case.get("manifest", {})},
        "score": copy.deepcopy(case.get("score", CONTRACT["score"])),
    }
    for path, value in case.get("set", []):
        target: Any = documents
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return documents


@pytest.mark.parametrize("case", CONTRACT["valid"], ids=lambda case: case["name"])
def test_contract_projects_are_read(tmp_path: Path, case: dict[str, Any]) -> None:
    project = read_basstab(_archive(tmp_path / "song.basstab", _documents(case)))

    expected = case["expected"]
    assert score_payload(project.score) == {"beats": expected["beats"], "notes": expected["notes"]}
    assert list(project.score.tuning) == expected["tuning"]
    assert project.duration == 2.0


@pytest.mark.parametrize("case", CONTRACT["invalid"], ids=lambda case: case["name"])
def test_contract_violations_are_refused(tmp_path: Path, case: dict[str, Any]) -> None:
    path = _archive(tmp_path / "song.basstab", _documents(case))
    with pytest.raises(ValueError) as error:
        read_basstab(path)
    assert case["about"] in str(error.value)


def test_damaged_archives_are_refused(tmp_path: Path) -> None:
    good = _archive(tmp_path / "good.basstab", _documents({}))
    cut = tmp_path / "cut.basstab"
    cut.write_bytes(good.read_bytes()[:-40])
    text = tmp_path / "text.basstab"
    text.write_text("not a project")
    flipped = tmp_path / "flipped.basstab"
    data = bytearray(good.read_bytes())
    data[data.index(b'"notes"') + 2] ^= 1
    flipped.write_bytes(data)
    for path in (cut, text, flipped):
        with pytest.raises(ValueError, match="damaged"):
            read_basstab(path)

    missing = tmp_path / "missing.basstab"
    with zipfile.ZipFile(missing, "w") as archive:
        archive.writestr("manifest.json", json.dumps(CONTRACT["manifest"]))
    with pytest.raises(ValueError, match="audio/original.flac is missing"):
        read_basstab(missing)

    with zipfile.ZipFile(good, "a") as archive, pytest.warns(UserWarning, match="Duplicate"):
        archive.writestr("score.json", "{}")
    with pytest.raises(ValueError, match="more than once"):
        read_basstab(good)


@pytest.mark.parametrize("score", ["{", "[]", '{"beats": [], "notes": [{"id": "a", "time": NaN}]}',
                                   "[" * 200_000, "\ud800"],
                         ids=["cut off", "not an object", "NaN", "deeply nested", "not UTF-8"])
def test_malformed_scores_are_refused(tmp_path: Path, score: str) -> None:
    path = tmp_path / "song.basstab"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(CONTRACT["manifest"]))
        archive.writestr("score.json", score.encode("utf-8", "surrogatepass"))
        archive.writestr("audio/original.flac", FLAC)
    with pytest.raises(ValueError, match=r"score\.json|time"):
        read_basstab(path)


def test_oversized_entries_are_refused_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _archive(tmp_path / "song.basstab", _documents({}))
    monkeypatch.setattr("bass_transcriber.export.basstab.SCORE_LIMIT", 100)
    with pytest.raises(ValueError, match="score.json is too large"):
        read_basstab(path)


# Draft timing


def _human_grid(
    *, lead_in: float = 1.5, bars: int = 6, onset_delay: float = 0.0, seed: int = 3,
) -> RhythmGrid:
    """4/4 near 93.7 BPM whose beats are unevenly spaced inside every bar."""
    jitter = np.random.default_rng(seed).uniform(-0.03, 0.03, bars * 4 + 1)
    beats = [lead_in + i * 60 / 93.7 + (jitter[i] if i else 0.0) for i in range(bars * 4 + 1)]
    pickup = [time for time in (lead_in - 0.64, lead_in - 1.28) if time > 0]
    return RhythmGrid(
        detector="test", bpm=93.7, beats_per_bar=4, first_downbeat_seconds=beats[0],
        beat_times_seconds=tuple(sorted([*pickup, *beats])), onset_delay_seconds=onset_delay,
        downbeat_times_seconds=tuple(beats[::4]),
    )


def _draft(
    path: Path, grid: RhythmGrid, notes: list[ResolvedTabNote],
    strings: tuple[tuple[int, int], ...] = BEADG_STRINGS,
) -> Path:
    write_fingering_json(
        path, FingeringTimeline(tuple(notes), ()), source=path.with_suffix(".flac"),
        title="Draft title", profile="combined", strings=strings, rhythm=grid,
    )
    return path


def _score(grid: RhythmGrid, notes: list[ResolvedTabNote], path: Path,
           strings: tuple[tuple[int, int], ...] = BEADG_STRINGS) -> NativeScore:
    return score_from_draft(read_fingering_json(_draft(path, grid, notes, strings)))


def _between_beats(beats: list[float], position: float) -> float:
    """Expected time, worked out separately from the clock: ``position`` in beats."""
    if position >= len(beats) - 1:
        return beats[-1] + (position - len(beats) + 1) * (beats[-1] - beats[-2])
    return float(np.interp(position, range(len(beats)), beats))


@pytest.mark.parametrize("strings", [EADG_STRINGS, BEADG_STRINGS], ids=["EADG", "BEADG"])
def test_notes_follow_every_detected_beat(
    tmp_path: Path, strings: tuple[tuple[int, int], ...],
) -> None:
    grid = _human_grid()
    beats = [time for time in grid.beat_times_seconds if time >= grid.downbeat_times_seconds[0]]
    # Slot 32 is the first downbeat: one lead-in bar comes before it.
    lowest, highest = strings[-1], strings[0]
    slots = [(32, 33), (33, 47), (47, 90), (90, 210), (223, 224), (224, 240)]
    notes = [ResolvedTabNote(lowest[1] + 5, start, end, lowest[0], 5) for start, end in slots]
    notes.append(ResolvedTabNote(highest[1], 224, 230, highest[0], 0))
    score = _score(grid, notes, tmp_path / "a.json", strings)

    for note, (start, end) in zip(score.notes, [*slots, (224, 230)], strict=True):
        assert note.time == pytest.approx(_between_beats(beats, start / 8 - 4), abs=1e-9)
        assert note.end == pytest.approx(_between_beats(beats, end / 8 - 4), abs=1e-9)
    # The low string is lane 0 and the G string the last lane, at their own pitches.
    assert [note.string for note in score.notes[-2:]] == [0, len(strings) - 1]
    assert score.tuning == tuple(pitch for _, pitch in reversed(strings))
    # The last note starts exactly on the last beat; the sustain crosses bars.
    assert score.notes[-1].time == pytest.approx(beats[-1], abs=1e-12)
    # Beat lines: the detected ones from the first downbeat, without the lead-in.
    assert [beat.time for beat in score.beats] == pytest.approx(beats)
    assert [i for i, beat in enumerate(score.beats) if beat.bar] == list(range(0, 25, 4))


@pytest.mark.parametrize("lead_in", [0.0, 0.03, 0.06, 0.7, 2.9, 9.4])
def test_slots_and_seconds_are_exact_inverses(lead_in: float) -> None:
    clock = slot_clock(_human_grid(lead_in=lead_in))
    assert isinstance(clock, BeatClock)
    slots = range(len(clock.beats) * 8 + 40)
    times = [clock.detected_seconds_at(slot) for slot in slots]
    assert times[0] == 0.0 and all(b > a for a, b in zip(times, times[1:], strict=False))
    assert [clock.slot_at(time) for time in times] == list(slots)


@pytest.mark.parametrize("lead_in", [0.7, 2.9])
def test_pickup_notes_stay_before_the_first_downbeat(tmp_path: Path, lead_in: float) -> None:
    grid = _human_grid(lead_in=lead_in)
    first = slot_clock(grid).slot_at(lead_in)
    score = _score(grid, [ResolvedTabNote(28, first - 4, first, 4, 0),
                          ResolvedTabNote(28, first, first + 8, 4, 0)], tmp_path / "a.json")
    pickup, downbeat = score.notes
    assert pickup.time == pytest.approx(lead_in * (1 - 4 / first))
    assert pickup.end == downbeat.time == pytest.approx(lead_in)
    assert score.beats[0] == NativeBeat(pytest.approx(lead_in), True)


def test_a_first_downbeat_within_50_ms_counts_as_the_start(tmp_path: Path) -> None:
    score = _score(_human_grid(lead_in=0.03), [ResolvedTabNote(28, 0, 8, 4, 0)],
                   tmp_path / "a.json")
    assert score.notes[0].time == 0.0
    assert score.beats[0] == NativeBeat(0.0, True)


def test_missing_beats_and_downbeats_keep_the_bars(tmp_path: Path) -> None:
    full = _human_grid()
    downbeats = full.downbeat_times_seconds
    lost_beat = full.beat_times_seconds[bisect.bisect(full.beat_times_seconds, downbeats[1]) + 1]
    grid = replace(
        full, downbeat_times_seconds=(*downbeats[:3], *downbeats[4:]),
        beat_times_seconds=tuple(t for t in full.beat_times_seconds if t != lost_beat),
    )
    score = _score(grid, [ResolvedTabNote(28, 2 * 32 + 16, 2 * 32 + 20, 4, 0),
                          ResolvedTabNote(28, 5 * 32, 5 * 32 + 8, 4, 0)], tmp_path / "a.json")
    # The bar with the lost beat is divided evenly; the bar after the gap is in place.
    assert score.notes[0].time == pytest.approx((downbeats[1] + downbeats[2]) / 2)
    assert score.notes[1].time == pytest.approx(downbeats[4])
    assert sum(beat.bar for beat in score.beats) == len(downbeats)


def test_the_onset_correction_is_applied_once(tmp_path: Path) -> None:
    played = _human_grid().downbeat_times_seconds[2]
    late = [BassNote(33, played + 0.09, played + 0.6, "electric_bass")]
    grid = _human_grid(onset_delay=0.09)
    timeline = build_fingering_timeline(late, grid, "combined")
    score = _score(grid, list(timeline.notes), tmp_path / "a.json")
    assert score.notes[0].time == pytest.approx(played)


def test_constant_tempo_drafts_keep_their_origin_and_detected_beats(tmp_path: Path) -> None:
    period = 60 / 117.454
    beats = (0.37, 0.88, 1.39, 1.9, 2.41)
    note = ResolvedTabNote(28, 13, 29, 4, 0)
    unknown_meter = RhythmGrid("librosa", 117.454, None, None, beats, 0.0)
    score = _score(unknown_meter, [note], tmp_path / "a.json")
    assert score.notes[0].time == pytest.approx(13 * period / 8)
    assert score.notes[0].end == pytest.approx(29 * period / 8)
    assert score.beats == tuple(NativeBeat(time, False) for time in beats)

    # Only detected downbeats are marked, and 3/4 is never rewritten as 4/4.
    waltz = replace(unknown_meter, detector="beat_this", beats_per_bar=3,
                    downbeat_times_seconds=(0.37, 1.9))
    marked = [beat.bar for beat in _score(waltz, [note], tmp_path / "b.json").beats]
    assert marked == [True, False, False, True, False]
    # Older drafts kept only the first downbeat.
    older = replace(unknown_meter, beats_per_bar=4, first_downbeat_seconds=0.88)
    marked = [beat.bar for beat in _score(older, [note], tmp_path / "c.json").beats]
    assert marked == [False, True, False, False, False]


# Writing


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    path = tmp_path / "source" / "take.flac"
    path.parent.mkdir()
    noise = np.random.default_rng(1).integers(-9000, 9000, (44100 * 12, 2), dtype="int16")
    with soundfile.SoundFile(path, "w", 44100, 2, "PCM_16", format="FLAC") as audio:
        audio.title, audio.artist = "Tagged title", "Tagged artist"
        audio.write(noise)
    return path


def _notes(*notes: NativeNote) -> NativeScore:
    return NativeScore(EADG, notes, ())


def test_export_writes_one_portable_file(tmp_path: Path, recording: Path) -> None:
    draft = _draft(tmp_path / "song.bass.fingering.json", _human_grid(),
                   [ResolvedTabNote(28, 32, 64, 4, 0), ResolvedTabNote(45, 64, 72, 1, 2)])
    before = draft.read_bytes()
    result = export_draft(draft, recording, tmp_path / "out" / "Song.basstab")

    project = read_basstab(result.output)
    assert [path.name for path in result.output.parent.iterdir()] == ["Song.basstab"]
    assert (project.title, project.artist, project.album) == ("Tagged title", "Tagged artist", "")
    assert project.duration == 12.0
    assert project.source["fingering_profile"] == "combined"
    assert project.source["timing"] == "detected-beats"
    assert result.warnings == () and draft.read_bytes() == before
    with zipfile.ZipFile(result.output) as archive:
        assert archive.read(project.audio_entry) == recording.read_bytes()
        assert archive.getinfo(project.audio_entry).compress_type == zipfile.ZIP_STORED
        text = archive.read("manifest.json") + archive.read("score.json")
    assert str(tmp_path).encode() not in text and tmp_path.name.encode() not in text
    second = export_draft(draft, recording, tmp_path / "out" / "Again.basstab", title="Mine")
    assert second.project.title == "Mine"
    assert second.project.project_id != project.project_id


def test_export_refuses_to_replace_a_file(tmp_path: Path, recording: Path) -> None:
    output = tmp_path / "Song.basstab"
    output.write_bytes(b"precious")
    score = _notes(NativeNote("n1", 0, 1, 0, 3))
    with pytest.raises(FileExistsError):
        write_basstab(output, score, read_recording(recording), title="x",
                      source={"kind": "synthetic"})
    assert output.read_bytes() == b"precious"


def test_a_failed_export_leaves_nothing_behind(
    tmp_path: Path, recording: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    score, take = _notes(NativeNote("n1", 0, 1, 0, 3)), read_recording(recording)
    folder = tmp_path / "out"
    monkeypatch.setattr("bass_transcriber.export.basstab._publish", _fail)
    with pytest.raises(OSError, match="disk"):
        write_basstab(folder / "a.basstab", score, take, title="x", source={"kind": "synthetic"})
    with pytest.raises(ValueError, match="title"):
        write_basstab(folder / "b.basstab", score, take, title="", source={"kind": "synthetic"})
    with pytest.raises(ValueError, match="must end in"):
        write_basstab(folder / "c.zip", score, take, title="x", source={"kind": "synthetic"})
    assert list(folder.iterdir()) == []


def _fail(*_: object) -> None:
    raise OSError("the disk is full")


def test_notes_after_the_recording_are_kept_and_reported(tmp_path: Path, recording: Path) -> None:
    score = _notes(NativeNote("n1", 11, 12.2, 0, 3), NativeNote("n2", 13, 14, 0, 3))
    result = write_basstab(tmp_path / "a.basstab", score, read_recording(recording), title="x",
                           source={"kind": "synthetic"})
    assert len(result.project.score.notes) == 2
    assert len(result.warnings) == 1 and "1 notes continue past" in result.warnings[0]


@pytest.mark.parametrize(("notes", "message"), [
    ([NativeNote("a", 1, 1, 0, 3)], "positive duration"),
    ([NativeNote("a", 1, 2, 0, 25)], "above fret 24"),
    ([NativeNote("a", 1, 2, 0, 3, ("slap", "pop"))], "both slapped and popped"),
    ([NativeNote("a", 1, 2, 0, 3, (), 5, 7)], "one kind of slide"),
    ([NativeNote("a", 1, 2, 0, 3, (), 3)], "fret it starts on"),
    ([NativeNote("b", 1.5, 2, 0, 3), NativeNote("a", 1, 1.6, 0, 3)], "overlaps note a"),
])
def test_new_notes_follow_stricter_rules(notes: list[NativeNote], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_new_notes(notes)


def test_new_chords_slides_to_open_strings_and_touching_notes_are_fine() -> None:
    check_new_notes([
        NativeNote("a", 1, 2, 0, 3, ("slap",)), NativeNote("b", 1, 3, 2, 5, ("pop", "ghost")),
        NativeNote("c", 2, 3, 0, 3, (), 0),
    ])


def test_recordings_must_be_complete_flac_files(tmp_path: Path, recording: Path) -> None:
    cut = tmp_path / "cut.flac"
    cut.write_bytes(recording.read_bytes()[:-50_000])
    with pytest.raises(ValueError, match="incomplete|cannot be decoded"):
        read_recording(cut)
    wav = tmp_path / "take.wav"
    soundfile.write(wav, np.zeros(100), 8000)
    with pytest.raises(ValueError, match="must be a FLAC"):
        read_recording(wav)
    with pytest.raises(ValueError, match="does not exist"):
        read_recording(tmp_path / "gone.flac")


def test_basstab_command(
    tmp_path: Path, recording: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    draft = _draft(tmp_path / "song.bass.fingering.json", _human_grid(),
                   [ResolvedTabNote(28, 32, 64, 4, 0)])
    command = ["export", "basstab", str(draft), "--audio", str(recording)]
    assert main([*command, "--artist", "Someone"]) == 0
    assert "Wrote 1 notes and 25 beats (detected-beats)" in capsys.readouterr().out
    assert read_basstab(tmp_path / "song.basstab").artist == "Someone"
    with pytest.raises(SystemExit):
        main(command)
    assert "already exists" in capsys.readouterr().err


# Straight from the pipeline

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs FFmpeg")
CLICK_SECONDS = 1.25


def _clicks(path: Path, *options: str) -> Path:
    """A real encoded file with silence, then a click at a known time."""
    samples = np.zeros((44100 * 5, 2), dtype="float32")
    start = round(CLICK_SECONDS * 44100)
    fade = np.exp(-np.arange(4000) / 600)
    samples[start:start + 4000] = (0.8 * fade * np.sin(np.arange(4000) * 0.2))[:, None]
    wav = path.with_name("clicks.source.wav")
    soundfile.write(wav, samples, 44100, subtype="PCM_24")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(wav), "-metadata",
                    "title=Clicks", "-metadata", "date=1990-05-01", *options, str(path)],
                   check=True)
    wav.unlink()
    return path


def _first_attack(path: Path) -> float:
    samples, rate = soundfile.read(path, always_2d=True)
    return float(np.argmax(np.abs(samples).max(axis=1) > 0.05)) / rate


@needs_ffmpeg
@pytest.mark.parametrize(("name", "options"), [
    ("a.flac", ()), ("a.wav", ("-c:a", "pcm_s16le")), ("a.mp3", ("-b:a", "192k")),
    ("a.ogg", ("-c:a", "libvorbis")), ("a.m4a", ("-c:a", "aac")),
])
def test_every_input_format_keeps_its_analysed_timing(
    tmp_path: Path, name: str, options: tuple[str, ...],
) -> None:
    source = _clicks(tmp_path / name, *options)
    analysed = tmp_path / "analysed.wav"
    pipeline._convert_to_wav("ffmpeg", source, analysed)
    recording = prepare_recording(source, tmp_path)

    assert (recording.path == source) == (name == "a.flac")
    details, reference = soundfile.info(recording.path), soundfile.info(analysed)
    assert (details.samplerate, details.channels) == (44100, 2)
    assert details.frames == reference.frames  # Same encoder delay and padding.
    assert _first_attack(recording.path) == pytest.approx(_first_attack(analysed), abs=0.0005)
    if name.endswith((".flac", ".mp3", ".m4a")):
        assert (recording.title, recording.year) == ("Clicks", 1990)


@needs_ffmpeg
def test_process_song_writes_a_native_project_without_gp5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _clicks(tmp_path / "song.mp3", "-b:a", "192k")
    grid = replace(_human_grid(lead_in=0.6, bars=2), onset_delay_seconds=0.02)
    played = grid.downbeat_times_seconds[1]
    notes = [BassNote(33, played + 0.02, played + 0.5, "electric_bass")]
    monkeypatch.setattr(pipeline, "transcribe_bass", lambda *a, **k: notes)
    monkeypatch.setattr(pipeline, "detect_rhythm", lambda *a, **k: grid)
    monkeypatch.setattr(pipeline, "write_gp5", lambda *a, **k: pytest.fail("GP5 is not needed"))

    result = pipeline.process_song(source, tmp_path / "out", generate_gp5=False,
                                   generate_basstab=True, five_string=False)

    assert result.basstab == tmp_path / "out" / "song.basstab" and result.warnings == ()
    project = read_basstab(result.basstab)
    assert (project.title, project.year) == ("Clicks", 1990)
    assert project.score.tuning == EADG
    assert project.score.notes[0].time == pytest.approx(played, abs=1e-6)
    assert project.score.notes[0].techniques == ()
    assert result.fingering_draft.is_file() and result.raw_notes.is_file()
    log = json.loads(result.debug_log.read_text(encoding="utf-8"))
    assert log["result"]["basstab"] == str(result.basstab.resolve())
    # A second run must not replace it, and must say so before any long work.
    monkeypatch.setattr(pipeline, "transcribe_bass", lambda *a, **k: pytest.fail("too late"))
    with pytest.raises(FileExistsError):
        pipeline.process_song(source, tmp_path / "out", generate_gp5=False, generate_basstab=True)


@needs_ffmpeg
def test_generate_command_uses_a_fresh_run_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    source = _clicks(tmp_path / "song.wav")
    monkeypatch.setattr(pipeline, "separate_bass_audio", lambda wav, stem, **k: (
        shutil.copy(wav, stem), {"model": "test"})[1])
    monkeypatch.setattr(pipeline, "transcribe_bass",
                        lambda *a, **k: [BassNote(33, 1.0, 1.4, "electric_bass")])
    monkeypatch.setattr(pipeline, "detect_rhythm", lambda *a, **k: _human_grid(lead_in=0.6, bars=2))
    command = ["generate", str(source), "--output-root", str(tmp_path / "runs"), "--strings", "4"]
    assert main(command) == 0 and main(command) == 0
    folders = sorted(path.name for path in (tmp_path / "runs").iterdir())
    assert folders == ["song.4-string.balanced", "song.4-string.balanced.2"]
    written = {path.name for path in (tmp_path / "runs" / folders[0]).iterdir()}
    assert "song.basstab" in written
    assert not [name for name in written if name.endswith((".song", ".gp5"))]
    assert "Wrote 1 notes" in capsys.readouterr().out


@needs_ffmpeg
def test_an_edited_draft_becomes_a_new_project_each_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _clicks(tmp_path / "song.mp3", "-b:a", "192k")
    monkeypatch.setattr(pipeline, "transcribe_bass",
                        lambda *a, **k: [BassNote(33, 1.0, 1.4, "electric_bass")])
    monkeypatch.setattr(pipeline, "detect_rhythm", lambda *a, **k: _human_grid(lead_in=0.6, bars=2))
    result = pipeline.process_song(source, tmp_path / "out", generate_gp5=False)
    first = pipeline.export_basstab_from_fingering_draft(result)
    draft = json.loads(result.fingering_draft.read_text(encoding="utf-8"))
    note = draft["notes"][0]
    note["string"], note["fret"] = (4, 5) if note["string"] == 3 else (3, 0)
    result.fingering_draft.write_text(json.dumps(draft), encoding="utf-8")
    second = pipeline.export_basstab_from_fingering_draft(result)

    assert (first.output.name, second.output.name) == ("song.basstab", "song 2.basstab")
    assert first.project.score.notes[0].fret != second.project.score.notes[0].fret
    # The first one may have been reviewed meanwhile, so it stays as it was.
    assert read_basstab(first.output).score == first.project.score
    assert not list((tmp_path / "out").glob("*.song"))


def test_the_desktop_app_creates_a_project_from_the_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recording: Path,
) -> None:
    import tkinter as tk

    from bass_transcriber import gui

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(gui.messagebox, "showinfo", lambda *text: shown.append(text))
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *text: shown.append(text))
    legacy: list[object] = []
    monkeypatch.setattr(gui, "export_gp5_from_fingering_draft", legacy.append)
    try:
        app = gui.TranscriberApp(root)
        frame = root.winfo_children()[0]
        cells = [(info["row"], info["column"]) for child in frame.winfo_children()
                 if (info := child.grid_info())]
        assert len(cells) == len(set(cells))
        draft = _draft(tmp_path / "take.bass.fingering.json", _human_grid(),
                       [ResolvedTabNote(28, 32, 64, 4, 0)])
        result = pipeline.ProcessingResult(
            tmp_path / "take.bass.gp5", 1, 93.7, tmp_path / "log.json",
            source=recording, fingering_draft=draft)
        for also_legacy in (False, True):
            app._run_draft_export(result, also_legacy)
            app._poll_events()
        assert [title for title, _ in shown] == ["Tab Player project created"] * 2, shown
        assert len(legacy) == 1 and "Also created take.bass.gp5" in shown[1][1]
        assert (tmp_path / "take.basstab").is_file() and (tmp_path / "take 2.basstab").is_file()
    finally:
        root.destroy()
