"""End-to-end song processing used by user interfaces."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import soundfile  # type: ignore[import-untyped]

from bass_transcriber.debug import DebugRun, analyze_audio_file
from bass_transcriber.export.basstab import BasstabExport, export_draft, prepare_recording
from bass_transcriber.export.fingering_json import (
    read_fingering_json,
    write_fingering_json,
)
from bass_transcriber.export.gp5 import GP5ExportResult, write_gp5, write_resolved_gp5
from bass_transcriber.export.json import read_notes_json, write_notes_json
from bass_transcriber.export.rhythm_json import write_rhythm_json
from bass_transcriber.export.tonelib import write_tonelib_song
from bass_transcriber.models import BassInstrument, BassNote, RhythmGrid
from bass_transcriber.postprocess import merge_false_retriggers
from bass_transcriber.rhythm import detect_rhythm
from bass_transcriber.separation import file_sha256
from bass_transcriber.separation import separate_bass as separate_bass_audio
from bass_transcriber.tab import (
    BEADG_STRINGS,
    EADG_STRINGS,
    TUNINGS,
    build_fingering_timeline,
    source_aligned_seconds,
    tuning_name,
)
from bass_transcriber.transcription.muscriptor import TranscriptionTrace, transcribe_bass

ProgressCallback = Callable[[float, str], None]


@dataclass(frozen=True, slots=True)
class ProcessingResult:
    """Summary of a completed end-to-end transcription."""

    output: Path
    note_count: int
    bpm: float
    debug_log: Path
    copied_source: Path | None = None
    warnings: tuple[str, ...] = ()
    source: Path | None = None
    notes: tuple[BassNote, ...] = ()
    rhythm: RhythmGrid | None = None
    five_string: bool = True
    fingering_profile: str | None = "balanced"
    raw_notes: Path | None = None
    fingering_draft: Path | None = None
    reused_raw_notes: bool = False
    tonelib_song: Path | None = None
    bass_stem: Path | None = None
    basstab: Path | None = None
    tuning: str | None = None  # A name from TUNINGS; None is standard tuning.


def strings_for(five_string: bool, tuning: str | None = None) -> tuple[tuple[int, int], ...]:
    """The strings of a tuning named in ``TUNINGS``, else standard four or five strings."""
    if tuning is None:
        return BEADG_STRINGS if five_string else EADG_STRINGS
    if tuning not in TUNINGS:
        raise ValueError(f"unknown tuning {tuning!r}; choose from {', '.join(TUNINGS)}")
    return TUNINGS[tuning]


def output_path_for(source: Path, destination: Path) -> Path:
    """Return the final GP5 path for a source and destination folder."""
    return destination / f"{source.stem}.bass.gp5"


def debug_path_for(source: Path, destination: Path) -> Path:
    """Return the persistent machine-readable debug-log path for a run."""
    return destination / f"{source.stem}.bass.debug.json"


def raw_notes_path_for(source: Path, destination: Path) -> Path:
    """Return the reusable unprocessed model-output path for a song."""
    return destination / f"{source.stem}.bass.raw.notes.json"


def fingering_path_for(source: Path, destination: Path) -> Path:
    """Return the editable resolved-fingering draft path for a song."""
    return destination / f"{source.stem}.bass.fingering.json"


def basstab_path_for(source: Path, destination: Path) -> Path:
    """Return the native Tab Player project path for a song."""
    return destination / f"{source.stem}.basstab"


def process_song(
    source: Path,
    destination: Path,
    *,
    copy_source: bool = False,
    force_electric_bass: bool = False,
    separate_bass: bool = False,
    merge_sustained_retriggers: bool = False,
    raw_notes_input: Path | None = None,
    fingering_profile: str | None = "balanced",
    five_string: bool = True,
    tuning: str | None = None,
    generate_gp5: bool = True,
    generate_tonelib: bool = False,
    generate_basstab: bool = False,
    output_stem: str | None = None,
    progress: ProgressCallback | None = None,
) -> ProcessingResult:
    """Run transcription through an editable draft and write the chosen formats.

    ``generate_basstab`` needs neither GP5 nor ToneLib output. ``output_stem``
    names generated artifacts without changing the source identity. ``tuning``
    names one of ``TUNINGS``, such as ``"DADG"`` for drop D, in place of ``five_string``.
    """
    strings = strings_for(five_string, tuning)
    five_string = len(strings) == 5
    if not source.is_file():
        raise FileNotFoundError(f"music file does not exist: {source}")
    if raw_notes_input is not None and not raw_notes_input.is_file():
        raise FileNotFoundError(f"raw model output does not exist: {raw_notes_input}")
    if output_stem is not None and (
        not output_stem
        or output_stem in (".", "..")
        or any(character in output_stem for character in "/\\:")
    ):
        raise ValueError("output_stem must be a filename stem, without path separators")
    naming_source = source.with_stem(output_stem) if output_stem is not None else source
    destination.mkdir(parents=True, exist_ok=True)
    final_output = output_path_for(naming_source, destination)
    final_song = final_output.with_suffix(".song") if generate_tonelib else None
    final_basstab = basstab_path_for(naming_source, destination) if generate_basstab else None
    if final_basstab is not None and final_basstab.exists():
        raise FileExistsError(f"output already exists: {final_basstab}")
    final_debug_log = debug_path_for(naming_source, destination)
    final_raw_notes = raw_notes_path_for(naming_source, destination)
    final_fingering_draft = fingering_path_for(naming_source, destination)
    debug_target = final_output if generate_gp5 else final_fingering_draft
    ffmpeg = shutil.which("ffmpeg")
    conditioned = force_electric_bass or separate_bass
    instrument: BassInstrument | None = "electric_bass" if conditioned else None
    instrument_mode = "electric_bass" if conditioned else "auto"
    debug_run = DebugRun(
        source,
        debug_target,
        configuration={
            "copy_source": copy_source,
            "force_electric_bass": force_electric_bass,
            "separate_bass": separate_bass,
            "merge_sustained_retriggers": merge_sustained_retriggers,
            "raw_notes_input": (
                str(raw_notes_input.resolve()) if raw_notes_input is not None else None
            ),
            "transcription_mode": "reused_raw_output" if raw_notes_input else "muscriptor",
            "instrument_mode": instrument_mode,
            "model_size": "large",
            "transcription_device": "cuda",
            "rhythm_device": "cuda",
            "rhythm_detector_requested": "auto",
            "fingering_profile": fingering_profile,
            "five_string": five_string,
            "tuning": tuning_name(strings),
            "generate_gp5": generate_gp5,
            "generate_tonelib": generate_tonelib,
            "generate_basstab": generate_basstab,
            "output_stem": output_stem,
        },
        ffmpeg_path=ffmpeg,
    )
    transcription_trace = TranscriptionTrace()
    reused_raw_notes = raw_notes_input is not None
    bass_stem: Path | None = None
    separation_metadata: dict[str, object] | None = None
    transcription_audio: Path | None = None

    try:
        if ffmpeg is None:
            raise RuntimeError("FFmpeg is not available on PATH")
        _notify(progress, 0.01, "Preparing audio")
        with tempfile.TemporaryDirectory(prefix="bass-transcriber-") as temporary:
            work = Path(temporary)
            wav = work / "source.wav"
            with debug_run.stage("audio_conversion"):
                _convert_to_wav(ffmpeg, source, wav)
            with debug_run.stage("audio_analysis"):
                debug_run.set_section("audio", analyze_audio_file(wav))

            if raw_notes_input is not None:
                _notify(progress, 0.05, f"Loading raw model output: {raw_notes_input.name}")
                with debug_run.stage("raw_note_import"):
                    raw_document = read_notes_json(raw_notes_input)
                    raw_notes = raw_document.notes
                separation_metadata = raw_document.separation
                transcription_audio = raw_document.transcription_audio
                # Never apply an unrelated or modified stem to a reused transcription.
                candidate = transcription_audio
                if candidate is not None and not candidate.is_file():
                    # The run folder moved since; its stem is still beside the notes.
                    candidate = raw_notes_input.with_name(candidate.name)
                if (
                    separation_metadata is not None
                    and candidate is not None and candidate.is_file()
                    and separation_metadata.get("source_sha256") == file_sha256(source)
                    and separation_metadata.get("stem_sha256") == file_sha256(candidate)
                ):
                    bass_stem = destination / f"{naming_source.stem}.bass.stem.wav"
                    if candidate.resolve() != bass_stem.resolve():
                        shutil.copy2(candidate, bass_stem)
                    transcription_audio = bass_stem
                elif separation_metadata is not None and merge_sustained_retriggers:
                    debug_run.add_warning(
                        "Saved bass stem is missing or does not match the source; "
                        "spectral cleanup uses the original audio.",
                        category="reused_stem_unavailable",
                    )
                debug_run.set_section("separation", {
                    "skipped": True, "reason": "reused_raw_output",
                    "provenance": separation_metadata,
                    "retained_stem": str(bass_stem.resolve()) if bass_stem else None,
                })
                model_size = raw_document.model_size
                raw_instrument_mode = raw_document.instrument_mode
                debug_run.set_section(
                    "transcription",
                    {
                        "skipped": True,
                        "mode": "reused_raw_output",
                        "input": str(raw_notes_input.resolve()),
                        "model_size": model_size,
                        "instrument_mode": raw_instrument_mode,
                        "note_count": len(raw_notes),
                    },
                )
            else:
                transcription_wav = wav
                if separate_bass:
                    _notify(progress, 0.03, "Separating bass with BS-RoFormer SW")
                    bass_stem = destination / f"{naming_source.stem}.bass.stem.wav"
                    with debug_run.stage("bass_separation"):
                        separation_metadata = separate_bass_audio(
                            wav, bass_stem, original_source=source,
                        )
                    debug_run.set_section("separation", separation_metadata)
                    transcription_wav = bass_stem
                    transcription_audio = bass_stem
                else:
                    debug_run.set_section("separation", {"enabled": False})
                mode_description = (
                    " with electric-bass conditioning" if conditioned else ""
                )
                _notify(progress, 0.05, f"Loading MuScriptor large model{mode_description}")

                def transcription_progress(completed: int, total: int) -> None:
                    fraction = completed / total if total else 0.0
                    _notify(
                        progress,
                        0.05 + 0.72 * fraction,
                        f"Transcribing audio chunk {completed}/{total}",
                    )

                with debug_run.stage("transcription"):
                    raw_notes = transcribe_bass(
                        transcription_wav,
                        size="large",
                        instrument=instrument,
                        device="cuda",
                        progress=transcription_progress,
                        trace=transcription_trace,
                    )
                debug_run.set_section("transcription", transcription_trace.as_dict())
                model_size = "large"
                raw_instrument_mode = instrument_mode

            with debug_run.stage("raw_note_artifact"):
                write_notes_json(
                    final_raw_notes,
                    raw_notes,
                    source=source,
                    model_size=model_size,
                    instrument_mode=raw_instrument_mode,
                    transcription_audio=transcription_audio,
                    separation=separation_metadata,
                )

            _notify(progress, 0.80, "Detecting tempo and beat grid")
            with debug_run.stage("rhythm_detection"):
                rhythm = detect_rhythm(
                    wav,
                    note_onsets=[note.start_seconds for note in raw_notes],
                    device="cuda",
                    detector="auto",
                )
            debug_run.set_section("rhythm", asdict(rhythm))
            with debug_run.stage("temporary_rhythm_artifact"):
                write_rhythm_json(work / "rhythm.json", rhythm, source=wav)

            notes = raw_notes
            if merge_sustained_retriggers:
                _notify(progress, 0.88, "Checking repeated notes for fresh bass attacks")
                with debug_run.stage("spectral_retrigger_cleanup"):
                    cleanup = merge_false_retriggers(bass_stem or wav, raw_notes)
                    notes = list(cleanup.notes)
                debug_run.set_section("postprocessing", cleanup.diagnostics())
            else:
                debug_run.set_section(
                    "postprocessing",
                    {
                        "enabled": False,
                        "algorithm": "pitch_conditioned_stft_v1",
                        "input_note_count": len(raw_notes),
                        "output_note_count": len(raw_notes),
                    },
                )

            string_description = "five-string" if five_string else "four-string"
            if tuning is not None and tuning not in ("EADG", "BEADG"):
                string_description += f" {tuning}"
            title = f"{source.stem} - Bass"
            _notify(progress, 0.93, f"Generating editable {string_description} fingering draft")
            with debug_run.stage("fingering_draft"):
                timeline = build_fingering_timeline(
                    notes,
                    rhythm,
                    fingering_profile,
                    strings=strings,
                )
                write_fingering_json(
                    final_fingering_draft,
                    timeline,
                    source=source,
                    title=title,
                    profile=fingering_profile,
                    strings=strings,
                    rhythm=rhythm,
                )
            export_result = GP5ExportResult(
                len(timeline.notes),
                timeline.dropped_pitches,
                timeline.pruned_chords,
            )
            if generate_gp5:
                _notify(progress, 0.95, f"Writing synchronized {string_description} GP5")
                temporary_gp5 = work / "result.gp5"
                with debug_run.stage("gp5_export"):
                    # Retain this public entry point for existing API callers. The GUI
                    # exports edited drafts through write_resolved_gp5 instead.
                    export_result = write_gp5(
                        temporary_gp5,
                        notes,
                        rhythm,
                        title=title,
                        fingering_profile=fingering_profile,
                        five_string=five_string,
                        strings=strings,
                    )
                with debug_run.stage("gp5_copy_to_destination"):
                    shutil.copy2(temporary_gp5, final_output)
            basstab_warnings: tuple[str, ...] = ()
            if final_basstab is not None:
                _notify(progress, 0.97, "Writing the Tab Player project")
                with debug_run.stage("basstab_export"):
                    recording = prepare_recording(source, work)
                    basstab_warnings = export_draft(
                        final_fingering_draft, recording, final_basstab,
                    ).warnings
                    analysed = wav_seconds(wav)
                    if abs(recording.duration - analysed) > 0.001:
                        basstab_warnings += (
                            f"The embedded recording lasts {recording.duration:.3f}s but "
                            f"{analysed:.3f}s were analysed; check the timing.",
                        )
            pruned_chord_details = [
                {
                    **asdict(chord),
                    "approx_source_seconds": round(
                        source_aligned_seconds(chord.start_slot, rhythm),
                        3,
                    ),
                }
                for chord in export_result.pruned_chords
            ]
            debug_run.set_section(
                "export",
                {
                    "input_note_count": len(notes),
                    "exported_note_count": export_result.exported_note_count,
                    "dropped_note_count": len(export_result.dropped_pitches),
                    "dropped_pitches": list(export_result.dropped_pitches),
                    "pruned_chord_count": len(export_result.pruned_chords),
                    "pruned_chords": pruned_chord_details,
                    "fingering_draft": str(final_fingering_draft.resolve()),
                    "gp5_created": generate_gp5,
                },
            )

        pipeline_warnings: list[str] = list(basstab_warnings)
        for text in basstab_warnings:
            debug_run.add_warning(text, category="basstab_recording")
        if export_result.dropped_pitches:
            pitch_counts = {
                pitch: export_result.dropped_pitches.count(pitch)
                for pitch in sorted(set(export_result.dropped_pitches))
            }
            pitch_summary = ", ".join(
                f"{pitch} ({count}x)" if count > 1 else str(pitch)
                for pitch, count in pitch_counts.items()
            )
            count = len(export_result.dropped_pitches)
            warning_message = (
                f"Dropped {count} note{'s' if count != 1 else ''} outside the "
                f"{len(strings)}-string {tuning_name(strings)} range. "
                f"MIDI pitch{'es' if len(pitch_counts) != 1 else ''}: "
                f"{pitch_summary}."
            )
            pipeline_warnings.append(warning_message)
            debug_run.add_warning(
                warning_message,
                category="gp5_range_filter",
                details={"pitch_counts": pitch_counts},
            )

        if export_result.pruned_chords:
            removed_count = sum(
                len(chord.removed_pitches) for chord in export_result.pruned_chords
            )
            chord_summaries = []
            for chord in export_result.pruned_chords:
                approximate_seconds = source_aligned_seconds(chord.start_slot, rhythm)
                removed = ", ".join(str(pitch) for pitch in chord.removed_pitches)
                chord_summaries.append(
                    f"near {approximate_seconds:.2f}s kept MIDI "
                    f"{chord.kept_pitch} and removed {removed}"
                )
            chord_count = len(export_result.pruned_chords)
            pruning_stage = (
                "during GP5 export"
                if generate_gp5
                else "while generating the fingering draft"
            )
            warning_message = (
                f"Reduced {chord_count} impossible simultaneous note "
                f"group{'s' if chord_count != 1 else ''} to one bassline note per group "
                f"{pruning_stage}; removed {removed_count} likely contaminating "
                f"note{'s' if removed_count != 1 else ''} instead of aborting: "
                + "; ".join(chord_summaries)
                + "."
            )
            pipeline_warnings.append(warning_message)
            debug_run.add_warning(
                warning_message,
                category="gp5_impossible_chord_pruning",
                details={"chords": pruned_chord_details},
            )

        copied_source: Path | None = None
        source_copy = destination / source.name
        if copy_source and source.resolve() != source_copy.resolve():
            _notify(progress, 0.99, f"Copying original audio: {source.name}")
            with debug_run.stage("source_copy"):
                shutil.copy2(source, source_copy)
            copied_source = source_copy

        if generate_gp5 and final_song is not None:
            _notify(progress, 0.995, "Embedding backing audio in ToneLib Jam project")
            with debug_run.stage("tonelib_export"):
                write_tonelib_song(final_output, copied_source or source, final_song)

        debug_run.set_section(
            "result",
            {
                "note_count": len(notes),
                "bpm": rhythm.bpm,
                "copied_source": str(copied_source.resolve()) if copied_source else None,
                "warnings": pipeline_warnings,
                "raw_notes": str(final_raw_notes.resolve()),
                "fingering_draft": str(final_fingering_draft.resolve()),
                "gp5": str(final_output.resolve()) if generate_gp5 else None,
                "tonelib_song": str(final_song.resolve()) if final_song and generate_gp5 else None,
                "basstab": str(final_basstab.resolve()) if final_basstab else None,
                "reused_raw_notes": reused_raw_notes,
                "bass_stem": str(bass_stem.resolve()) if bass_stem else None,
            },
        )
        debug_run.finish_success()
        debug_run.write(final_debug_log)
        completed_artifact = final_basstab or (
            final_output if generate_gp5 else final_fingering_draft
        )
        _notify(progress, 1.0, f"Finished: {completed_artifact.name}")
        return ProcessingResult(
            output=final_output,
            note_count=len(notes),
            bpm=rhythm.bpm,
            debug_log=final_debug_log,
            copied_source=copied_source,
            warnings=tuple(pipeline_warnings),
            source=source,
            notes=tuple(notes),
            rhythm=rhythm,
            five_string=five_string,
            fingering_profile=fingering_profile,
            raw_notes=final_raw_notes,
            fingering_draft=final_fingering_draft,
            reused_raw_notes=reused_raw_notes,
            tonelib_song=final_song,
            bass_stem=bass_stem,
            basstab=final_basstab,
            tuning=tuning,
        )
    except Exception as error:
        if not reused_raw_notes:
            debug_run.set_section("transcription", transcription_trace.as_dict())
        debug_run.finish_failure(error)
        try:
            debug_run.write(final_debug_log)
        except Exception as debug_error:
            error.add_note(f"Additionally failed to write debug log: {debug_error}")
        raise


def rewrite_gp5_fingering(
    result: ProcessingResult,
    fingering_profile: str | None,
) -> GP5ExportResult:
    """Rewrite a completed GP5 with another fingering without retranscribing."""
    if result.source is None or result.rhythm is None or not result.notes:
        raise ValueError("processing result does not retain reusable transcription data")
    result.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="bass-transcriber-fingering-",
        dir=result.output.parent,
    ) as temporary:
        temporary_output = Path(temporary) / result.output.name
        export_result = write_gp5(
            temporary_output,
            list(result.notes),
            result.rhythm,
            title=f"{result.source.stem} - Bass",
            fingering_profile=fingering_profile,
            five_string=result.five_string,
            strings=strings_for(result.five_string, result.tuning),
        )
        temporary_output.replace(result.output)
    _export_tonelib_for_result(result)
    return export_result


def rewrite_fingering_draft(
    result: ProcessingResult,
    fingering_profile: str | None,
) -> GP5ExportResult:
    """Regenerate the editable draft with another deterministic strategy."""
    if result.source is None or result.rhythm is None or not result.notes:
        raise ValueError("processing result does not retain reusable transcription data")
    draft = result.fingering_draft
    if draft is None:
        draft = fingering_path_for(result.source, result.output.parent)
    strings = strings_for(result.five_string, result.tuning)
    timeline = build_fingering_timeline(
        result.notes,
        result.rhythm,
        fingering_profile,
        strings=strings,
    )
    write_fingering_json(
        draft,
        timeline,
        source=result.source,
        title=f"{result.source.stem} - Bass",
        profile=fingering_profile,
        strings=strings,
        rhythm=result.rhythm,
    )
    return GP5ExportResult(
        len(timeline.notes),
        timeline.dropped_pitches,
        timeline.pruned_chords,
    )


def export_gp5_from_fingering_draft(result: ProcessingResult) -> GP5ExportResult:
    """Validate the current on-disk draft and atomically convert it to GP5."""
    if result.fingering_draft is None:
        raise ValueError("processing result does not have a fingering draft")
    document = read_fingering_json(result.fingering_draft)
    result.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="bass-transcriber-gp5-",
        dir=result.output.parent,
    ) as temporary:
        temporary_output = Path(temporary) / result.output.name
        write_resolved_gp5(
            temporary_output,
            document.notes,
            document.rhythm,
            title=document.title,
            strings=document.strings,
        )
        temporary_output.replace(result.output)
    _export_tonelib_for_result(result)
    return GP5ExportResult(
        len(document.notes),
        document.dropped_pitches,
        document.pruned_chords,
    )


def export_basstab_from_fingering_draft(result: ProcessingResult) -> BasstabExport:
    """Validate the current on-disk draft and write it as a new Tab Player project.

    An earlier export may have been reviewed, so it is never replaced: the next
    one is called ``song 2.basstab``.
    """
    if result.fingering_draft is None:
        raise ValueError("processing result does not have a fingering draft")
    audio = result.copied_source or result.source
    if audio is None:
        raise ValueError("a Tab Player project requires the original audio")
    first = result.basstab or basstab_path_for(audio, result.output.parent)
    output, number = first, 2
    while output.exists():
        output, number = first.with_stem(f"{first.stem} {number}"), number + 1
    with tempfile.TemporaryDirectory(prefix="bass-transcriber-basstab-") as temporary:
        recording = prepare_recording(audio, Path(temporary))
        return export_draft(result.fingering_draft, recording, output)


def _export_tonelib_for_result(result: ProcessingResult) -> None:
    """Refresh the companion project after exporting or changing a GP5."""
    if result.tonelib_song is None:
        return
    audio = result.copied_source or result.source
    if audio is None:
        raise ValueError("ToneLib export requires the original audio")
    with tempfile.TemporaryDirectory(
        prefix="bass-transcriber-tonelib-", dir=result.output.parent,
    ) as temporary:
        staged = Path(temporary) / result.tonelib_song.name
        write_tonelib_song(result.output, audio, staged)
        staged.replace(result.tonelib_song)


def wav_seconds(wav: Path) -> float:
    """Length of the decoded audio that the analysis used."""
    info = soundfile.info(str(wav))
    return float(info.frames / info.samplerate)


def _convert_to_wav(ffmpeg: str, source: Path, output: Path) -> None:
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-vn",
        "-c:a",
        "pcm_s24le",
        str(output),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() or "unknown FFmpeg error"
        raise RuntimeError(f"audio conversion failed: {detail}") from error


def _notify(callback: ProgressCallback | None, fraction: float, message: str) -> None:
    if callback is not None:
        callback(fraction, message)
