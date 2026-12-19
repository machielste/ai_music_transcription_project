"""The listening helper staged for Astra (``review/listen.js``), without Codex.

``tests/js/listen_harness.cjs`` runs the helper the way Codex code mode does. Its
``exec_command`` runs the real command in Windows PowerShell with the local FFmpeg,
in a job folder whose name has spaces and non-ASCII characters; ``audio()`` and
``text()`` record what the helper hands over. Synthetic recordings let the clips be
compared sample for sample.
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bass_transcriber.review import astra

HELPER = Path(astra.__file__).with_name("listen.js")
HARNESS = Path(__file__).parent / "js" / "listen_harness.cjs"
RATE = 24000
NODE, FFMPEG = shutil.which("node"), shutil.which("ffmpeg")

pytestmark = pytest.mark.skipif(
    os.name != "nt" or not NODE or not FFMPEG or not shutil.which("powershell.exe"),
    reason="needs Windows PowerShell, Node.js and FFmpeg")


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    """16-bit PCM; a 2-D array is (frames, channels)."""
    frames = np.atleast_2d(samples.T).T
    with wave.open(str(path), "wb") as file:
        file.setnchannels(frames.shape[1])
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(np.round(np.clip(frames, -1, 32767 / 32768) * 32768)
                         .astype("<i2").tobytes())


def write_flac(path: Path, samples: np.ndarray, rate: int) -> None:
    source = path.with_suffix(".source.wav")
    write_wav(source, samples, rate)
    subprocess.run([str(FFMPEG), "-loglevel", "error", "-y", "-i", str(source), str(path)],
                   check=True)
    source.unlink()


def bass_signal(seconds: float) -> np.ndarray:
    """A deterministic bass-like signal at 24 kHz with some noise, peaking well below 0 dBFS."""
    t = np.arange(int(seconds * RATE)) / RATE
    noise = np.random.default_rng(7).standard_normal(t.size) * 0.02
    return 0.3 * np.sin(2 * np.pi * 55 * t) + 0.1 * np.sin(2 * np.pi * 330 * t + 1) + noise


CLICKS = (1.0, 2.5, 4.0, 7.25)


def click_mix(seconds: float, rate: int = 44100) -> np.ndarray:
    """Stereo, the same in both channels: quiet noise and single-sample clicks at CLICKS."""
    mono = np.random.default_rng(3).standard_normal(int(seconds * rate)) * 0.005
    for at in CLICKS:
        mono[round(at * rate)] = 0.9
    return np.stack([mono, mono], axis=1)


@pytest.fixture
def job(tmp_path: Path) -> Path:
    folder = tmp_path / "job ü 浜邊 days"
    folder.mkdir()
    write_wav(folder / "bass.wav", bass_signal(10), RATE)
    write_flac(folder / "mix.flac", click_mix(10), 44100)
    return folder


def listen(folder: Path, *calls: dict[str, Any]) -> list[dict[str, Any]]:
    spec = folder.parent / "calls.json"
    spec.write_text(json.dumps(list(calls)), encoding="utf-8")
    done = subprocess.run([str(NODE), str(HARNESS), str(HELPER), str(folder), str(spec)],
                          capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert done.returncode == 0, done.stderr
    results: list[dict[str, Any]] = json.loads(done.stdout)["results"]
    return results


def call(*args: Any, fault: str | None = None) -> dict[str, Any]:
    return {"args": list(args), **({"fault": fault} if fault else {})}


def clips(result: dict[str, Any]) -> list[np.ndarray]:
    """The samples handed to audio(), each checked to be a 24 kHz mono 16-bit WAV."""
    found = []
    for item in result["items"]:
        if item["type"] != "audio":
            continue
        assert item["mimeType"] == "audio/wav"
        data = base64.b64decode(item["data"], validate=True)
        with wave.open(io.BytesIO(data)) as clip:
            assert (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) == (1, 2, RATE)
            frames = clip.readframes(clip.getnframes())
            assert len(data) == 44 + len(frames)
        found.append(np.frombuffer(frames, "<i2").astype(float))
    return found


def labels(result: dict[str, Any]) -> list[str]:
    return [item["text"] for item in result["items"] if item["type"] == "text"]


def assert_refused(result: dict[str, Any], message: str) -> None:
    assert not result["ok"], result
    assert message in result["error"]
    assert not clips(result)


# What the helper hands over


def test_a_stem_excerpt_is_the_exact_samples_at_normal_speed(job: Path) -> None:
    [result] = listen(job, call("bass", 2.5, 3))
    assert result["ok"], result
    [clip] = clips(result)
    expected = np.round(np.clip(bass_signal(10), -1, 32767 / 32768) * 32768)[60000:132000]
    assert clip.size == 72000
    assert np.abs(clip - expected).max() <= 1  # Only float rounding.
    assert [item["type"] for item in result["items"]] == ["text", "audio"]
    [label] = labels(result)
    assert label.startswith("bass.wav 0:02.500-0:05.500 of the recording | clip 3.000 s")
    assert "normal speed | gain 0.0 dB" in label and "mono 24 kHz 16-bit" in label
    assert result["result"]["clipSeconds"] == 3 and result["result"]["parts"] == 1
    assert result["commands"] == 2  # Cut and read in one command, then the log.


def test_a_mix_excerpt_keeps_its_timing_after_downmix_and_resampling(job: Path) -> None:
    [result] = listen(job, call("mix", "0:00.9", 6.5))
    [clip] = clips(result)
    assert clip.size == 6.5 * RATE
    peaks = np.flatnonzero(clip > 0.5 * clip.max())
    starts = peaks[np.insert(np.diff(peaks) > 100, 0, True)]
    expected = [round((at - 0.9) * RATE) for at in CLICKS if 0.9 < at < 7.4]
    assert len(starts) == len(expected)
    assert np.abs(starts - expected).max() <= 2
    assert labels(result)[0].startswith("mix.flac 0:00.900-0:07.400 of the recording")


def test_loud_peaks_lower_the_whole_clip_once_and_never_clip(tmp_path: Path) -> None:
    folder = tmp_path / "loud job"
    folder.mkdir()
    t = np.arange(4 * 44100) / 44100
    square = np.sign(np.sin(2 * np.pi * 70 * t)) * 0.999  # Overshoots when resampled.
    write_flac(folder / "mix.flac", np.stack([square, square], axis=1), 44100)
    write_wav(folder / "bass.wav", 0.1 * np.sin(2 * np.pi * 55 * np.arange(4 * RATE) / RATE), RATE)
    plain, boosted, quiet, louder = listen(
        folder, call("mix", 1, 2), call("mix", 1, 2, {"gainDb": 6}),
        call("bass", 1, 2), call("bass", 1, 2, {"gainDb": 6}))
    for result in plain, boosted:
        [clip] = clips(result)
        assert np.abs(clip).max() <= round(0.966 * 32767) and np.abs(clip).max() > 0.95 * 32767
        assert "lowered so that peaks do not clip" in labels(result)[0]
    # One fixed gain, no compression: asking for more changes nothing once peaks are protected,
    assert np.array_equal(clips(plain)[0], clips(boosted)[0])
    # and an excerpt with headroom is only scaled.
    assert "gain 0.0 dB" in labels(quiet)[0] and "gain +6.0 dB, peak" in labels(louder)[0]
    ratio = clips(louder)[0][1000:2000] / clips(quiet)[0][1000:2000]
    assert np.allclose(ratio[np.abs(clips(quiet)[0][1000:2000]) > 500], 10 ** 0.3, atol=0.01)


def frequency(clip: np.ndarray) -> float:
    crossings = np.flatnonzero(np.diff(np.signbit(clip)))
    return float((crossings.size - 1) / 2 / ((crossings[-1] - crossings[0]) / RATE))


def test_a_slower_clip_states_its_speed_and_pitch(tmp_path: Path) -> None:
    folder = tmp_path / "slow job"
    folder.mkdir()
    write_wav(folder / "bass.wav", 0.5 * np.sin(2 * np.pi * 220 * np.arange(30 * RATE) / RATE),
              RATE)
    write_flac(folder / "mix.flac", click_mix(30), 44100)
    kept, tape, long, too_long = listen(
        folder, call("bass", 2, 4, {"speed": 0.5}),
        call("bass", 2, 4, {"speed": 0.5, "pitch": "tape"}),
        call("bass", 3, 10, {"speed": 0.5}), call("bass", 3, 16, {"speed": 0.5}))
    [clip] = clips(kept)
    assert abs(clip.size - 8 * RATE) <= 0.05 * RATE and abs(frequency(clip) - 220) < 2
    assert "speed 0.5x, pitch kept (time-stretched)" in labels(kept)[0]
    [clip] = clips(tape)
    assert abs(clip.size - 8 * RATE) <= 1 and abs(frequency(clip) - 110) < 1
    assert "speed 0.5x, pitch 12.0 semitones lower (tape)" in labels(tape)[0]
    # 20 seconds of sound come in two parts, read in pieces under Codex's output cap.
    parts = clips(long)
    assert len(parts) == 2 and all(part.size <= 12 * RATE for part in parts)
    assert abs(sum(part.size for part in parts) - 20 * RATE) <= 0.05 * RATE
    assert [text[:14] for text in labels(long)] == ["[part 1/2] bas", "[part 2/2] bas"]
    assert long["commands"] >= 4
    assert_refused(too_long, "at most 30 s")


def test_the_end_of_the_recording_and_silence(job: Path) -> None:
    write_wav(job / "bass.wav", np.zeros(10 * RATE), RATE)
    near, past, silent = listen(job, call("mix", 9, 3), call("mix", 12, 2), call("bass", 1, 2))
    [clip] = clips(near)
    assert clip.size == RATE and "the recording ends here" in labels(near)[0]
    assert near["result"]["endedEarly"] and near["result"]["end"] == 10
    assert_refused(past, "after the end of the recording")
    assert silent["ok"] and silent["result"]["silent"] and not clips(silent)
    assert "is silent" in labels(silent)[0]


def test_a_missing_stem_or_broken_recording_is_reported_as_text(job: Path) -> None:
    (job / "bass.wav").unlink()
    (job / "mix.flac").write_bytes(b"fLaC but not really" * 100)
    stem, mix = listen(job, call("bass", 1, 2), call("mix", 1, 2))
    assert_refused(stem, "bass.wav is not in this folder; no bass stem was kept")
    assert_refused(mix, "FFmpeg could not cut mix.flac")


@pytest.mark.parametrize(("fault", "message"), [
    ("truncate", "truncated"), ("launcher", "incomplete or truncated output"),
    ("exit", "exit 1"), ("notwav", "complete WAV file")])
def test_damaged_command_output_never_reaches_audio(job: Path, fault: str, message: str) -> None:
    [result] = listen(job, call("bass", 1, 5, fault=fault))
    assert_refused(result, message)
    assert "uv trampoline" not in json.dumps(clips(result)) or fault == "launcher"


def test_a_command_still_running_is_awaited(job: Path) -> None:
    [result] = listen(job, call("bass", 1, 2, fault="pending"))
    assert result["ok"] and len(clips(result)) == 1


@pytest.mark.parametrize("args", [
    ["bass", {"number": "NaN"}, 1], ["bass", 1, {"number": "Infinity"}], ["bass", -1, 1],
    ["bass", 1, 0], ["bass", "1:xx", 2], ["drums", 1, 1], ["bass", 1, 1, {"speed": 3}],
    ["bass", 1, 1, {"speed": {"number": "NaN"}}], ["bass", 1, 1, {"pitch": "up", "speed": 0.5}],
    ["bass", 1, 1, {"gain": 2}], ["bass", 1, 1, {"gainDb": 40}], ["bass", 1, 1, None]])
def test_invalid_requests_are_refused_before_anything_runs(job: Path, args: list[Any]) -> None:
    [result] = listen(job, {"args": args})
    assert not result["ok"] and result["error"].startswith("listen: ") and not clips(result)
    assert result["commands"] == 1  # Only the log.


def test_scratch_files_go_and_the_log_holds_no_audio(job: Path) -> None:
    stale = job / "work" / "listen" / "clip-old.wav"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"RIFF")
    os.utime(stale, (time.time() - 3600, time.time() - 3600))
    listen(job, call("bass", 1, 2), call("mix", 9, 3), call("bass", 1, 2, fault="truncate"),
           call("bass", "x", 1))
    assert not any((job / "work" / "listen").iterdir())
    log = (job / "work" / "listen-log.jsonl").read_text(encoding="utf-8-sig")
    assert len(log) < 2000 and "UklGR" not in log
    entries = [json.loads(line) for line in log.splitlines()]
    assert [entry["status"] for entry in entries] == ["handed_to_audio", "handed_to_audio",
                                                      "failed", "failed"]
    assert entries[0]["clip_seconds"] == 2 and entries[2]["error"]
    assert astra.listen_log(job) == {"requests": 4, "handed_to_audio": 2, "silent": 0,
                                     "failed": 2, "seconds_handed_to_audio": 3.0}


def test_the_example_in_the_task_works_as_written(tmp_path: Path) -> None:
    folder = tmp_path / "example job"
    folder.mkdir()
    write_wav(folder / "bass.wav", bass_signal(100), RATE)
    write_flac(folder / "mix.flac", click_mix(100, 24000), 24000)
    astra.stage_listener(folder)
    text = astra.task("python", True)
    example = text[text.index("  store('listen'"):text.index("Options:")]
    first, later = listen(folder, {"code": example},
                          {"code": "const listen = eval(load('listen'));\n"
                                   "return await listen('mix', 1, 1);"})
    assert first["ok"] and later["ok"], (first, later)
    assert [label[:40] for label in labels(first)] == [
        "mix.flac 1:32.500-1:38.500 of the record", "bass.wav 1:32.500-1:38.500 of the record"]
    mix, bass = clips(first)
    assert mix.size == 6 * RATE and abs(bass.size - 12 * RATE) <= 0.05 * RATE
    assert "speed 0.5x, pitch kept" in labels(first)[1]
    assert labels(later)[0].startswith("mix.flac 0:01.000-0:02.000")
