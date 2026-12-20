"""GPT-6.3 Astra as a whole-song runner, through the Codex CLI.

Astra works on files in the pass's job folder: the score, the recording and the
bass stem. Codex code mode gives it an ``audio()`` helper that sends excerpts it
cuts itself to the model as sound, and Codex's automatic reviewer approves its
commands. The runner follows Codex's own session file, which records every
message and every clip that reached the model:

- Astra's short notes become the pass's progress;
- the first context compaction stops the pass: a session full of audio can
  compact without shrinking and use up the plan's usage within minutes;
- a pass in which no audio reached the model publishes nothing.

``ASTRA_TASK`` is the task that was tested by hand before it was built in,
including the listening budget that keeps a session from compacting. Each job
also gets ``listen.js``, an optional helper for the code tool that cuts, checks
and labels excerpts with FFmpeg before handing them to ``audio()``. Its log in
``work/listen-log.jsonl`` records what it was asked for and handed over; only
the session file shows what actually reached the model.

The job also gets ``check-base.json``, so that Astra can check its edited score with
the reader that publishes it before finishing (:mod:`bass_transcriber.review.precheck`).
The same snapshot answers optional, read-only timing lookups
(:mod:`bass_transcriber.review.timeline`).
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import threading
import time
import wave
from datetime import date, timedelta
from importlib import resources
from pathlib import Path

from bass_transcriber.review.jobs import Cancelled, Progress
from bass_transcriber.review.session import Document, write_json

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MODEL = "gpt-6.3-astra"
NAME = "GPT-6.3 Astra"
POLL_SECONDS = 2.0
MAX_PROGRESS_CHARS = 220
KEEP_OUTPUT_BYTES = 1 << 20
MEDIA_SUFFIXES = {".flac", ".wav", ".mp3", ".ogg", ".m4a", ".npy", ".npz"}
VIDEO_SUFFIXES = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi"}

ASTRA_TASK = """\
Work only in this folder. Read prompt.txt and complete the whole-song assignment in score.txt \
and report.json. Keep reference.txt intact. Use only these inputs, no earlier answers or external \
services. You may run the interpreter {python} and FFmpeg. To hear audio, pass it to yourself \
with the audio() helper in your code tool (for example WAV excerpts made with FFmpeg); base64 \
printed as text is not hearing. First verify actual audio perception of short excerpts from \
{media}. Report a timestamp and something you hear. If audio cannot reach you, stop with \
MEDIA_BLOCKED and do not edit the score.

listen.js is an optional, tested way to hear excerpts without Python. It cuts one with FFmpeg, \
checks it, and hands it to audio() with a label: source, recording time, clip length, speed and \
gain. The level stays as recorded unless you ask; a peak that would clip lowers the whole clip by \
one fixed gain. In your code tool:

{example}
Options: speed 0.25-2 with pitch 'keep' (time-stretched) or 'tape' (pitch follows speed), and \
gainDb. One call returns up to 30 seconds of sound, in parts of up to 12. You can still cut and \
measure the files your own way.

{python} is a uv launcher. In every earlier pass the sandbox refused it ("uv trampoline failed \
to spawn Python child process"), and it then ran as a command with sandbox_permissions \
"require_escalated" and a short justification, which the automatic reviewer decides. Do not \
retry a refused command unchanged.

For exact timing arithmetic you can ask the score's own beat grid instead of counting bars \
yourself. Optional and read-only; several queries fit in one command, which needs the same \
approval as other {python} commands. In PowerShell:

  {timeline}

"at" converts recording seconds (or m:ss) to bar:beat and back, "span" gives seconds and beats \
between two points across short or uneven bars, "notes" lists the existing notes attacked from \
the first time up to the second with ids, exact times, string:fret, marks and pitch, plus those \
still ringing, and "near" the notes around a time. "beat N" counts beats continuously across \
bars from the first beat marker; a /length in score.txt is a difference of these. Lookups show \
the starting score, not your edits; --help explains the rest. From Python: from \
bass_transcriber.review.timeline import Timeline. Detected beats and bar lines are fixed \
coordinates for writing positions, not proof of what is played.

After editing score.txt, check it with the reader that will publish it. In PowerShell:

  {check}

It reads score.txt, report.json if present, and check-base.json, an exact copy of the starting \
score (leave it unchanged), and changes nothing. It prints CHECK OK, CHECK NOT CLEAN or CHECK \
FAILED. NOT CLEAN means some edited lines would be dropped and those bars would keep their \
current notes; FAILED means nothing would be published. It names each bar and what is wrong; \
for a beat outside its bar it gives the bar's span. Repair those lines and run it again. It runs \
{python}, so it needs the same approval as your other commands with it. Recheck at most three \
times, then list anything still unresolved under "uncertain" in report.json. Do not delete notes \
you hear just to make the check pass.

Everything you hear stays in your context for the rest of the session. Keep your total listening \
under about ten minutes of audio, or the session fails; spend it where it matters most. Command \
output over about 1 MB is cut off, so clips of your own much longer than 20 seconds can break.

Otherwise choose your own approach. Cover the entire song, state what you heard versus measured, \
and flag uncertain passages. In report.json also record which model you are. Keep your helper \
scripts in a subfolder named work instead of deleting them. Save progress if interrupted. Do not \
publish or delegate.

If a concrete limitation of the inputs, tools, instructions or score format affected your work, \
add an optional "feedback" string to report.json for the developers. In one or two sentences, \
describe what happened, where it mattered and what would have helped. Omit it if nothing \
significant got in the way. Keep musical uncertainties in "uncertain".
"""


def find_codex() -> str | None:
    """The Codex CLI, from ``BASS_REVIEW_CODEX`` or the PATH."""
    if configured := os.environ.get("BASS_REVIEW_CODEX"):
        return configured if Path(configured).is_file() else None
    return shutil.which("codex")


def model() -> str:
    return os.environ.get("BASS_REVIEW_ASTRA_MODEL") or MODEL


COVER_TASK = """
{cover} is a video of someone playing this part. To see it, extract stills with FFmpeg and look \
at them as images; a frame you have not looked at is not evidence. Images also stay in your \
context, so look where it matters.
"""


LISTEN_EXAMPLE = """\
  store('listen', (await tools.exec_command({cmd: 'Get-Content -Raw listen.js', login: false,
                                             max_output_tokens: 40000})).output);
  const listen = eval(load('listen'));  // repeat this line in each later exec call
  await listen('mix', 92.5, 6);  // mix.flac from 1:32.5 for 6 seconds, normal speed
"""
LISTEN_STEM_EXAMPLE = "  await listen('bass', '1:32.5', 6, {speed: 0.5, pitch: 'keep'});\n"


def task(python: str, stem: bool, cover: str | None = None) -> str:
    """The instructions for a pass; ``cover`` names a video copied into its folder."""
    media = "both mix.flac and bass.wav" if stem else "mix.flac"
    example = LISTEN_EXAMPLE + (LISTEN_STEM_EXAMPLE if stem else "")
    text = ASTRA_TASK.format(python=python, media=media, example=example,
                             check=check_command(python), timeline=timeline_command(python))
    return text + COVER_TASK.format(cover=cover) if cover else text


def check_command(python: str) -> str:
    """The PowerShell command that checks a pass's score; see :mod:`precheck`."""
    quoted = python.replace("'", "''")
    return f"& '{quoted}' -I -B -m bass_transcriber.review.precheck"


TIMELINE_EXAMPLE = "at 92.5 b12:2.5 span 90 92.5 notes 90 94 near 91.2"


def timeline_command(python: str) -> str:
    """A PowerShell example of the read-only timeline lookups; see :mod:`timeline`."""
    quoted = python.replace("'", "''")
    return f"& '{quoted}' -I -B -m bass_transcriber.review.timeline {TIMELINE_EXAMPLE}"


def stage_listener(folder: Path) -> None:
    """Put the listening helper in a pass's folder. It reads only mix.flac and bass.wav there."""
    helper = resources.files("bass_transcriber.review").joinpath("listen.js")
    (folder / "listen.js").write_bytes(helper.read_bytes())


def listen_log(folder: Path) -> Document:
    """Counts from the helper's log of what it was asked for and handed to ``audio()``.

    Whether that audio reached the model is counted from the session (``audio_clips``).
    """
    try:
        lines = (folder / "work" / "listen-log.jsonl").read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError):
        return {}
    counts = {"requests": 0, "handed_to_audio": 0, "silent": 0, "failed": 0}
    seconds = 0.0
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        counts["requests"] += 1
        status = str(entry.get("status"))
        if status in counts:
            counts[status] += 1
        clip = entry.get("clip_seconds")
        if status == "handed_to_audio" and isinstance(clip, int | float):
            seconds += float(clip)
    if not counts["requests"]:
        return {}
    return {**counts, "seconds_handed_to_audio": round(seconds, 1)}


def astra_inputs(stem: bool, video: bool = False) -> list[Document]:
    """What an Astra pass is given, and what stays on this computer. Shown before it starts."""
    inputs: list[Document] = [
        {"kind": "score", "sent": True, "detail": "Every note of the chosen version as text"},
        {"kind": "mix", "sent": True,
         "detail": "Excerpts of the recording that Astra chooses to hear"},
        {"kind": "stem", "sent": stem,
         "detail": "Excerpts of the bass stem" if stem else "No bass stem was kept for this song"},
    ]
    if video:
        inputs.append({"kind": "video", "sent": True,
                       "detail": "Stills from your cover video that Astra chooses to see"})
    return [*inputs, {"kind": "files", "sent": False,
                      "detail": "The files stay here; Astra measures them with its own scripts "
                                "in the pass's folder"}]


def command(executable: str, folder: Path) -> list[str]:
    arguments = [
        executable, "exec", "-C", str(folder), "--skip-git-repo-check",
        "--approve-for-me", "--enable", "code_mode", "-m", model(), "--json",
        "-o", str(folder / "last-message.txt"),
        # A song folder may sit inside a repository whose AGENTS.md is not for Astra.
        "-c", "project_doc_max_bytes=0",
    ]
    if effort := os.environ.get("BASS_REVIEW_ASTRA_EFFORT"):
        arguments += ["-c", f'model_reasoning_effort="{effort}"']
    return [*arguments, "-"]  # The task follows on stdin.


def run_astra(folder: Path, instructions: str, progress: Progress, *,
              cancelled: threading.Event | None = None, timeout: float = 45 * 60) -> Document:
    """Run Astra in ``folder`` and return its report. Its score is left in ``score.txt``.

    ``runner.json`` records the model, the Codex session and what the pass used,
    also when it fails. Setting ``cancelled`` stops it.
    """
    executable = find_codex()
    if not executable:
        raise RuntimeError("Codex (codex) is not on PATH; install the Codex CLI and sign in")
    started = time.time()
    watch = SessionWatch(folder, started)
    output, errors = folder / "codex-events.jsonl", folder / "codex-stderr.txt"
    stopped = ""
    with output.open("wb") as out, errors.open("wb") as err:
        process = subprocess.Popen(command(executable, folder), cwd=folder, stdin=subprocess.PIPE,
                                   stdout=out, stderr=err, creationflags=NO_WINDOW)
        try:
            assert process.stdin is not None
            process.stdin.write(instructions.encode("utf-8"))
            process.stdin.close()
            while process.poll() is None:
                if cancelled is None:
                    time.sleep(POLL_SECONDS)
                elif cancelled.wait(POLL_SECONDS):
                    stopped = "cancelled"
                    break
                for message in watch.read():
                    progress(message)  # Raises Cancelled when the player stops the pass.
                if watch.compacted:
                    stopped = "compacted"
                    break
                if time.time() - started > timeout:
                    stopped = "timeout"
                    break
        finally:
            if process.poll() is None:
                kill_tree(process)
            process.wait()
            with contextlib.suppress(Cancelled):
                for message in watch.read():
                    progress(message)
            _trim(output)
            details = watch.details(started)
            if listened := listen_log(folder):
                details["listen_helper"] = listened
            write_json(folder / "runner.json", details)
    if stopped == "cancelled":
        raise Cancelled
    if stopped == "compacted":
        raise RuntimeError("Astra's session filled up with audio and began to compact, which "
                           "wastes usage, so it was stopped. Nothing was changed.")
    if stopped == "timeout":
        raise RuntimeError(f"Astra did not finish within {timeout / 60:.0f} minutes. "
                           "Nothing was changed.")
    if process.returncode:
        raise RuntimeError(f"Codex stopped with an error: {_failure(output, errors)}")
    if not watch.clips:
        raise RuntimeError("No audio reached Astra, so nothing was published. "
                           f"{_last_message(folder)}".strip())
    try:
        report = json.loads((folder / "report.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raise RuntimeError("Astra finished without a readable report.json. "
                           f"{_last_message(folder)}".strip()) from None
    if not isinstance(report, dict):
        raise RuntimeError("Astra's report.json is not a JSON object.")
    return report


class SessionWatch:
    """Reads Codex's session file of a run as it grows.

    The run's own session is the one whose working folder is the pass's folder
    and that has no parent; the automatic reviewer's sessions name a parent.
    """

    def __init__(self, folder: Path, started: float, home: Path | None = None) -> None:
        self.folder = os.path.normcase(str(folder.resolve()))
        self.started = started
        self.home = home or Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
        self.path: Path | None = None
        self.session_id: str | None = None
        self.model: str | None = None
        self.usage: Document = {}
        self.compacted = False
        self.clips = 0
        self.audio_seconds = 0.0
        self._heard: set[str] = set()
        self._offset = 0
        self._partial = b""

    def find(self) -> Path | None:
        days = {date.fromtimestamp(self.started), date.today()}
        days |= {day - timedelta(days=1) for day in days}
        for day in sorted(days):
            folder = self.home / "sessions" / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}"
            for file in sorted(folder.glob("rollout-*.jsonl")) if folder.is_dir() else []:
                try:
                    if file.stat().st_mtime < self.started - 60:
                        continue
                    with file.open(encoding="utf-8") as stream:
                        meta = json.loads(stream.readline()).get("payload") or {}
                except (OSError, ValueError):
                    continue
                if os.path.normcase(str(meta.get("cwd", ""))) == self.folder \
                        and not meta.get("parent_thread_id"):
                    self.path, self.session_id = file, meta.get("id")
                    return file
        return None

    def read(self) -> list[str]:
        """Astra's messages since the last call; notes compaction, clips and usage."""
        if self.path is None and self.find() is None:
            return []
        assert self.path is not None
        try:
            with self.path.open("rb") as stream:
                stream.seek(self._offset)
                data = stream.read()
        except OSError:
            return []
        self._offset += len(data)
        lines = (self._partial + data).split(b"\n")
        self._partial = lines.pop()
        messages = []
        for raw in lines:
            if text := self._line(raw):
                messages.append(text)
        return messages

    def _line(self, raw: bytes) -> str | None:
        try:
            record = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(record, dict):
            return None
        kind, payload = record.get("type"), record.get("payload") or {}
        if kind == "compacted":
            self.compacted = True
        elif kind == "token_usage_record":
            self.model = payload.get("model") or self.model
            if payload.get("thread_id") == self.session_id:
                self.usage = payload.get("thread_token_usage") or self.usage
        if not isinstance(payload, dict):
            return None
        if payload.get("type") in ("custom_tool_call_output", "function_call_output"):
            output = payload.get("output")
            for item in output if isinstance(output, list) else []:
                if isinstance(item, dict) and item.get("type") == "input_audio":
                    url = str(item.get("audio_url", ""))
                    digest = hashlib.sha256(url.encode()).hexdigest()
                    if digest not in self._heard:
                        self._heard.add(digest)
                        self.clips += 1
                        self.audio_seconds += clip_seconds(url)
        if payload.get("type") == "message" and payload.get("role") == "assistant":
            text = " ".join(part.get("text", "") for part in payload.get("content") or []
                            if isinstance(part, dict)).strip()
            return _short(text) if text else None
        return None

    def details(self, started: float) -> Document:
        usage = self.usage
        charged = None
        if usage:
            charged = (int(usage.get("input_tokens", 0)) - int(usage.get("cached_input_tokens", 0))
                       + int(usage.get("output_tokens", 0)))
        return {
            "runner": "Codex", "model": self.model or model(), "codex_session": self.session_id,
            "usage": {"duration_ms": round((time.time() - started) * 1000),
                      "audio_clips": self.clips, "audio_seconds": round(self.audio_seconds, 1),
                      **({"charged_tokens": charged} if charged is not None else {})},
        }


def clip_seconds(data_url: str) -> float:
    """The length of a WAV clip sent as a data URL; 0 when it cannot be read."""
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
        with wave.open(io.BytesIO(raw)) as clip:
            # FFmpeg's streamed WAVs claim a huge length; trust the bytes instead.
            available = (len(raw) - 44) // (clip.getsampwidth() * clip.getnchannels())
            return float(min(clip.getnframes(), available) / clip.getframerate())
    except (IndexError, ValueError, EOFError, wave.Error, binascii.Error, ZeroDivisionError):
        return 0.0


def remove_media(folder: Path) -> None:
    """Delete the pass's copies of the recording and video and Astra's audio caches."""
    for file in folder.rglob("*"):
        if file.is_file() and file.suffix.lower() in MEDIA_SUFFIXES | VIDEO_SUFFIXES:
            file.unlink(missing_ok=True)


def kill_tree(process: subprocess.Popen[bytes]) -> None:
    """Stop Codex and the commands it started."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True,
                       creationflags=NO_WINDOW, check=False)
    if process.poll() is None:
        process.kill()


def _short(text: str) -> str:
    line = " ".join(text.split())
    return line if len(line) <= MAX_PROGRESS_CHARS else line[:MAX_PROGRESS_CHARS - 1] + "…"


def _trim(path: Path) -> None:
    """Keep only the end of Codex's output; it repeats every clip as text."""
    try:
        size = path.stat().st_size
        if size > KEEP_OUTPUT_BYTES:
            with path.open("rb") as stream:
                stream.seek(size - KEEP_OUTPUT_BYTES)
                tail = stream.read()
            path.write_bytes(tail[tail.find(b"\n") + 1:])
    except OSError:
        pass


def _failure(output: Path, errors: Path) -> str:
    """The last error Codex reported, such as a usage limit or a missing sign-in."""
    for line in reversed(output.read_text(encoding="utf-8", errors="replace").splitlines()):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        error = event.get("error")
        message = error.get("message") if isinstance(error, dict) else error
        if not message and any(word in str(event.get("type", "")) for word in ("error", "failed")):
            message = event.get("message")
        if message:
            return _short(str(message))
    lines = errors.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    return _short(lines[-1]) if lines else "no details"


def _last_message(folder: Path) -> str:
    try:
        return _short((folder / "last-message.txt").read_text(encoding="utf-8"))
    except OSError:
        return ""
