# Bass Transcriber

A local Python project for converting songs into synchronized bass tablature. Its
normal output is a self-contained `.basstab` project for the sibling Tab Player.
GP5, MIDI and ToneLib Jam files remain available.

## Choose a workflow

For a playable transcription with an AI pass, open **New transcription** in
the sibling Tab Player. Choose the bass you will play, then check **Then**
before starting. The player selects the first available option in order of
Astra, Claude, then V1 only. The AI pass uses the selected provider's account.

| Goal | Entry point after setup | Defaults and result |
|---|---|---|
| [New song with Astra](#a-new-song-from-a-recording) | `uv run python -m bass_transcriber.review transcribe "song.mp3" --output-root outputs --overhaul astra` | EADG, Combined. The recording becomes V1. A successful overhaul with changes adds V2. Omit `--overhaul` for V1 alone. |
| [Local playable project](#tab-player-projects) | `uv run bass-transcriber generate "song.mp3"` | BEADG, Balanced. Writes a `.basstab` and diagnostics in a new run folder. |
| [Raw notes for analysis](#raw-note-transcription) | `uv run bass-transcriber transcribe "song.wav"` | Small checkpoint, electric bass. Writes unquantized note JSON. |

Already have a project? [AI Overhaul](#ai-overhaul-of-a-whole-song) can
start from any native version. [Comment passes](#comment-passes-and-tonelib-sessions)
use Claude to make corrections while you play. Both leave earlier versions intact.

See [setup](#development-setup), [model access](#muscriptor-access),
[the native format](docs/basstab-format.md) and [known issues](KNOWN_ISSUES.md).
The [V1 plan](v1plan.md) and [rollout notes](docs/native-basstab-handoff.md)
are historical.

## Disclosure

THIS REPO INCLUDES AI ASSISTED CODE

## Development setup

Install [uv](https://docs.astral.sh/uv/), then run:

```powershell
uv sync
uv run pytest
uv run ruff check .
uv run mypy src
```

The repository pins its uv-managed Python version in `.python-version`.

On Windows and Linux, uv resolves PyTorch from the official CUDA 12.8 wheel index.
Model weights are not stored in this repository; MuScriptor downloads them into the
standard Hugging Face cache on first use.

## MuScriptor access

MuScriptor checkpoints are gated on Hugging Face. Before fetching one:

1. Accept the conditions on the desired `MuScriptor` model page on Hugging Face.
2. Authenticate locally with `uvx hf auth login`.
3. Check the local environment with `uv run bass-transcriber doctor`.

For New transcription or `generate` with fresh inference, fetch the large
checkpoint. These workflows also need FFmpeg on PATH, CUDA and the
[separator weights](#bass-stem-separation).

```powershell
uv run bass-transcriber model fetch large
```

## Raw note transcription

For this example, fetch the small checkpoint with
`uv run bass-transcriber model fetch small`. The command below uses hard
electric-bass conditioning and writes unquantized notes to a JSON sidecar.

```powershell
uv run bass-transcriber transcribe path\to\audio.wav
```

The default output is `path\to\audio.notes.json`. Use `--instrument acoustic_bass`
for an acoustic-bass source. The JSON preserves raw timing for later rhythm,
fingering and export steps.

For a full mix, let MuScriptor classify instruments and retain only events it
labels as electric or acoustic bass:

```powershell
uv run bass-transcriber transcribe song.wav --model large --instrument auto
```

Export the raw notes to MIDI for an auditory comparison with the source:

```powershell
uv run bass-transcriber export midi outputs\smoke.notes.json
```

This preserves note times but uses 120 BPM only as a MIDI timing carrier. It does
not claim that 120 BPM is the detected musical tempo.

Detect the song's beat grid without changing the raw note timing:

```powershell
uv run bass-transcriber rhythm detect outputs\song.large.auto.notes.json
```

The command prefers Beat This when its official checkpoint is cached and otherwise
uses librosa's beat tracker. The fallback reports meter as unknown instead of
guessing downbeats.

Write a first-pass five-string BEADG Guitar Pro 5 score:

```powershell
uv run bass-transcriber export gp5 outputs\song.large.auto.notes.json `
  --rhythm outputs\song.large.auto.rhythm.json
```

With Beat This, the score follows the recording's own bars. Bar lines sit on the
detected downbeats, and notes are placed by their position between the detected
beats, so a band that speeds up or slows down stays on the grid. The time before
the first downbeat becomes a lead-in bar (or several), usually at an unusual tempo.
A missed downbeat is restored and a spurious one dropped against the typical bar
length. Everything is still written in 4/4. The rhythm JSON keeps every downbeat
in `downbeat_times_seconds`.

GP5 and ToneLib store one integer tempo per bar. The exporter picks each bar's
tempo by error diffusion so that playback reaches every detected bar line within
a few milliseconds, and synchronized playback uses those same tempos. No bar is
faster than 1000 BPM, the most the Tab Player accepts. A lead-in shorter than a
quarter of a second would need more, so it plays a little long and bar 1 catches
up by its end. Whether ToneLib Jam handles lead-in bars of several hundred BPM
has not been checked in the app.

Without downbeats (the librosa fallback, an unknown meter, or older rhythm and
fingering files) the original grid applies: one average tempo, bar 1 at 0:00 and
the detected beat phase as an arbitrary bar phase. Fractional tempos are then
approximated with hidden, error-diffused tempo changes—for example, alternating
117 and 118 BPM to track a detected 117.454 BPM without accumulating drift.

## CLI

```powershell
uv run bass-transcriber --version
```

## Project generation and desktop interface

### ToneLib Jam project export

Convert an existing generated GP5 and its source audio into a self-contained
ToneLib `.song` project. `generate --tonelib` creates `<song>.bass.song` beside the
GP5. The desktop GUI creates both from a fingering draft when **Also create GP5 and
ToneLib files from the draft** is ticked, and refreshes them when re-exporting the
draft. Open the `.song` directly in ToneLib: its backing audio is
already embedded, with MIDI bass muted and backing audio enabled.

If double-clicking another project leaves ToneLib showing the previous song,
switch using **File → Open → Browse** inside ToneLib.

A small bundled template supplies the ToneLib 3.1-format project settings and
contains no song notes or audio. An optional `--template` can use another saved
project's plugin/display settings without changing that project. For a standalone
conversion, from the repository in PowerShell:

```powershell
uv run python -m bass_transcriber.export.tonelib "outputs\Moving Up.bass.gp5" `
  --audio "outputs\Moving Up.mp3" `
  --output "outputs\tonelib-prototype\Moving Up.bass.song"
```

The output embeds FLAC audio and retains the GP5 notes, tuning, durations, and
bar-level tempo changes. The backing track starts at zero; its beat markers are
derived from the GP5 tempos rather than re-detecting the audio tempo. The score's
MIDI bass is muted (`mute="1"` on the score's `Track`) and the backing audio is
enabled (`mute="0"` on `Backing_track1`). Embedded audio identifiers must match
ToneLib's 64-bit filename hash, including the extension and case; arbitrary IDs
can leave the backing track missing even though its audio is in the archive.
FFmpeg must be on PATH.

The inferred format was verified by opening the generated project in ToneLib Jam
and checking the waveform, audio playback, and synchronization. Supported input is a
single four- or five-string bass track in 4/4, as generated by this application;
second voices, dotted notes, tuplets, and tempo changes within bars are rejected.
The standalone converter never overwrites existing output files. Desktop draft
re-exports replace the companion project to keep it synchronized with the GP5.
API callers can request the companion with `process_song(..., generate_tonelib=True)`.

### Tab Player projects

This is what the desktop app, the Explorer menu and `generate` create. Turn a
recording into a `.basstab` project in a new folder under `outputs`:

```powershell
uv run bass-transcriber generate "song.flac" --strings 5 --fingering-profile combined
```

This separates the bass, transcribes it, finds the beats, cleans up false
retriggers and writes `song.basstab` with the fingering draft, raw notes, bass
stem and debug log beside it. `--raw-notes` reuses an earlier run's notes, and its
verified stem, without running either model again. `--gp5` and `--tonelib` add
those formats. MP3, Ogg, M4A and WAV recordings are embedded as FLAC; FFmpeg
decodes them exactly as it did for the analysis, so the timing is the same.

Package an editable fingering draft and its original recording as one
`.basstab` file for the sibling Tab Player:

```powershell
uv run bass-transcriber export basstab "outputs\run\song.bass.fingering.json" `
  --audio "outputs\run\song.flac" --output "outputs\native\song.basstab"
```

No model runs. The draft's strings, frets and quantized notes are used as they
are, and the FLAC is embedded byte for byte. Give the recording explicitly: the
path saved in a draft can be out of date. Title, artist and album come from the recording's tags; `--title`,
`--artist` and `--album` override them. An existing file is never replaced.

Notes are stored in seconds and keep the timing of each detected beat. GP5 and
ToneLib store one whole-number tempo per bar, so the same note can differ by a
few hundredths of a second between the two. The format is described in
[`docs/basstab-format.md`](docs/basstab-format.md). It can hold ghost notes, slap,
pop, hammer-ons, pull-offs, slides that wait, arrive early or scoop, and other
techniques, but the initial MuScriptor draft contains none.
An overhaul or comment pass can add them.

**Other formats hold less.** GP5, MIDI and ToneLib files are written from a run's
draft or notes. They do not include techniques, slides or anything changed in a
review, GP5 and ToneLib even out the beats within a bar, and MIDI has no strings or
frets. To share a reviewed song, save the version as a `.basstab` from the player or
with `review export`.

**Back up** a `.basstab` together with the `.basstab.review` folder beside it. Songs
edited from other formats live in the player's `.data/projects`; see its README.

**To go back to ToneLib output**, use `generate --tonelib`, tick **Also create GP5
and ToneLib files** in the desktop app, or run
`python -m bass_transcriber.shell_job ... --mode tonelib_only`. Existing `.song` files
keep working in both programs.

`uv run python scripts/basstab_demo.py <folder>` generates a one-minute project,
music included, that shows every technique and a list of what to look for.

### Windows Explorer right-click menu

Install the menu for your Windows account from this repository (no administrator
rights required):

```powershell
powershell -NoProfile -File .\scripts\windows-context-menu.ps1 install
```

Use this PowerShell wrapper when installing from Codex or another desktop
automation host. It runs registration in the signed-in user's session; calling
the Python installer directly can update an isolated registry view that Explorer
does not use, even when the command succeeds and registry checks pass.

Right-click an MP3, WAV, FLAC, OGG, or M4A file, or a folder containing music,
and choose **Generate bass tablature → Tab Player** or **Debug**. Then choose
the entry for your string count and fingering style, for example
**5-string (BEADG) - Combined**. Each output mode offers **Balanced**,
**Punish open strings**, and **Combined** for both tunings. Generation starts
immediately in a progress window. The string count is included in each entry to
keep the cascade within Explorer's menu-entry limit.

**Tab Player** keeps `<song>.basstab` with the original recording embedded, plus an
isolated bass listening copy named `<song>.bass.stem.mp3`
(192 kbps stereo, approximately 7 MB for five minutes). Open the MP3 separately
to listen to the isolated bass. Intermediate files, including the lossless stem,
are generated in temporary storage and removed afterward.
**Debug** keeps everything: `<song>.basstab`, GP5, editable fingering JSON, raw notes, the separated bass stem, diagnostics, and a copy of the original
music file. Each processing run gets one folder inside this repository's `outputs`
directory, named after the selected file or folder, for example
`outputs/song.4-string.balanced/` or `outputs/Album.4-string.balanced/`.
Repeating a run creates `.2`, `.3`, etc. folders
and preserves previous results. The progress window has an **Open output folder**
button. Closing it during generation minimizes it so the export can finish.
Folder runs process supported files recursively, in relative-path order, one song
at a time. Tracks directly inside the selected folder are saved together in the
run folder. Nested music collections are grouped in matching subfolders, preserving
the original directory structure within that one top-level run folder. Tracks with
the same filename stem but different formats retain their extensions in the output
names (for example, `song.mp3.basstab` and `song.wav.basstab`). Existing outputs
inside the selected tree are skipped. The progress window shows the
current song and overall progress. A failed song does not stop the remaining songs;
the final summary lists failures. Failed folder-run tracks keep a separate
`track.error.txt` in their collection folder; single-file runs use `error.txt`.
**Debug** also retains any intermediate files and diagnostics.

Run the installation command again after updating to refresh an existing menu. A
menu installed before **Tab Player** existed shows **ToneLib Only** instead; its
entries keep working and still create a ToneLib `.song`.

On Windows 11 this registry-based menu is in the classic menu, usually reached
through **Show more options**. Direct integration into the newer menu requires a
packaged shell extension. The menu uses this repository's Python environment;
reinstall it after moving the repository or recreating the environment.
Existing CUDA, FFmpeg, and model-access prerequisites still apply. Explorer jobs
separate bass using BS-RoFormer SW, transcribe it with the large model and
electric-bass conditioning, and apply spectral retrigger cleanup to the bass stem.

Remove the menu with:

```powershell
powershell -NoProfile -File .\scripts\windows-context-menu.ps1 uninstall
```

The PowerShell helper runs a temporary task as the signed-in user and removes it
after installation or removal. This avoids an isolated registry view inherited
from desktop automation hosts, which can otherwise make the menu visible to the
installer but invisible to Explorer. The direct command
`uv run python -m bass_transcriber.context_menu install` remains available when
running from an ordinary terminal outside such an isolated host.

### File-picker window

Open the native file-picker interface with:

```powershell
uv run bass-transcriber-gui
```

Select a music file and destination folder, then choose **Generate fingering
draft**. Each run gets its own song/settings folder inside the selected destination.
The UI runs bass separation and the large-model electric-bass-conditioned pipeline in the
background and writes an editable `<song>.bass.fingering.json`, a reusable
`<song>.bass.raw.notes.json` model artifact, and a machine-readable
`<song>.bass.debug.json` diagnostic log into the selected folder. Open the draft
in your associated JSON editor, change only the desired `string` and `fret`
values, then choose **Validate and create Tab Player project**. Invalid or physically
impossible edits are rejected. An earlier project is never replaced, because it may
have been reviewed: the next one is called `song 2.basstab`.

The debug log is retained on both successful and failed runs and includes
the unfiltered MuScriptor event stream, per-chunk summaries, warnings, stage
timings, settings, environment details, filtering decisions, rhythm output, and
export counts. Temporary WAV and rhythm artifacts are removed after a successful
or failed run. Enable **Also copy the original music file to the output folder**
to keep the original file beside the draft.

To change postprocessing later, select the original music file and destination,
then optionally select an existing `.notes.json` file under **Raw model output**.
Choosing **Generate fingering draft** then skips MuScriptor and reuses those untouched note
events while rerunning rhythm detection, spectral retrigger merging, tuning,
fingering, and comparison preparation. The selected music file is
authoritative, so the original audio path stored inside a moved raw artifact does
not need to remain valid.

**Separate bass before transcription (recommended)** is enabled by default.
Turn it off to use the original full-mix transcription with automatic instrument
classification. The separate **Force electric-bass conditioning without
separation** option is experimental because non-bass parts may be emitted as bass
notes. Separation always selects electric-bass conditioning automatically.

### Bass stem separation

The pinned BS-RoFormer SW six-stem model runs in a separate worker process, which
exits before MuScriptor loads so the two models do not occupy GPU memory together.
The first run downloads approximately 700 MB of weights into the separator's
standard cache (`~/.cache/bs-roformer-infer`). Both checkpoint and configuration
are checked against the tested SHA256 hashes. No song audio is uploaded.

Inference uses the pinned model's original overlapping chunks and fades, with
only the current chunk on the GPU. The decoded recording and bass-only
accumulation buffers stay in CPU RAM; full-length buffers for the other five
stems are omitted. GPU memory therefore stays bounded by the model and chunk
size instead of growing with recording length. CPU RAM and processing time still
grow with duration. The worker log reports completed chunks and an elapsed-time
estimate; provenance records the adapter and peak allocated CUDA memory.

Normal runs retain only `<song>.bass.stem.wav` (44.1 kHz stereo, floating point,
without normalization), a `.separation.json` provenance sidecar and a
`.separation.log`. Rhythm detection, synchronized playback and ToneLib backing
audio continue to use the original recording. Spectral retrigger cleanup uses
the stem. Raw notes preserve the original source plus the transcription audio
path and separator metadata.

Selecting existing raw notes skips both models. A saved stem is reused for
spectral cleanup only when its hash and original-source hash match. If it is
missing or mismatched, cleanup uses the original audio and records a warning in
the debug log. Existing raw-note files without separator metadata still work.
Separation failures stop the run and retain the worker log; they do not silently
fall back to full-mix transcription.

The lower-level CLI retains its existing full-mix default. Enable separation with:

```powershell
uv run bass-transcriber transcribe song.mp3 --model large --separate-bass
```

API callers opt in with `process_song(..., separate_bass=True)`. Desktop and
Explorer runs enable separation by default. The near-silence carryover limitation
in [KNOWN_ISSUES.md](KNOWN_ISSUES.md) remains unchanged.

Enable **Merge false sustained-note retriggers using spectral attack detection**
to inspect contiguous same-pitch sustained notes in a pitch-conditioned
spectrogram. Both fragments must be at least 0.5 seconds long. A boundary with a
fresh bass attack is preserved; a boundary without one is merged into a sustained
note. The desktop checkbox starts on. New transcription, `generate` with a
fresh recording and Explorer jobs also enable cleanup. The debug log records
its decisions under `postprocessing`.

The **Fingering style** selector applies a monophonic-first optimizer after
rhythm quantization. **Balanced** tracks the fretting-hand position separately
from the played fret, uses real elapsed time and rests when pricing shifts, and
keeps exact repeated six-note pitch/rhythm phrases in one consistent fingering.
Open strings do not force the fretting hand back to the nut. Choose **Punish open
strings** for the same ergonomic model with a strong preference for fretted
alternatives.

**Combined** uses the tested combined strategy: the strong open-string preference,
a soft preference for hand positions 5–9, a timing-sensitive cost for large jumps
along one fretted string, and a reward for compact root–fifth–octave shapes.
It can retain a complete low-position shape when entering a higher position is
harder. Shape recognition currently covers consecutive ascending or descending
triples, with no more than one beat of rest between notes; repeated notes and
fills inside a shape are not yet recognized. It is available in the desktop
selector, Explorer menus, and the fingering comparison. The desktop window
and `generate` default to Balanced. The player's New transcription defaults
to Combined.

For CLI exports, select `--fingering-profile combined`. For example:

```powershell
uv run bass-transcriber export gp5 outputs\song.notes.json `
  --rhythm outputs\song.rhythm.json --strings 4 --fingering-profile combined
```

On a five-string bass, all three styles strongly penalize B-string positions from
fret 5 upward, favoring E/A/D/G for notes in their range. The B string remains
available for low notes and for passages or chords where using it higher up
is necessary or avoids a substantially harder movement. Four-string fingering
is unchanged.

After processing completes, choose **Open fingering comparison** to launch the
synchronized perspective-highway view for the retained transcription. Compare
the strategies in the browser, return to the desktop window, select the desired
style from **Selected fingering style**, and choose **Apply selected fingering**.
This regenerates the editable fingering draft from the retained notes and rhythm
grid without running MuScriptor or rhythm detection again. It overwrites manual
draft edits after confirmation. Choose **Validate and create Tab Player project** when
the draft is ready. Tick **Also create GP5 and ToneLib files from the draft**
if you need those formats too.

The **Use 5-string bass** toggle is off by default. It selects BEADG when enabled
and four-string EADG when disabled. In four-string mode, the optimizer cannot
choose the B string; notes below E1 are dropped and listed in the completion
warnings. If model contamination produces a simultaneous group that cannot be
placed on distinct strings, export now keeps the pitch closest to the surrounding
bassline (preferring the lower pitch on a tie), removes the rest of that group,
and reports the exact decision in both the completion warning and debug JSON.

## Fingering strategy debugger

For a controlled hand-position experiment from an existing generated ToneLib
project, without rerunning transcription or re-encoding the embedded audio:

```powershell
uv run python -m bass_transcriber.fingering_experiment "outputs\example.bass.song" `
  "outputs\example-fingering-experiments"
```

The destination must be a new directory. It contains the original placements
and four full-song `.song` examples based on **Punish open strings**: gentle,
medium, and strong attraction toward index-finger positions 5–9, plus medium
attraction with half the base hand-shift weight. A README and comparison JSON
record settings and placements in bars 11–15. The tool supports the application's
simple single-track 4/4 exports and verifies pitches, timing, ties, settings, and
backing audio. These experiments do not change the production styles or defaults.

Add `--suite shapes` for the second comparison: the previous medium setting,
a same-string jump cost, a compact root–fifth–octave reward, both together, and
both with gentler attraction toward the middle of the neck. The README includes
whole-song metrics and placements in bars 11, 13, 23, and 50. Shape recognition
currently covers consecutive ascending or descending triples; fills and repeated
notes inside a shape are not yet recognized.

Compare the three fingering policies and the legacy lowest-fret baseline in
synchronized perspective note highways:

```powershell
uv run bass-transcriber debug fingerings outputs\song.notes.json `
  --rhythm outputs\song.rhythm.json `
  --audio path\to\song.wav
```

The command starts a loopback-only web server, opens the default browser, and
continues until `Ctrl+C` is pressed. All strategy panels share the source-audio
clock. The browser mixes the recording with a lightweight synthesized version
of the quantized bass notes; both levels can be adjusted independently. White
note outlines mark placements that differ from the first profile in the view.
Each highway stacks the bass strings vertically, maps fret position from left to
right, and uses depth for time. The visible fret window pans smoothly toward
upcoming positions so large hand shifts remain readable.

Open strings appear as horizontal bars in their string's color across the current
hand box. Fretted positions start at 1, and open notes do not move the hand box
toward the nut. Backing audio is streamed with byte-range seeking; synthesized
bass notes are scheduled only a short time ahead and released when finished,
keeping playback responsive for full albums.

To compare the exact saved placements in two existing generated ToneLib projects:

```powershell
uv run python -m bass_transcriber.fingering_project_debug `
  outputs\reference.bass.song outputs\alternative.bass.song `
  --reference-label Reference --alternative-label Alternative `
  --session-dir outputs\new-debug-session
```

The session directory must be new. The tool uses the embedded FLAC backing audio
and follows each bar's saved tempo without rerunning transcription or fingering.
It supports standard-tuned, single-track 4/4 exports and requires the projects to
share their score timing, pitches, and settings; placements and titles may differ.

Use `--strings 4` for EADG, `--no-open` to suppress automatic browser launch,
or select a subset and comparison order explicitly:

```powershell
uv run bass-transcriber debug fingerings outputs\song.notes.json `
  --rhythm outputs\song.rhythm.json `
  --profiles balanced avoid_open legacy
```

The source audio defaults to the path recorded in the notes JSON. Pass `--audio`
when that source has moved or when the sidecar was produced by the temporary
end-to-end pipeline.

## Review and AI revision

Native `.basstab` projects support whole-song overhauls and comment passes.
Older generated ToneLib `.song` sessions support comment passes directly.
The player can make a native copy for editing.

- The project is version 1 and is never changed. `<song>.basstab.review` beside it
  holds comments and one small JSON file per revision with every note. There is
  one recording, in the project. A pass can start from any version, so two
  revisions can branch from the same one.
- Every note keeps its exact time unless an edit changes it. Edits name positions
  as `b12:2.5` (bar 12, halfway between beats 2 and 3) or in seconds. Leaving a
  field out keeps it; `"techniques": []` removes techniques and
  `"clear_slide": true` removes a slide.
- Edits can add slap, pop, ghost notes, palm mutes, harmonics, hammer-ons,
  pull-offs and slides. Marking a technique moves no other note. What a player
  asked for is pinned.
- A hammer-on or pull-off is marked on the note the fretting hand sounds and
  leaves the note before it on the same string, which keeps its own attack. In
  the score text it is a lowercase `h` or `p` before the beat, as in
  `2@G:7/0.25[P] h2.25@G:9/0.25`. A revision that leaves such a mark without a
  sound link, for example after moving the note it came from, drops the mark,
  keeps the note and says why. Both notes of the gesture keep their fingering
  when nearby notes are re-fingered.
- A slide can pass points on its way: `1@A:5/1>5@0.5>9` waits half a beat on 5,
  `>7@0.25` arrives early, `>9@0.25>7@0.5` scoops up and back. Points are
  beats after the note's start in the text and shares of the note in the file,
  so they move with a retimed note. In edits they are `slide_path` with times.
- An unpitched ending, `~1`, can follow timed points when the hand holds or
  reaches a fret and then leaves it without landing: `1@E:7/1.5>7@0.5~1` holds
  7 for half a beat, then trails down towards 1, and `>7@0.4>2@1~3` holds 7,
  slides to 2, then trails up towards 3. The trail comes last, takes no `@`,
  and moves away from the last point; that step sets its direction, and the
  player shows an arrow, not a target fret. In edits it is `slide_path` with
  `slide_unpitched_to`. `>7~1`, `~1@0.5` and a trail back to its last point's
  fret are refused with a reason.
- `python -m bass_transcriber.review export "Song.basstab" --version 2 --output
  "Song v2.basstab"` saves a version as a project of its own.
- `import` packages a chart that the Tab Player decoded, such as a Rocksmith
  arrangement, as version 1 of a new project: same times, sustains, techniques and
  full recording, with nothing detected or re-fingered. Authored placements are kept
  when nearby notes change. `migrate` converts a reviewed ToneLib song with all its
  versions, comments and pins, checks the result against the original, and leaves
  the old files as they are. The player chooses the appropriate route when
  making a personal copy.
- `cancel` stops a running pass. Nothing is saved until a pass has finished and its
  result is valid.

### AI Overhaul of a whole song

An overhaul needs no comments. The agent sees the complete score, revises it
and reports changes and uncertainties. It starts from any version of a
`.basstab`. A valid changed score creates a new version. No changes, failure
or cancellation leave the previous versions available.

```powershell
uv run python -m bass_transcriber.review overhaul run "Song.basstab" --version 1 --request "Check the solo"
```

`run` chooses its agent with `--agent`:

- **`astra`** (the default): GPT-6.3 Astra through the Codex CLI, with your ChatGPT
  plan's usage. It works on files in the pass's job folder: the score, a copy of the
  recording, a copy of the stem when available, and the overhaul prompt.
  With Codex code mode it hears
  the excerpts it cuts itself and measures the rest with its own scripts. With
  `--video "cover.mp4"` it also gets a copy of a cover video, as `cover.mp4`, and looks
  at stills it extracts from it; that helps with fingering in tricky passages when the
  cover clearly shows the player's hands. `--video` also takes a link, such as a
  YouTube video: the pass first downloads it into its folder with yt-dlp, at up to
  1080p with the highest frame rate available (H.264 and AAC where they exist). A
  playlist, a live stream or a video over 30 minutes is refused. yt-dlp needs Deno or
  Node.js on the PATH for YouTube, and YouTube changes often: when downloads that used
  to work fail, update it with `uv lock --upgrade-package yt-dlp` and `uv sync`.
  Use a reference copy you have permission to download. The job folder also
  gets `listen.js`, an optional listening helper (see below). The task asks
  Astra to stay under about ten minutes of audio. A session full of audio
  can start compacting without shrinking and use up the plan within minutes. The
  runner reads Codex's session file for progress and stops a running pass
  on detecting compaction. It refuses to publish if it saw no audio input.
  This check cannot establish which parts of each recording Astra heard.
  After the runner exits, or when staging fails, the engine removes the job's
  media copies and audio caches. The scripts in `work/`, report and Codex session ID remain.
  A whole song typically takes 5–10 minutes.
- **`claude`**: Claude Code with your normal Claude usage. Claude gets the notes and
  numbers measured from the stem or recording. No audio or video is sent, so it can
  neither hear nor watch, and `--video` is refused.

Astra needs the Codex CLI on PATH and signed in. `BASS_REVIEW_CODEX` points to a
specific `codex` executable, `BASS_REVIEW_ASTRA_MODEL` and `BASS_REVIEW_ASTRA_EFFORT`
change the model (`gpt-6.3-astra`) and the reasoning effort (Codex's default). Codex
runs with `--approve-for-me` for automatic command review and ignores project
AGENTS.md files. The score, instructions, selected excerpts of the recording
and stem, and any cover stills Astra inspects go to OpenAI. A linked video is
downloaded locally from its site.

**Astra's listening helper.** A path, a file or base64 printed as text does not
reach the model as sound; code mode's `audio()` must receive real WAV bytes.
`review/listen.js`, copied into each Astra job, does this from the code tool
without Python. The task shows how to load it:

```js
store('listen', (await tools.exec_command({cmd: 'Get-Content -Raw listen.js', login: false,
                                           max_output_tokens: 40000})).output);
const listen = eval(load('listen'));  // repeat in each later exec call
await listen('mix', 92.5, 6);                                    // 1:32.5 for 6 s
await listen('bass', '1:32.5', 6, {speed: 0.5, pitch: 'keep'});  // or pitch: 'tape'
```

It reads only `mix.flac` and `bass.wav` in the job folder. One PowerShell
command cuts the excerpt with FFmpeg as 32-bit float and returns it as base64
in pieces of up to 600,000 bytes, under Codex's output limit of about 1 MiB.
The helper checks every exit status, marker and length, and the WAV format,
sample count and values, before it calls `audio()`. Errors are thrown as text.
FFmpeg's messages never go to `audio()`. Sound is mono 24 kHz 16-bit PCM WAV at
the recorded level. If a peak would clip, the whole call is lowered by one
fixed gain to -0.3 dBFS, which keeps its dynamics. There is no compression or
normalization. `gainDb` is optional and gets the same protection. `speed` from 0.25
to 2 uses `pitch: 'keep'` (FFmpeg `atempo`, the default) or `'tape'` (pitch follows
speed). One call returns at most 30 seconds of sound, in parts of up to 12.
Each part follows a text label with the source, recording time range,
clip length, speed, pitch and gain. A silent excerpt (below -80 dBFS) is reported
and not sent. Partial results at the end of the recording are labeled.
Scratch clips go to `work/listen/` and are deleted after each call. The job's
media clean-up removes any that remain. `work/listen-log.jsonl` logs each
request without audio, and `runner.json` summarizes it as `listen_helper`. It
counts what the helper passed to `audio()`. Only `usage.audio_clips`, read from
the Codex session, confirms delivery to the model. The task also states that
the sandbox refused the venv's uv Python launcher in every earlier pass.
Such a command needs Codex's reviewed `require_escalated` path and must not
be retried unchanged. `tests/test_listen.py` runs the helper with real FFmpeg
and stand-ins for code mode. [Three live passes on one excerpt](KNOWN_ISSUES.md#astra-listening-helper-verified-in-three-passes-on-the-same-excerpt)
also verified delivery of normal and slowed clips in Codex CLI 0.179.0.

**Astra's score check.** Each Astra job also gets `check-base.json`, an exact copy
of the starting score: every note with its ID, full-precision times and
player-requested mark, the beats and tuning, and the prefix for new note IDs. It
is written from the score in memory and names no paths. The task asks Astra to
run, in the job folder,

```powershell
& '<transcriber python>' -I -B -m bass_transcriber.review.precheck
```

after editing, repair what it reports and check again, at most three times.
Anything left goes under `uncertain`. The command reads `score.txt` with the same
`read_rewrite(..., complete=True)` call that publishing makes. It writes nothing,
takes no lock and never publishes. It prints `CHECK OK` (exit 0), `CHECK NOT CLEAN`
(exit 1: rejected lines or same-string clashes, whose edits would be lost) or
`CHECK FAILED` (exit 2: nothing would be published, for example a missing bar or an
unreadable `report.json`). Rejected lines show their first problem only. A beat
outside its bar reports the bar's beats, its span in seconds and where the
attack would fall. Restored player-requested notes are listed separately, and
sustains cut by 30 ms or more are advisory. The last line summarizes the changes
that would apply. Publishing still reads the score itself and remains the
authority. The command uses the venv's Python, so it takes the same reviewed
escalation as Astra's other Python commands. Run it yourself on a job folder
with `.venv\Scripts\python.exe -I -B -m bass_transcriber.review.precheck "<job folder>"`.

**Astra's timeline lookups.** `review/timeline.py` answers timing questions from
the same `check-base.json` with the score's own beat grid (`BeatGrid` in
`review/native.py`), so Astra need not count beats across short or uneven bars
itself. It is optional and read-only: it never reads `score.txt`, writes
nothing, takes no lock and calls nothing. The task shows one example; several
queries fit in one command:

```powershell
& '<transcriber python>' -I -B -m bass_transcriber.review.timeline at 243.25 b118:2.28 span 242.54 243.25 notes 242.5 244 near 243.25 bars 117 120
```

- `at POINT ...`: where each point falls, in seconds, `bN:beat` and continuous
  beat (`position_at` and `time_at` in Python).
- `span A B [C D ...]`: seconds and beats between two points, and the bar lines
  crossed (`duration_between`).
- `notes A B`: notes attacked from A up to, not including, B, plus notes attacked
  earlier and still ringing at A (`notes_between`). Each row repeats the bar label
  and token from `score.txt`, then exact start and end, continuous beats and pitch.
  At most 40 attacks per query, never splitting attacks that start together;
  a `TRUNCATED` line gives the query for the rest.
- `near T ...`: notes sounding at T and the attacks at the two nearest times
  on each side, with offsets in milliseconds.
- `bars A [B]`: up to 32 bars, each with its continuous beats and every beat's
  start to the microsecond.

A point is seconds (`243.25`, `243.25s`, `4:03.25`), a bar position
(`b119:1.28`) or a continuous beat (`beat414.28`). Seconds are recording time,
printed to the microsecond. Beat 1 of the continuous count is the first beat
marker; time runs evenly between markers and continues at the first or last
beat's length outside them, as in the score. A `/length` in `score.txt` is a
difference of continuous beats. The `bN:beat` spelling rounds the beat to three
decimals as `score.txt` does, so a time within 0.0005 beats before a bar line
names beat 1 of the next bar. `at bN:x` gives the exact time. When the
whole-song reader would place a new attack written there on an existing attack
or beat marker within 5 ms, or refuse it, the line says so. A position past the
end of its bar is reported as `OUTSIDE`, with the bar's span and where the time
really falls; it is never moved into the bar. In ALL IS VANITY, one-beat bar 118
runs from 242.540 to 243.160 s, so `b118:2.28` is outside and means 243.2496 s,
`b119:1.28`. From 242.540 to 243.250 s is 1.28125 beats. Lookups describe the
starting score, not Astra's edits, and the precheck remains the authority on
what would publish. Prepared folders have no snapshot. `from
bass_transcriber.review.timeline import Timeline` gives the same answers in
Python. `Timeline.load(folder)` reads a job folder.

**Inspect or prepare inputs.** `overhaul inputs "Song.basstab"` lists agents,
detected executables and inputs. It cannot verify sign-in. Omit the project
to see the options for a new transcription.

For an agent in another app, use `overhaul prepare "Song.basstab" --version 1`
with an optional `--request` and `--video`. It writes a local folder with
`prompt.txt`, `mix.flac`, an editable `score.txt` and an untouched
`reference.txt`. The prompt points to an available stem or local video in its
original location. A video link stays a link. Give the agent access to the
folder and media. After it edits the score and writes `report.json`, run
`overhaul publish "<folder>"`.

Both Astra and prepared folders include `beats.txt` when the score has at
least two beats. Each row gives the beat starts in seconds, then `|` and
the end time. Match rows by label. A run of empty bars can share a line in
`score.txt` and still have a row per bar in `beats.txt`. Without bar lines
the rows group four beats. Without a usable beat grid the score uses seconds.
The table describes the existing grid. Editing it has no effect.

In `report.json`, an uncertainty's `time` can be seconds, a clock time such
as `"2:42.5"` or a range such as `"2:30-2:31.5"`. A range links to its start
and keeps the span in the displayed note. To name several places in one
string, separate them with commas, semicolons or `and`. Use a separate
entry per place instead of a JSON array in `time`.

### A new song from a recording

```powershell
uv run python -m bass_transcriber.review transcribe "song.mp3" --output-root outputs --strings 4 --fingering-profile combined --overhaul astra --request "The intro is slapped."
```

This is the engine behind the player's **New transcription**. It separates
the bass, transcribes the stem with MuScriptor Large, detects beats from the
mix, merges likely false retriggers and assigns strings and frets. The new
run folder contains the V1 project, stem, raw notes, draft and debug log.

Choose the target tuning before starting. The draft excludes pitches outside
its range and an overhaul cannot retune it. For four-string drop D, replace
`--strings 4` with `--tuning DADG`. Standard choices are EADG and BEADG.
Drop D keeps notes down to D1 and supports compact octave and root-fifth-octave
shapes at one fret. The AI sees the two D strings as D1 and D2. A run folder
looks like `song.4-string-DADG.combined`. Only this command and the player's
New transcription offer drop D.

`--overhaul astra` or `--overhaul claude` requests the whole-song pass.
`--request` applies only to this pass. A cover requires Astra. The engine
checks the request (up to 4,000 characters), local video path or linked
video metadata before transcription. The actual download runs after V1
exists and can still fail.

The review CLI emits one JSON object per line. `transcribe`, `overhaul run`
and `revise` can emit progress before the final response. `transcribe` also
emits `{"event": "project", "path": "..."}` when V1 is ready. The final
transcription response includes V1 warnings and the optional overhaul result.
On a failed or cancelled overhaul it reports `overhaul_error` and keeps V1.

### How an overhaul becomes a version

Unchanged note text keeps its exact times. Claude returns changed bars.
Astra and prepared folders return the complete score. Every previously
populated bar must be named in a complete score. Use `-` to empty a bar.
An unreadable line normally retains the old bar and appears in
`rejected_lines`. One unreadable line is tolerated. With two or more, the
reader rejects the rewrite if over 10% of submitted lines are unreadable. It also
restores pinned notes, resolves same-string conflicts and can shorten a
sustain at the next attack. A rejected attack outside its bar names the bar's
span and where the attack fell. Astra can see all of this before it finishes
(see Astra's score check). See [known exceptions](KNOWN_ISSUES.md).

Overhaul instructions are separate from comment instructions. Use
`guidance --mode overhaul show|set|reset` with the review CLI.
The default prioritizes a faithful performance and favors playable positions when
fingering is uncertain. For automatic transcriptions the song prompt explains how
MuScriptor's notes became the draft. When a stem is available, it also explains
how separation errors can affect both the stem and the draft. Imported charts
skip this background.

### Astra feedback for developers

Astra can leave a short `feedback` note in `Song.basstab.review/jobs/<job>/report.json`
when a limitation affected its work. To list these notes with their source paths,
give the following command a song library or a single `.review` folder.

```powershell
uv run python -m bass_transcriber.review.feedback "D:\Music"
```

The command only reads local reports. Feedback stays out of the player's musical
review and future prompts. A run that stops before writing a report leaves no note.

### Comment passes and ToneLib sessions

To correct an AI result, pause in the Tab Player, add a comment and choose
**Revise with AI**. This uses Claude even if Astra made the previous version.
The player calls the review CLI in `src/bass_transcriber/review/`. This
example adds a comment to V2 of a native project and runs a revision.

```powershell
uv run python -m bass_transcriber.review status "outputs\run\Song.basstab"
uv run python -m bass_transcriber.review comment add "outputs\run\Song.basstab" `
  --version 2 --time 83.2 --text "the fill before the chorus should be an octave lower"
uv run python -m bass_transcriber.review revise "outputs\run\Song.basstab" --version 2
```

For these commands, `revise` prints progress events before its final JSON result.
`apply --version N --edits edits.json` applies an edit list without AI, which is
useful for scripted corrections and tests.

**Legacy ToneLib sessions.** The same commands accept a generated `.song`
path and an existing version number. The file layout and slot-based timing
below apply to these older sessions. Native versions use seconds and the
[snapshot layout](docs/basstab-format.md#review-versions).

**Supported songs.** Any ToneLib project generated by this application works,
from both **ToneLib Only** and **Debug** runs: a single 4/4 bass track on the
32nd-note grid. The first comment creates the review session. Unsupported
projects, such as projects with dotted notes, tuplets or a second voice, are
rejected before anything is written.

**Where versions go.** A `<song>.review/` folder is created beside the
original `.song`. It contains `session.json`, a notes record per version
(`v1.json`, `v2.json`, ...), the playable projects (`<song>.v2.song`, ...),
one file per comment and a `jobs/` folder. Each job folder holds the prompt,
the tool calls, the streamed Claude transcript and the answer. The original
project and the rest of the run folder are never modified. A version project is
the original archive with only its score XML rebuilt. The embedded backing
audio, its archive entry and ToneLib's filename-hash audio ID are copied byte for
byte. Tied continuations are written with their real fret. Older exports
sometimes wrote fret 0 there; both forms mean the same tie.

**What the AI can change.** Edits are general: add, delete or change a note's
pitch, timing (in 32nd-note slots) or string and fret. There is no catalogue of
error types. Edits name strings by letter (`"A"`) or Guitar Pro number. A
placement the AI sets on purpose, for example "play this on the A string", is
kept: automatic re-fingering never moves it, in this or a later revision. An
edit giving a note's current string and fret keeps that note where it is. In a
chord, notes start together and need separate strings; a placed note keeps its
string and its partners move. A placement that would take a string from a
partner that must stay is rejected, and an edit whose placement does not hold
after re-fingering is reported as failed. Other
notes within one bar of an edit are re-fingered with the run's fingering style,
detected from the fingering draft, debug log or run folder name. Everything
farther away keeps its placement. Versions written before kept placements
existed record only pinned ones. A new attack ends notes still sounding through it, as in generated
scores. Tempo, bar lines and song length never change.

**Requested changes and Claude's own fixes.** One pass does both. Every edit has
an origin. `requested` means a comment asked for it. `own` means Claude decided
it, including applying a comment beyond the place it literally named. Own
fixes are listed in the version's `own_fixes` with where and why. Each change
in `changes` carries its origin. Automatic consequences, such as re-fingered
neighbours, take the origin of the nearest edit and are marked `automatic`.
Requested placements are pinned: only a later comment can change them, and own
edits can never change a note the player pinned. Own placements are kept but not
pinned, so a later edit may move them on purpose.

**Standing instructions.** One global text is sent with every pass, for every
song. It decides how freely Claude fixes things beyond the comments. The default
tells Claude to apply requests wherever they clearly fit, to look through the
whole song for obvious transcription and fingering problems on every pass, and
to do such fixes rather than offer them. The Tab Player's Review panel edits it,
as does the command line:

```powershell
uv run python -m bass_transcriber.review guidance show
uv run python -m bass_transcriber.review guidance set --text "Prefer positions 5-9."
uv run python -m bass_transcriber.review guidance reset
```

It is stored outside the repository, in
`%APPDATA%\bass-transcriber\review-guidance.md`. `BASS_REVIEW_GUIDANCE` points
to another file. Each version records the instructions it was made with.

**How a pass works.** `revise` runs headless Claude Code (`claude -p`) with all
built-in tools disabled. The prompt contains the whole song, one bar per line,
with positions relative to the bar, so a repeated riff reads as near-identical
lines. Claude decides itself which passages a comment refers to, including
inexact repeats such as variations, transpositions and transcription glitches.
The prompt also contains a detailed note list around each comment. A read-only
MCP tool server (`bass_transcriber.review.tools`) supplies only what the prompt
cannot: exact note details for any passage or earlier version, audio evidence,
the model's raw notes (Debug runs only), and a `check_edits` dry run that
validates edits before Claude answers. Tool times are seconds or clock times
such as `"2:42.5"`. `check_edits` stays compact so that a whole edit list fits in
one result: one line per edit, one line per automatic side effect on a note no
edit named, and each changed bar as it would read afterwards. On purpose, no tool makes musical
decisions such as matching repeats; add one only if passes demonstrably need it.
Claude returns structured JSON: a one-line summary, a reply per comment and the
edits. For a change applied in several places, the reply lists the bars it
changed and any similar passages it left alone, with the reason. This project validates the edits and applies them.
An invalid edit is reported and skipped without blocking the others. A pass
that changes nothing writes no version, and its comments stay pending with
Claude's reply, for example a clarifying question. One pass runs per song at a
time. Comments added during a pass wait for the next one.

Audio evidence is a heuristic: onsets and bass-range pitch salience (CQT with
harmonic summation) from at most 15 seconds of the separated stem. Debug runs
keep `<song>.bass.stem.wav` and ToneLib Only runs keep `<song>.bass.stem.mp3`.
Without a stem, the full mix embedded in the project is analysed, which is
weaker. Comments come from browser speech recognition. The prompt asks Claude to
read them as a bassist would and to look at the few seconds before the pause
point first.

**Requirements and settings.** Claude Code must be installed and signed in
(`claude` on PATH). A pass uses the account's normal Claude usage and runs at
`high` effort by default. A pass takes from under a minute for a local fix to a
few minutes for a whole-song request. `BASS_REVIEW_MODEL` sets `--model`.
`BASS_REVIEW_EFFORT` sets `--effort` (for example `xhigh`), or `default` to use
Claude Code's own default.
`BASS_REVIEW_CLAUDE` points to a specific `claude` executable.

**Privacy.** The comment text, the surrounding notes and the numerical evidence
are sent to Anthropic through Claude Code during a pass. Recordings and stems
are never uploaded; only the numbers derived from them are. In the player,
spoken comments go through the browser's speech recognition service. In Chrome
and Edge that service runs online.

### Legacy ToneLib whole-song trial

This older `bass_transcriber.review.overhaul` module reads generated `.song`
projects. For the player's native workflow use [AI Overhaul](#ai-overhaul-of-a-whole-song).

For a hands-on experiment with an agent in a separate chat, prepare a local
folder from the original generated project. Both flags are optional.

```powershell
uv run python -m bass_transcriber.review.overhaul prepare "Song.bass.song" --video "cover.mp4" --prompt "Check the solo."
```

The printed folder under the review session contains a short prompt, a copy of
the embedded mix and an editable V1 score with one line per bar. The prompt
points to the local stem and cover when available. The script runs no model
and uploads nothing. Give the agent access to the folder and media through
a client that can read them. A path alone does not attach media to a model.
Have the agent follow prompt.txt and edit score.txt in place.

```powershell
uv run python -m bass_transcriber.review.overhaul publish "<printed folder>"
```

Publish once per completed trial. This validates the entire score and writes
the next local playable version from V1, keeping pending comments untouched.
An unchanged score creates no version. The agent controls fingering directly.
The original tuning and bar timing stay fixed. Changes are marked as the
agent's own. Notes are matched by onset and string, so moving a note to another
string or time appears as a removal and an addition.
