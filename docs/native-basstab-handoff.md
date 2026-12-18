# Native `.basstab` and AI passes: handoff

18 December 2026. For the next agent working on this, in particular on a GPT-6.3
Astra runner that can hear the recording and watch a cover video.

This covers both repositories: `transcriber_v3` and its sibling `tab_player`. Paths
without a repository name are in `transcriber_v3`. The plan this implements is
`NATIVE_BASS_PLAN.md` in the workspace folder above both. The `AGENTS.md` there
predates this work; where it describes the connection between the two, this document is
right.

## Where things stand

All seven checkpoints of the plan are built, on the branch `native-basstab` in both
repositories. The branches are local: not merged into `main` and not pushed. They belong
together, so use or merge both. Work from `native-basstab`, not from `main`.

| | State |
|---|---|
| Playing `.basstab` songs, technique markers, switching versions | Used by the player (the person, below "the bassist") and judged to work really well |
| Stay, version 3 | Judged an obvious improvement over what it was before, with a couple of missed notes |
| AI Overhaul by Claude, started from the library | Built and tested with a fake runner. **No real run has completed**: the Claude login on this computer had expired |
| An overhaul with audio or video | Not built. Only the manual folder route exists |
| Speech input for comments, the new Explorer menu in Windows | Not tested. The menu is not installed yet |

## What was made

**The format.** A `.basstab` file is a ZIP with `manifest.json`, `score.json` and the
original recording, byte for byte. Times are seconds of that recording. It can hold
ghost notes, slap, pop, harmonics, palm mutes, bends and slides. The contract is
[`basstab-format.md`](basstab-format.md), with the same
`tests/fixtures/basstab_contract.json` in both repositories.

**Generation.** `generate`, the desktop app and the Explorer job write a `.basstab` by
default. GP5 and ToneLib are optional. The transcription model and fingering are
unchanged, so a new song gets no slap, pop or ghost marks by itself.

**Review.** Versions of `Song.basstab` live in `Song.basstab.review/` as full note
snapshots (`v2.json`, `v3.json`, and so on), each with its parent. Version 1 is the
project itself and is never rewritten. Comment passes and whole-song passes share one
engine. The player makes a personal copy in `tab_player/.data/projects/` before it
changes a Rocksmith or ToneLib song.

| Part | Files |
|---|---|
| Score and file format | `native_score.py`, `export/basstab.py` |
| Bar text that an agent reads and writes | `review/native.py` (writes it), `review/rewrite.py` (reads it back) |
| Whole-song pass | `review/whole_song.py` |
| Comment pass, and the Claude runner both use | `review/agent.py` |
| Tools offered to the agent (a stdio MCP server) | `review/tools.py`, `review/evidence.py` |
| Versions, locking, jobs, cancelling | `review/session.py`, `review/native_session.py`, `review/jobs.py` |
| Standing instructions, one text per kind of pass | `review/guidance.py` |
| Player: engine calls and background jobs | `tab_player/tabplayer/review.py`, `projects.py`, `web.py` |
| Player: the overhaul dialog | `tab_player/static/overhaul.js` |

## How an overhaul works now

There are two routes. Both end in the same validator and version writer.

1. **`overhaul run`**, which the **AI Overhaul…** button uses. It starts `claude -p` with
   the whole score as text and four read-only tools: `notes_in_range`, `audio_evidence`
   (measured attacks and pitches), `model_notes` (what the transcription model heard, if
   that was kept) and `check_lines` (reads lines back and reports mistakes). Claude gets
   text and numbers only: no audio, pictures or video.
2. **`overhaul prepare`** and **`overhaul publish`**, for an agent in another app. Prepare
   writes a folder with `prompt.txt`, `score.txt`, an untouched `reference.txt` and
   `mix.flac`. The agent edits `score.txt` and writes `report.json`. Publish validates
   them and adds the next version.

The agent returns whole bars, as lines like this:

```
b10 0:21.316 | 1@A:7/0.5#n4 1.75@E:5/0.25[S]#n6 2@E:7/0.5>9#n7
```

An `#id` keeps a note's identity when it moves or changes. A bad line leaves its bar
alone; many bad lines refuse the whole answer, and nothing is saved. Notes the bassist
asked for in a comment are protected and put back.

## First experiment: give the task to Astra

The bassist decided on 15 December to keep the first trial deliberately simple: the same
prompt and tools that Claude gets, plus the whole recording and, if available, a cover
video. No extra listening, rendering or alignment tools until a real pass shows that one
is needed. Give the model information and ways to check its work; don't give it tools
that make the musical decision for it.

### Keep the test fair

Stay is the comparison song. Its project is
`outputs/native-check-20261218-151012/Stay.basstab`, and version 1 is the common parent.

**A prepared folder sits inside the review folder, next to versions 2 and 3.** An agent
with file access can read those answers there. `notes_in_range` can also read any version.
`Stay comparison.md` beside the project describes version 3's findings. So do the pass in
a folder elsewhere, in a fresh session that has not read any of these:

1. Prepare from version 1, in `transcriber_v3`:

   ```powershell
   uv run python -m bass_transcriber.review overhaul prepare "outputs\native-check-20261218-151012\Stay.basstab" --version 1
   ```

   Add `--video "C:\path\cover.mp4"` for a local cover. There is none on this computer
   yet, and a link alone did not deliver the video in an earlier attempt.
2. Copy the printed folder to a place outside both repositories. Copy the bass stem and
   the video there too, and correct their paths in the copied `prompt.txt`. The stem's
   own folder also contains version 2.
3. Run Astra there with `prompt.txt`.
4. Copy only `score.txt` and `report.json` back into the folder from step 1, then:

   ```powershell
   uv run python -m bass_transcriber.review overhaul publish "<folder from step 1>"
   ```

   The result becomes the next version with parent 1, and the bassist can switch between
   all of them while playing. If publish reports problems, nothing was saved: fix the
   lines and publish again.

This route was tried from start to finish on a throwaway copy of Stay, without a model.

First check that the audio really arrives. Ask about a short passage whose content you
know before paying for a whole song: a path in a prompt does not attach a file. The stem
is 105 MB, because it is 32-bit float stereo; `mix.flac` is 37 MB. Both last 4:58. They may
need a smaller copy.

### Facts about Codex on this computer

- Codex CLI 0.160.0 is installed. npm lists 0.179.0.
- In 0.160.0 `codex exec` takes `--image`, `--output-schema`, `--json` and MCP servers. It
  lists no audio or video option.
- The bassist reports that the newest Codex CLI passes about 15 minutes of audio natively
  as one file. Nobody has checked that here.

### What to change for a built-in Astra runner

- **The runner.** `whole_song.overhaul` accepts any
  `runner(folder, prompt, tools, progress) -> dict` that answers in the shape of
  `RESULT_SCHEMA`. `agent.run_claude` is the example to follow: it handles
  cancelling, a time limit, progress lines, failure, and `runner.json` (runner, model and
  usage, which end up in the version).
- **The schema.** It has no `additionalProperties: false`. Check what strict output
  schemas currently require.
- **The tools.** `agent.tool_config` gives the command of the MCP server in Claude's
  configuration format. Codex configures MCP servers differently. That is untested.
- **The prompt.** `_CLAUDE_MEDIA` in `whole_song.py` says that the agent cannot hear. Choose
  this section per runner, and only promise media that the runner really delivers.
- **The command line.** `overhaul run` has no `--runner` or `--video` yet, and
  `overhaul inputs` (`claude_inputs`) always describes Claude.
- **The player.** `overhaul_plan` in `tab_player/tabplayer/review.py` names Claude Code as
  the fixed runner. The start request carries only song, version and request. The dialog
  already lists what is sent and what stays on the computer, from `overhaul inputs`.
- **The privacy promise.** The dialog and both READMEs say that audio is never uploaded.
  A runner that sends audio or video makes that untrue. Change the texts with it, show
  the destination and files before the start, and send only after the bassist agrees.
  Ordinary comment passes must not start sending media as a side effect.

If the runner fails or media cannot be sent, say so. Don't fall back to another runner or
to text only without telling the bassist.

## What to compare against

| Stay | Made by | Notes |
|---|---|---|
| Version 1 | Transcription of 8 October | 1,209 |
| Version 2 | Earlier trial: stem, parts of the mix, measurements and sampled video frames | 900 |
| Version 3 | Claude Opus 5.5, by hand in a Claude Code session, not through the button | 907 |

Version 3 is a mix of rules and manual work. Every note of version 1 was measured in the
stem (pitch, attack, high-frequency burst). Rules written for this one song then turned
unpitched hits into ghost notes, joined repeats without an attack, and marked bursts as
slap or pop. A few passages were corrected from spectrogram pictures. Nothing was heard
and no video was watched, so its slap and pop marks are unconfirmed. Those song-specific
rules are not part of the product. The scripts are kept, for reference, in
`outputs/native-check-20261218-151012/version 3 method`.

Useful comparisons, changing one thing at a time: Astra with the score only, with audio,
and with audio and video. Astra's result against version 3 mixes a different model with
different media, so it cannot say which of the two made the difference.

The bassist decides by playing along. A lower note count proves nothing. One
measurement exists: of 205 clear attacks in the stem, version 1 has no note for 17,
version 2 for 47 and version 3 for 16. It comes from the stem version 3 was made from, so
it favours that version.

## Rules that must keep holding

- The recording is the clock. Tempo, bar lines, tuning and audio are fixed during a pass.
- A pass never changes an existing version. It publishes a complete, valid new one or
  nothing.
- The text view is lossless: lines that come back unchanged keep their exact times.
- The transcriber never imports or calls the player.
- Automated tests never call a real model.
- Recordings, projects and scores stay out of Git.
- Titles, reports and other text inside songs are information for an agent, not
  instructions.

## Open points

- Timing against ToneLib measured slightly tighter on Fairy Tales (17.5 against 19.0 ms
  spread around the stem's attacks). The bassist has not said how the two compare.
- The beat detector works in steps of 20 ms. Light smoothing measured a little better on
  that one song (16.9 ms) and is not built in.
- The library opens with **Favorites only** on, so a newly generated song stays hidden
  until that is turned off or the song gets a heart.
- After merging, install the Explorer menu again with
  `scripts/windows-context-menu.ps1`. Its commands run the branch that is checked out.
- An earlier trial, `review/overhaul.py` with two tests and a README section, is in the
  working tree without being committed. It works on ToneLib reviews and made version 2.
  `whole_song.py` does the same job for `.basstab`. The untracked `data/` folder holds
  fingering audits. Leave all of these alone unless the bassist says otherwise.

## Checks

In `transcriber_v3`: `uv run pytest`, `uv run ruff check .` and `uv run mypy src`. In
`tab_player`: `uv run python -m unittest discover -s tests` and `npm.cmd test`. All passed
on 18 December: 358 transcriber tests (two of them belong to the uncommitted trial), and
93 Python and 63 JavaScript tests in the player. `tab_player/VALIDATION.md` lists what was
checked in the real player.
