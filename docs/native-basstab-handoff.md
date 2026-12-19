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
   writes a folder with `prompt.txt`, `score.txt`, an untouched `reference.txt`,
   `beats.txt` (when each beat falls, in seconds) and `mix.flac`. The agent edits `score.txt` and writes `report.json`. Publish validates
   them and adds the next version.

The agent returns whole bars, as lines like this:

```
b10 0:21.316 | 1@A:7/0.5#n4 1.75@E:5/0.25[S]#n6 2@E:7/0.5>9#n7
```

An `#id` keeps a note's identity when it moves or changes. A bad line leaves its bar
alone; many bad lines refuse the whole answer, and nothing is saved. Notes the bassist
asked for in a comment are protected and put back.

## Astra passes (experiments)

Since 18 December, GPT-6.3 Astra has made whole-song passes through `overhaul prepare`
and `overhaul publish`, run by hand from a Claude Code session: Stay versions 4 and 5,
Fairy Tales versions 2 and 3, Twilight River version 2. The run records, the step-by-step
runbook and the findings are kept outside both repositories, in the workspace's
`astra-runs` folder, which is not versioned.

Since 19 December the runner is built in: `review/astra.py`, used by
`overhaul run --agent astra` and by `transcribe --overhaul astra` (the player's
**New transcription**). It follows what the experiments below established. Unlike the
experiments, a built-in pass works in the song's own `jobs` folder, because in normal use
earlier versions are information rather than answers to hide. The facts behind it:

- **Keep the test fair.** A prepared folder sits inside the review folder, next to the
  other versions, and the stem's own folder holds earlier answers too. Run the agent on a
  copy elsewhere that holds only `prompt.txt`, `score.txt`, `reference.txt`, `beats.txt`, the mix and
  the stem (and a cover video, if any), with their paths corrected in the prompt.
- **Audio reaches Astra only through Codex code mode.** `codex exec --enable code_mode`
  gives an `exec` tool whose `audio()` helper sends clips as audio input. A path in a
  prompt attaches nothing, and base64 printed in a shell is read as text: one pass made
  that way only looked as if it had listened. `codex exec` 0.179.0 has no audio flag.
- **Audio accumulates.** Every clip stays in the session. Once a session holds a lot of
  audio (the loop began somewhere before about 1,400 s, and about 740 s was fine), Codex
  compacts without shrinking anything, repeats, and loses its prompt cache each time.
  `model_auto_compact_token_limit` does not prevent this. Keep a session to about ten
  minutes of audio.
- `--approve-for-me` routes approvals to Codex's automatic reviewer. Don't use
  `--ephemeral`: the session file is the only record of what reached the model.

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
- **The command line.** `overhaul run` has no `--runner` (`--video`, for Astra only,
  came on 19 December), and
  `overhaul inputs` (`claude_inputs`) always describes Claude.
- **The player.** `overhaul_plan` in `tab_player/tabplayer/review.py` names Claude Code as
  the fixed runner. The start request carries only song, version and request. The dialog
  already lists what is sent and what stays on the computer, from `overhaul inputs`.
- **The privacy promise.** The dialog and both READMEs say that audio is never uploaded.
  A runner that sends audio or video makes that untrue. Change the texts with it, show
  the destination and files before the start, and send only after the bassist agrees.
  Ordinary comment passes must not start sending media as a side effect.

- **Media and its limit.** Hearing needs code mode's `audio()` helper or an equivalent,
  and the runner should watch for compaction and stop, or keep each session's listening
  under the limit above.

If the runner fails or media cannot be sent, say so. Don't fall back to another runner or
to text only without telling the bassist.

## What to compare against

| Stay | Made by | Notes |
|---|---|---|
| Version 1 | Transcription of 8 October | 1,209 |
| Version 2 | Earlier trial: stem, parts of the mix, measurements and sampled video frames | 900 |
| Version 3 | Claude Opus 5.5, by hand in a Claude Code session, not through the button | 907 |
| Version 4 | Astra from version 1: mix, stem and cover video. About 95% accurate to the bassist | 906 |
| Version 5 | Astra from version 1: the same task without the video | 929 |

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
- `review/overhaul.py` is the earlier trial that made version 2. It works on ToneLib
  reviews only, and the player does not use it. `whole_song.py` does the same job for
  `.basstab`, so build on that one.
- The untracked `data/` folder holds fingering audits. Leave it alone unless the bassist
  says otherwise.

## Checks

In `transcriber_v3`: `uv run pytest`, `uv run ruff check .` and `uv run mypy src`. In
`tab_player`: `uv run python -m unittest discover -s tests` and `npm.cmd test`. All passed
on 18 December: 358 transcriber tests, and 93 Python and 63 JavaScript tests in the
player. `tab_player/VALIDATION.md` lists what was checked in the real player.
