# Historical notes on the native project rollout

> **Archived, 18–19 December 2026.** The native rollout and the built-in
> Astra runner are complete. For current commands see the [README](../README.md).
> For engineering guidance see [AGENTS.md](../AGENTS.md) and the
> [format specification](basstab-format.md).

The original workspace plan was `NATIVE_BASS_PLAN.md`. The two repositories
implemented playback, native versions, personal copies, comment revisions and
whole-song passes. The first AI Overhaul integration used a scripted stand-in
for Claude. The audio and video experiments below used prepared folders.
They preceded the built-in Codex runner and the player's New transcription
dialog. The private experiment notebook lives in `astra-runs/` in the workspace.

## Stay listening comparison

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

The comparison with version 3 changes both the model and the available
media. Versions 4 and 5 are a closer comparison of the effect of video.
The bassist found that video helped with fingering in a few places.

The bassist decides by playing along. A lower note count proves nothing. One
measurement exists: of 205 clear attacks in the stem, version 1 has no note for 17,
version 2 for 47 and version 3 for 16. It comes from the stem version 3 was made from, so
it favours that version.

## Other observations at the time

On Fairy Tales, the spread around the stem's attacks was 17.5 ms for native
timing and 19.0 ms for ToneLib. Light smoothing measured 16.9 ms in that
experiment. These observations came from one recording.

On 18 December, 358 transcriber tests and 93 Python and 63 JavaScript player
tests passed. The player's `VALIDATION.md` records the playback checks.
