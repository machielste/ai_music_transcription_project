# Next things to look at

Ideas for later work.

## Review mode

Review mode covers the comment, revise and listen loop in the Tab Player, with the
engine in `src/bass_transcriber/review/`. The README section "Review and AI
revision" describes how it works today.

### Done: Claude fixes more than the literal comment

Implemented in one pass. Edits are marked `requested` or `own`. Own fixes are
green in the player and listed under "Fixed on my own". They are not pinned, and
they can never change a note the player pinned. A global standing instruction,
editable in the Review panel, sets how freely Claude works.

Still open:

- **Per-song instructions**, added to the global text, for example "leave the
  slap section alone" for one song only. Store them in the song's review folder
  and record them in each version.
- **Watch quality.** If requested changes get sloppier because a pass also
  cleans up the whole song, split it into "requests first, then cleanup" passes.

### Spectrogram images as a tool

Claude accepts images as input, so it could look at the audio rather than only
read numbers.

- One image of the whole song is too coarse, at roughly 150 ms per pixel.
  Instead, add a tool that renders a window of 8-15 seconds on demand.
- Image content: a bass-range CQT of the stem, with gridlines labelled by note
  name and lines for bars and beats. The current transcription is drawn as boxes
  on top. Claude can then see false positives (a box with no energy), missed notes
  (energy with no box) and octave errors.
- This fits the project's tool principle: it lets Claude perceive something it
  can't otherwise, and leaves the musical decision to Claude.
- Keep `audio_evidence` alongside. Exact pitch is harder to read from an image
  than from its numbers.
- Each image costs about 1-2k tokens. Request windows when needed, not the whole
  song up front.
