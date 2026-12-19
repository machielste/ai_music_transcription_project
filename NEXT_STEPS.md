# Improvement ideas and earlier review experiments

See [known issues](KNOWN_ISSUES.md) for reproducible failures and the
[README](README.md) for current behavior. The ideas below are proposals.

## First playable AI version

1. Cover moves between bars when either the source or destination line
   is unreadable. Replay existing complete scores to detect unrelated changes.
2. Keep draft warnings, rejected locations and material sustain trims visible
   through the player. Exercise the bridge with a fake Astra runner, including
   cancellation after V1 and reopening the latest version.
3. Test native attack timing independently of bar detection. Compare today's
   constant clock, retaining the fractional first-beat offset and preserving
   onset-corrected source times. Include pickups, double stops and sustains.
4. Compare grid candidates against checked passages with short beats, real odd
   bars, pickups and tempo changes. Hold note times fixed, then measure the
   effect of changing clocks when the meter vote crosses 90%.

Judge the first AI version separately from later comment passes. A version
with no comments may still be unjudged. Preserve the selected tuning when
assessing octave adaptations. Get the bassist's approval before any real run.

## Optional comment revisions

Review mode covers the comment, revise and listen loop in the Tab Player, with the
engine in `src/bass_transcriber/review/`. The README section "Review and AI
revision" describes how it works today.

- **Persistent per-song instructions for comment passes.** The current
  `--request` steers one overhaul. A future option could retain a preference
  such as "leave the slap section alone" across later comment passes.
- **Watch quality.** If requested changes get sloppier because a pass also
  cleans up the whole song, split it into "requests first, then cleanup" passes.

### Earlier Claude comment passes

Five passes on three songs (December 2026) showed these problems in their
transcripts; all are fixed:

- Times given as `2:42`, which is not valid JSON, failed. Tools now accept
  quoted clock times as well as seconds.
- `check_edits` returned up to 100k characters for large edit lists, more than
  one tool result holds. Claude then rechecked in batches or not at all. The
  output is now compact.
- Re-fingering around a new edit moved placements an earlier pass had chosen,
  and an edit could not keep a note in place, so Claude deleted and re-added
  notes. Explicit placements are now kept, and an edit with the current string
  and fret keeps a note.
- The bar view wrote `B1@A2` (pitch, then string and fret), and edits needed
  string numbers. One edit used the wrong string number. The view now writes
  `B1@A:2` and edits accept the string letter.

A replay of the Perfect Love Affair pass with these fixes took 7 turns instead
of 12 and one check_edits call instead of five. It found two more problems,
both fixed:

- A clock time arrived with the quotes inside the string (`"\"2:56.5\""`).
  Times now tolerate that.
- Chord string clean-up silently undid placements. In bar 73 an E moved from
  D14 to G9 was put back because a grace D on G7 starts with it, while the edit
  still reported success. Placed notes now keep their string and the partner
  moves; a clash with a partner that must stay is rejected with the reason.

Still open: a deletion re-fingers its neighbours too, although removing a stray
note seldom calls for new fingering. A replay of past jobs with a debrief
question at the end would show what friction remains.

### Untried idea for Claude comment passes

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
