# Known issues

## Uneven bars in songs whose meter is unknown

**Priority: medium. Status: open. The fix is to map the song's grid properly.**

Found on 2026-12-19 through Astra's feedback, which asked for beat times because
bars were "very short" or reached beat 6 in the time of four.

1. Beat This finds beats and downbeats. MuScriptor's `infer_beats_per_bar` divides
   each downbeat gap in seconds by the song's median beat interval, rounds and
   ignores results below two. At least 90% of the remaining votes must agree
   on one count (`MIN_METER_AGREEMENT`). A gap can contain extra or missing
   detected beats and still vote for four. If the vote is inconclusive,
   `rhythm.beats_per_bar` is null in `*.bass.fingering.json` although
   `downbeat_times_seconds` is not empty.
2. With an unknown meter, notes are placed on the original constant-tempo grid
   (`ConstantClock` in `tab/clock.py`). Since the `.basstab` export (2026-12-18) the
   project keeps every detected beat and downbeat exactly as detected
   (`_independent_beats` in `native_score.py`). The repair of missed and spurious
   bar lines, `_regular_bar_lines`, runs only for 4/4, so nothing cleans this grid.

Observed spans range from one to twelve beats, with beats as short as 0.12 s. In
`10. 浜邊 days`, bar 53 has six beats in 2.44 s, two of them 0.14 s long. In
`1. Premonition Of Summer`, bar 58 is a single beat of 0.12 s.

Measured on 2026-12-19. Count the detected beats from each exported downbeat
up to the next. Exclude the last open bar. Agreement uses the duration vote
above on the original detections. Twilight River is a separate experiment.

| Song | Bars not of four beats | Meter agreement |
|---|---|---|
| 06. ALL IS VANITY | 126 of 250 (98 of two beats, 19 of one) | 0.59 |
| 04. Surf Break | 117 of 146 (two of twelve beats) | 0.76 (vote for five) |
| 1. Premonition Of Summer | 92 of 268 | 0.70 |
| 8. Twilight River | 74 of 176 | 0.61 |
| 05 - Beat #5 | 65 of 214 | 0.77 |
| 07. Mrs. Moonlight | 53 of 171 | 0.69 |
| 10. NH-CA's Struttin' | 51 of 180 | 0.78 |
| 06 - Oshi-Tao-Shitai | 48 of 218 | 0.85 |
| 07 – Kiss | 45 of 136 | 0.68 |
| 10. 浜邊 days | 14 of 98 | 0.88 |

Songs detected as 4/4 (Go Up Stream in drop D, Morning Glory, SHIBUYA, STATION,
Flying, Daylight Of Alamoana, Every Little Thing) have only four-beat bars
after export. For example, Morning Glory's 109 duration votes all say four,
but 17 original spans contain fewer than four detected beats. `BeatClock`
spaces the inner beats evenly when the count is wrong.

**What it affects.** Once saved, a native score plays notes at absolute times.
During generation, a meter decision can change every onset. With at least two
downbeats, a vote of four switches V1 from `ConstantClock` to `BeatClock`.
The grid also sets the bar and beat lines that the player draws, and the bar and beat
numbers in every review and AI pass: `score.txt`, `beats.txt` and positions such as
`b12:2.5`. The player's `static/timeline.js` computes one travel speed from
the median of beat intervals between 0.125 and 2 seconds. `static/highway.js`
applies that speed at chart load. An irregular grid can change the spacing
of the lines and the song-wide speed, but cannot cause local speed jumps.
The beat table supplied to Astra and prepared folders exposes the current
grid, including irregular beats.

**Avoid these shortcuts:**

- Lowering `MIN_METER_AGREEMENT` or forcing 4/4. `_regular_bar_lines` drops a bar
  line only when it comes less than half a bar after the previous one, so the
  two-beat bars seen here would pass through.
- Working around the grid in AI prompts, or letting passes move bar lines. Passes
  treat tempo and bar lines as fixed, so the grid must be right before they start.

**How to test a repair.** Separate short duplicate detections, changes of pulse
and misplaced downbeats. Check the beat and bar positions against the recording
with note times fixed first. A regular count alone cannot validate a meter.
Then quantify timing changes on saved raw notes, including stable controls.

## Constant-tempo drafts can shift the whole part relative to the first beat

**Open.** `ConstantClock.slot_at` rounds the first beat's distance from zero
to a whole slot, then rounds the note relative to that beat. `seconds_at`
converts the sum back to seconds from zero. The first rounding leaves a fixed
offset on top of each note's quantization. For example, the first beat of
Kiss at 0.100 s maps back about 32 ms early. In 浜邊 days it maps back about
32 ms late. This is separate from MuScriptor's onset delay.

Preserving the first beat's fractional offset reduced the median distance
to isolated stem attacks on six of nine unknown-meter tracks, but increased
it on three. Before changing native timing, compare against onset-corrected
source times, check early pickups and sustains, and keep the original slot
semantics for legacy exports. Existing projects retain their saved times.

## An overhaul could snap a valid attack into the next bar (resolved)

**Status: fixed and verified by replay on 2026-12-19.**

In Premonition of Summer, bar 253 starts at 539.840 s, beat 2 at 540.420 s
and bar 254 at 541.000 s. The submitted position `b253:2.996` means
540.997680 s. The 5 ms tolerance in `review/native.py` snapped the start to
541.000 s. The bar check in `review/rewrite.py` then rejected the entire
four-note line as outside its own bar.

The whole-song reader now keeps the unsnapped onset when snapping would
move it out of the named bar. The bar check still rejects positions outside
that bar. Sustains and comment edits keep their existing timing rules.
Replaying the saved answers recovered only these four notes' edits and left
the other 15 scores identical. Existing published versions are unchanged.

## Rejected lines and automatic changes in whole-song results

**Status: open. Reproduced with synthetic scores on 2026-12-19.**

An unreadable bar normally keeps its old notes. If a valid line in another
bar reuses one of their IDs, `read_rewrite` removes the original occurrence.
Also, two simultaneous attacks on one string can leave only one note and
put a collision message in `rejected_lines`. The player describes every
entry there as an unchanged bar. The engine tracks trimmed sustains during
validation but omits the trim reasons from the published report.

Since 2026-12-20 an Astra pass can run `bass_transcriber.review.precheck` on
its own score before finishing. It lists rejected lines, clashes, restored
notes and material trims separately. Publishing behaves as before.

## Astra's score check caught a sustain trim and rejected lines in live trials

The check repeats ALL IS VANITY's lost edits in bars 118 and 125 with
synthetic one-beat bars. Before and after repair it agrees with the real
publication of a staged job with a mocked Astra, run as the same isolated
`-I -B` command. A read-only replay of the saved whole-song answer reported
exactly those two lines, and the excerpt answer passed. Both matched their
published notes.

On 2026-12-20 Astra ran the check twice during the second live 40.74 s
ALL IS VANITY excerpt trial. The first check accepted every line and warned
that n744 would lose 37 ms at the next attack. Astra shortened the note and
rechecked. The final score published in the isolated project with no trims
or rejected lines. In the third excerpt trial (D), the first check failed
on seven lines. Astra changed the slide endings and rechecked successfully.
That repair lost the distinction between a definite target and a trailing
release, as described below. Claude already has `check_lines`.

Separately, `review transcribe` returns the draft's `warnings` in the final
JSON. The player's `tabplayer/review.py` drops them in `_outcome`. Check the
run's `*.bass.debug.json` for pitches excluded by tuning and pruned chords.

## Astra used its own timing arithmetic in both trials with timeline lookups

In the live ALL IS VANITY excerpt test, Astra found it laborious to count
durations across one- and two-beat bars and asked for a continuous beat index.
`bass_transcriber.review.timeline` now gives each Astra job read-only lookups
from `check-base.json`. With temporary snapshots of the saved V1 projects, it
reported b118 as 242.540-243.160 s and b125 as 246.760-247.060 s. It placed 243.250 s
at b119:1.281 and flagged `b118:2.28` as outside. It measured 1.28125 beats from
242.540 to 243.250 s. It mapped the isolated excerpt's b15 and b22 to the same beats
shifted by 223.1 s, and kept Premonition's `b253:2.996` at 540.997680 s. A
mocked staged job used the lookups, then the precheck, and published the
reported time.

In the 2026-12-20 repeat with the optional tool available, Astra parsed
`beats.txt` and wrote its own Python functions to convert a batch of attack
and end times into score tokens. It still reported extra work on short bars.
In trial D it again converted times from the beat table in Python.
Neither session exercised the timeline module. Its live usability and
effect on effort remain unverified.
The lookups always describe the starting score, not work in progress.

## Hammer-ons, pull-offs and slide paths in the ALL IS VANITY excerpt

Native scores (schema version 2) mark hammer-ons and pull-offs on the note
they arrive at, and pitched slides can pass points that make them wait, arrive
early, hold or turn back (`docs/basstab-format.md`). The score text writes
them as `h` or `p` before the beat and `>fret@beats` points. The ALL IS VANITY
X/Y excerpt is the regression case: Y's G9 at 23.740-23.840 s reads back as a
hammer-on from the popped G7 with exactly those times, and the G9 to G11 slide
near 19.75 s stays one slide. This uses the saved beat grid, not a new pass.

On 2026-12-20, live trial D produced 10 hammer-ons, 3 pull-offs and 15
slides with timed points. It kept the G9 to G11 slide and wrote a pop on
G7 at 23.645 s, a hammer-on to G9 at 23.750 s and a slapped open D at
23.860 s. All hammer-ons and pull-offs survived publication. The example
uses G7 to G9, so that pair alone tells us little about recognition.
The bassist found the technique demo clear at playing speed.

Limits of this first version:

- The source of a hammer-on or pull-off is always the previous note on the same
  string, at most 0.1 s silent before it. A hammer-on from nowhere, a legato move
  to another string and tapping cannot be written.
- A mark that a revision leaves without a sound source is dropped with a report
  (precheck, `check_lines`, `check_edits` and the overhaul result), not refused.
  Contradictory marks such as `h` with `[P]` reject the line or edit.
- One excerpt cannot establish the accuracy of technique choices across songs.
  Claude's use of the new marks remains untested in a live pass.
- Older players refuse version 2 projects and versions that use the new marks,
  with their existing "a newer player may be needed" message. Projects without
  them are still written as version 1. Rocksmith hammer-on and pull-off flags
  are not imported, and GP5, MIDI and ToneLib output never carry them.

### Timed points before an unpitched ending

The first live pass with this notation, ALL IS VANITY D on 2026-12-20, wrote
eight unpitched endings after timed points, such as E7 `>7@0.4333~1`. Precheck
refused 7 of 43 lines, because a ~ ending could not follow points, so Astra
turned every ~ into > and published definite target frets instead. Since the
same day, a slide may hold or reach frets at timed points and then trail off
(`>7@0.375>2@1.0333~3`); the file keeps the points with `slide_unpitched_to`
in version 2, and the player draws an arrow in the direction of the last step.
Offline, the eight endings rebuilt from the saved score pass the precheck, keep
their points through publishing and export, and read back unchanged. The
published D version still has the `>` endings. A separate playback copy
restored the eight releases without changing timing, other notes or audio.
No live pass has yet run with the updated reader.

- Projects with such notes need the current player. Players from the first
  version 2 commit refuse them with "needs a slide_to".
- The trail is drawn straight from its last point to its target fret, so the
  arrow shows a direction and an approximate extent, as before. A hammer-on or
  pull-off cannot leave a note that trails off, since it ends without a pitch.

## Astra listening helper verified in three passes on the same excerpt

On 2026-12-20, Codex CLI 0.179.0 delivered all 13 audio parts from eight
`review/listen.js` calls on an isolated 40.74 s excerpt of ALL IS VANITY.
The session WAVs matched an independent FFmpeg render sample for sample,
including a 12 s part, multi-part requests and both half-speed modes.
The helper's PowerShell and FFmpeg path worked without escalation. The
separate Python analysis still hit a uv launcher permission error before
succeeding through automatic approval review.

In the two repeats, all 13 and 15 delivered parts respectively matched
independent renders. All three trials specifically requested the helper
for the initial audio check. Voluntary use, PowerShell 7,
whole-song efficiency and any musical benefit remain unverified. Keep
`tests/test_listen.py` offline and obtain approval before any further live run.

## Missing five-string choices in the Explorer menu (resolved)

On 2026-10-14, Explorer displayed only **Punish open strings** under
**ToneLib Only → 5-string bass**, despite all three strategy commands being
present in the automation host's registry view. Direct Python installs and their
registry verification ran in an isolated view, so even restarting Explorer did
not apply those updates. The existing `scripts/windows-context-menu.ps1` wrapper
avoids this by registering in a temporary signed-in-user task. Always use that
wrapper when installing from a desktop automation host.

The old cascade contained 18 entries including
submenu headings, and Explorer omitted the last two, consistent with a
16-entry budget for this static cascade.

The installer now puts six choices directly under each output mode, labelled
with their string count, tuning, and strategy. This reduces the cascade to 14
entries. Since 2026-12-18 the output modes are **Tab Player** and **Debug**, for
example **Tab Player → 5-string (BEADG) - Combined**, and the count is still 14.
ToneLib Only no longer has a menu entry.
The command arguments and the five-string B-string penalty are unchanged.
After installation through the PowerShell wrapper, Explorer was visually verified
to display all six choices in both ToneLib Only and Debug. All 40 menu and
fingering tests pass.

## Repeated false notes during near-silent bass passages

**Priority: low. Status: documented; remediation deferred.**

MuScriptor Large with electric-bass conditioning can generate repeated false
notes during near-silent passages in an otherwise accurate separated bass stem.
The user considers this tolerable for the playability of the current output.
Do not add a complex silence detector or change carryover defaults as an
unrelated fix.

Observed on 2026-10-02 in `10. NH-CA's Struttin' (Crossing At Airport)(Sanae)`:

- The BS-RoFormer SW bass stem is nearly silent after approximately 3:22.
- The raw MuScriptor event stream contains 99 G-sharp2 / MIDI 44 note starts
  between 3:20 and 3:35, corresponding to the first fret on the G string.
- Independent inference on the 3:25–3:30 chunk produces zero notes with both
  automatic classification and electric-bass conditioning.
- A diagnostic rerun of the first 215 seconds with `prelude_forcing=False`
  produces zero note starts between 3:20 and 3:35. Earlier predictions also
  change, so this does not establish that disabling carryover globally is safe.

These observations support forced cross-chunk note carryover as a contributor
to the failure. The events are present before quantization and fingering; this
is not an export-only glitch. The public MuScriptor note events do not expose
per-note confidence scores.

Detailed local evidence is retained in the song's `.4-string.balanced` output
folder under `stem-transcription-large-electric-bass/bridge-diagnostics/`, including
`findings.md`, `original-raw-events.csv`, `bridge-analysis.json`, and
`carryover-disabled.json`. Output artifacts are ignored by Git.

On 2026-12-19 a new transcription of the same song (`.4-string.combined`) used bass
separation, electric-bass conditioning and the same MuScriptor 0.3.0, and has no
notes between 3:20 and 3:35. This example no longer reproduces. Whether carryover
still causes false notes in other songs is unknown.

Revisit if the problem becomes common or materially affects usability.
