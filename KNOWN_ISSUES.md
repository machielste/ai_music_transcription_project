# Known issues

## Uneven bars in songs whose meter is unknown

**Priority: medium. Status: open. The fix is to map the song's grid properly.**

Found on 2026-12-19 through Astra's feedback, which asked for beat times because
bars were "very short" or reached beat 6 in the time of four.

1. Beat This finds beats and downbeats. MuScriptor's `infer_beats_per_bar` calls the
   meter 4/4 only when at least 90% of the bars (`MIN_METER_AGREEMENT`) span the same
   number of beats. In these songs Beat This often puts a downbeat two beats after
   the previous one, and sometimes adds a beat a fraction of a second after a real
   one. Agreement then falls below 90% and the meter is reported as unknown:
   `rhythm.beats_per_bar` is null in `*.bass.fingering.json` although
   `downbeat_times_seconds` is not empty.
2. With an unknown meter, notes are placed on the original constant-tempo grid
   (`ConstantClock` in `tab/clock.py`). Since the `.basstab` export (2026-12-18) the
   project keeps every detected beat and downbeat exactly as detected
   (`_independent_beats` in `native_score.py`). The repair of missed and spurious
   bar lines, `_regular_bar_lines`, runs only for 4/4, so nothing cleans this grid.

The result is bars of one to seven beats, and beats as short as 0.12 s. In
`10. 浜邊 days`, bar 53 has six beats in 2.44 s, two of them 0.14 s long. In
`1. Premonition Of Summer`, bar 58 is a single beat of 0.12 s.

Measured on 2026-12-19:

| Song | Bars not of four beats | Meter agreement |
|---|---|---|
| 06. ALL IS VANITY | 126 of 251 (98 of two beats, 19 of one) | 0.59 |
| 04. Surf Break | 117 of 147 | 0.76 |
| 1. Premonition Of Summer | 92 of 269 | 0.70 |
| 8. Twilight River | 74 of 177 | not measured |
| 05 - Beat #5 | 65 of 215 | not measured |
| 07. Mrs. Moonlight | 53 of 172 | 0.69 |
| 10. NH-CA's Struttin', 06 - Oshi-Tao-Shitai, 07 – Kiss | 51, 48 and 45 | not measured |
| 10. 浜邊 days | 14 of 99 | 0.88 |

Songs detected as 4/4 (Go Up Stream in drop D, Morning Glory, SHIBUYA, STATION,
Flying, Daylight Of Alamoana, Every Little Thing) have only four-beat bars.

**What it affects.** Note times are seconds, and the grid never moves them. The
grid sets the bar and beat lines that the player draws, and the bar and beat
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

**The real fix.** Map the grid accurately: fit one consistent beat and bar grid to
the recording. That means dropping spurious beats and joining half bars whatever the
meter, while keeping genuinely odd bars. It is not designed yet. Measure a fix
against the table above.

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

Separately, `review transcribe` returns the draft's `warnings` in the final
JSON. The player's `tabplayer/review.py` drops them in `_outcome`. Check the
run's `*.bass.debug.json` for pitches excluded by tuning and pruned chords.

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
