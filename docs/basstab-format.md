# The `.basstab` format, schema versions 1 and 2

A `.basstab` file is one bass arrangement together with the recording it belongs
to. The Tab Player plays it without the transcriber, a model or a network
connection. The recording is the clock: every time in the file is in seconds
from the start of the embedded audio. There is no tempo, meter or slot number.
The beat map is a separate set of markers on that same clock.

The transcriber writes the format (`export/basstab.py`, `native_score.py`) and
the player has its own reader (`tabplayer/basstab.py`).
`tests/fixtures/basstab_contract.json` holds valid and invalid examples. It is
the same file in both repositories and both test suites run it, so change the
two copies together.

## Archive

An ordinary ZIP with UTF-8 JSON:

```text
manifest.json         names, tuning, duration and where the other entries are
score.json            beats and notes
audio/original.flac   the recording as FLAC, with no additional ZIP compression
```

The generation pipeline embeds a valid, readable source FLAC byte for byte.
FFmpeg converts other inputs and rewrites a FLAC that fails the initial
recording check when possible. The audio digest covers the embedded FLAC.

Readers look entries up by exact name and ignore all others. They never extract
the archive as a whole. A file is refused when a required entry is missing or
appears twice, when an entry name in the manifest is not a plain relative path,
or when an entry is larger than its limit: 1 MiB for the manifest, 32 MiB for
the score and 1 GiB for the audio.

## `manifest.json`

| Key | Content |
|---|---|
| `format`, `schema_version` | `"basstab"` and `1` or `2` |
| `project_id` | A UUID, new for each new project and kept across its revisions |
| `title`, `arrangement` | Text, not empty |
| `artist`, `album` | Text, may be empty or absent |
| `tuning` | Four or five open MIDI pitches, lowest string first, such as `[23, 28, 33, 38, 43]` |
| `year` | Optional release year, only shown |
| `duration` | Length of the decoded recording in seconds |
| `audio_entry`, `score_entry` | Entry names. The audio must be FLAC |
| `source` | Where the score came from. `kind` is required; see below |

`schema_version` describes the file format. It is unrelated to a song's V1 and
V2, and to the version of the player's chart cache. Readers refuse a version
they do not know and ignore keys they do not know. New information that a player
may safely miss can therefore be added as a new key. Anything that changes how a
note is played, such as a new technique name, needs a new version.

Version 2 adds hammer-ons, pull-offs and slide paths, and nothing else. A writer
uses the oldest version that holds its score, so a project without them stays
version 1 and older players still open it. Readers of version 2 read both. A
version 1 file that uses any of the three is refused.

Points before an unpitched slide (`slide_path` with `slide_unpitched_to`) were
added to version 2 on 20 December 2026, before version 2 was merged or released,
so they did not get a version of their own. The first version 2 readers, at
transcriber 0e026fe and player 4ea10e0 on the `native-legato-slide-paths`
branches, refuse such a note with their "needs a slide_to" message. Projects
written with those readers stay readable, since every rule they followed still
holds.

An exported draft has `kind: "transcription"` and records the SHA-256 of the
draft and the audio, the fingering profile, the beat detector, the onset delay
that was corrected, and `timing`, explained below. It holds no file paths.

## `score.json`

```json
{
  "beats": [{"time": 0.5, "bar": true}, {"time": 1.004, "bar": false}],
  "notes": [
    {"id": "n1", "time": 0.5, "end": 0.83, "string": 1, "fret": 5, "techniques": ["slap"]},
    {"id": "n2", "time": 1.004, "end": 1.5, "string": 2, "fret": 5, "slide_to": 9},
    {"id": "n3", "time": 1.5, "end": 1.6, "string": 2, "fret": 7, "techniques": ["pull_off"]},
    {"id": "n4", "time": 1.6, "end": 2.2, "string": 2, "fret": 7, "slide_to": 7,
     "slide_path": [{"at": 0.25, "fret": 9}, {"at": 0.5, "fret": 7}]},
    {"id": "n5", "time": 2.2, "end": 3.0, "string": 2, "fret": 7, "slide_unpitched_to": 1,
     "slide_path": [{"at": 0.4, "fret": 7}]}
  ]
}
```

The last three notes need version 2. The last one holds fret 7 for 0.32 s, then
trails off down towards fret 1.

**Beats** increase strictly in time and `bar` marks downbeats. The list may be
empty, unevenly spaced, or shorter than the song. The player uses it to draw
beat lines and choose one highway speed at chart load. Review uses it to
translate between musical positions and seconds. Existing notes keep their
stored times.

**Notes**

- `id` is unique text of at most 64 characters. It stays with the note when the
  note's time, string or fret changes.
- `time` and `end` are absolute, at most 24 hours, and written to the microsecond.
  `end` may equal `time` for an imported attack without a sustain. A sustain may
  cross any number of bar lines.
- `string` is the player's lane, from 0 for the lowest string. Guitar Pro numbers
  strings from 1 for the highest: `lane = string_count - gp_string`.
- `fret` is 0 to 36. Pitch follows from the tuning and fret. For a ghost note the
  fret only shows the hand position, and a harmonic's fret is not its pitch.
- `techniques` is a list without repeats from `slap`, `pop`, `ghost`, `harmonic`,
  `pinch_harmonic`, `palm_mute` and `bend`, and in version 2 also `hammer_on`
  and `pull_off`. A bend is only a marker. Readers return them in this order.
- `hammer_on` and `pull_off` mark the destination of a legato gesture: the note
  is sounded by the fretting hand, without a new attack of the picking hand,
  from the note before it on the same string. That note is the source; it keeps
  its own time, fret and techniques, such as a pop. Each note keeps its exact
  start and end, so a chain like pop, hammer-on, pull-off is three notes, and a
  hammer-on may also slide. There is no separate link field: the source is
  always the latest earlier note on that string.
- `slide_to` gives the fret reached at `end`. `slide_unpitched_to` gives the
  direction and approximate extent of a release. Zero is valid for either.
  If an imported note has both, `slide_to` sets the path.
- `slide_path` (version 2) shapes a slide. It lists up to 16 points
  `{"at": fraction, "fret": fret}` that the slide passes on its way to
  `slide_to`. `at` is a share of the note's duration, strictly between 0 and 1
  and increasing. The fret moves in straight lines from `fret` at `time`
  through each point to `slide_to` at `end`, so two points on one fret hold it.
  A slide that waits starts with a point on its own fret, one that arrives
  early ends with a point on `slide_to`, and a scoop may return to its starting
  fret. It is still one attack. Because the points are shares, they keep their
  place when a note is retimed. Without `slide_path`, a slide moves evenly from
  `time` to `end`, as before.
- With `slide_unpitched_to` instead, the points are pitched, as above, and the
  slide trails off after the last one: from that point's fret towards
  `slide_unpitched_to`, which it reaches at `end` only as a direction and an
  approximate extent, not as a pitch. The direction is that last step alone, so
  a slide from 7 down to 2 that trails off towards 3 trails upwards. Without
  points, an unpitched slide trails off from `time`, as in version 1.
  `slide_path` needs `slide_to` or `slide_unpitched_to`. Like any unpitched
  slide, the note has no pitch for a hammer-on or pull-off to leave.
- For no techniques, omit `techniques` or use `[]`. Both readers reject
  `"techniques": null`. A missing slide target or a `null` target means no
  slide of that kind. A present target must be an integer fret. A missing,
  `null` or empty `slide_path` means a straight slide.

The writer orders notes by time, string, fret and id. Readers accept any order.

Notes that this project creates follow stricter rules, so a mistake fails at
export: frets 0 to 24, a positive duration, not both slap and pop, one kind of
slide that goes somewhere (a pitched slide with points may end on its starting
fret, and an unpitched ending moves away from the fret it leaves), and no
overlap on one string. A hammer-on or pull-off needs a source with a
pitch, not a ghost note, a harmonic or an unpitched slide, that started earlier
and ended at most 0.1 s before it. A hammer-on ends above the source's last
fret (its `slide_to`, if it slides) and a pull-off below it, open strings
included. Neither is also slapped, popped, a ghost note or a harmonic, and a note
is not both. Imported charts may break these, so readers do not enforce them.
Review drops a hammer-on or pull-off mark that a revision leaves without a sound
link, says so, and keeps the note.

A note may last longer than the recording. It is kept and the exporter reports
it, because it usually means that the wrong recording was chosen.

## From a fingering draft to seconds

Drafts store notes in slots, eight to a beat. The slots already include the
onset correction, so exporting does not apply it again.

- **`detected-beats`**: the recording has 4/4 downbeats. A slot is placed between
  the detected beats around it, in proportion: the exact inverse of how notes were
  assigned to slots. GP5 and ToneLib can only store one whole-number tempo per
  bar, so they even out the beats within a bar. After the last downbeat the last
  beat's length continues.
  Drafts count one or more lead-in bars before the first downbeat. Those bars
  place the pickup notes but are not detected beats, so they are left out of
  `beats`, which runs from the first to the last detected downbeat. Missed and
  spurious downbeats are repaired as they are for the other formats. A first
  downbeat in the first 50 ms counts as 0:00.
- **`constant-tempo`**: there are no usable 4/4 downbeats. Notes keep the draft's
  single average tempo with slot 0 at 0:00. `beats` holds the detected beats, and
  only detected downbeats are marked. No bars are made up.

## Review versions

The original archive is version 1. Its companion folder
`Song.basstab.review/` contains `session.json` and one full note snapshot
per later version (`v2.json`, `v3.json`, …). Each snapshot identifies its
parent. The player reads the snapshot's notes over the project's recording,
tuning and beats. The review engine also tracks placement and pin flags.

Keep the folder and project together to preserve the history. To share one
version independently, export it as a new `.basstab`. A job's `score.txt`
and optional `beats.txt` are working files outside the archive.

## Writing safely

The exporter decodes the whole FLAC first. It then writes a hidden `.partial`
file beside the destination, reads it back, compares the score and the audio's
digest, and renames it. It never replaces an existing file. A failed export
leaves no project behind.
