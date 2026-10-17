from pathlib import Path
from zipfile import ZipFile

import pytest

from bass_transcriber.fingering_project_debug import build_project_comparison


def _project(path: Path, *, alternative: bool = False, tempo: int = 60) -> None:
    string, fret = (3, 5) if alternative else (2, 0)
    xml = f'''<Score><info><name>Example</name></info><BarIndex>
      <Bar tempo="120"><time_sign numerator="4" duration="4"/></Bar>
      <Bar tempo="{tempo}"><time_sign numerator="4" duration="4"/></Bar>
      </BarIndex><Tracks><Track><Strings>
      <String id="1" tuning="43"/><String id="2" tuning="38"/>
      <String id="3" tuning="33"/><String id="4" tuning="28"/></Strings><Bars>
      <Bar><Beat duration="2"/><Beat duration="2">
        <Note string="{string}" fret="{fret}"/></Beat></Bar>
      <Bar><Beat duration="2"><Note string="{string}" fret="0" tied="yes"/></Beat>
        <Beat duration="2"><Note string="{string}" fret="{fret}"/></Beat></Bar>
      </Bars></Track></Tracks></Score>'''
    with ZipFile(path, "w") as archive:
        archive.writestr("the_song.dat", xml.encode() + b"\0")


def test_saved_placements_and_ties_use_each_bars_tempo(tmp_path: Path) -> None:
    reference, alternative = tmp_path / "a.song", tmp_path / "b.song"
    _project(reference)
    _project(alternative, alternative=True)
    document = build_project_comparison(reference, alternative)
    strategies = document["strategies"]
    assert isinstance(strategies, list)
    assert [s["label"] for s in strategies] == ["Combined", "ML-assisted"]
    first, second = (s["notes"] for s in strategies)
    assert len(first) == len(second) == 2
    assert (first[0]["string"], first[0]["fret"]) == (2, 0)
    assert (second[0]["string"], second[0]["fret"]) == (3, 5)
    assert first[0]["pitch"] == second[0]["pitch"] == 38
    assert first[0]["start_seconds"] == second[0]["start_seconds"] == 1.0
    assert first[0]["end_seconds"] == second[0]["end_seconds"] == 4.0
    assert first[1]["end_seconds"] == second[1]["end_seconds"] == 6.0
    assert document["duration_seconds"] == 6.0


def test_comparison_rejects_different_score_timing(tmp_path: Path) -> None:
    reference, alternative = tmp_path / "a.song", tmp_path / "b.song"
    _project(reference)
    _project(alternative, tempo=100)
    with pytest.raises(ValueError, match="differ only"):
        build_project_comparison(reference, alternative)
