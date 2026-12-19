import json
from pathlib import Path

from bass_transcriber.review.feedback import notes


def test_collect_only_developer_notes_from_review_jobs(tmp_path: Path) -> None:
    def report(song: str, job: str, text: str) -> Path:
        path = tmp_path / song / "jobs" / job / "report.json"
        path.parent.mkdir(parents=True)
        path.write_text(text, encoding="utf-8")
        return path

    report("A.review", "old", '{"missing": "stem"}')
    report("A.review", "partial", "{")
    report("A.review", "blank", '{"feedback": " "}')
    report("other", "unrelated", '{"feedback": "ignore"}')
    first = report("A.review", "new", json.dumps({"feedback": " Slide notation. "}))
    second = report("nested/B.review", "new", '{"feedback": "Video drift."}')
    assert list(notes(tmp_path)) == [(first, "Slide notation."), (second, "Video drift.")]
    assert list(notes(tmp_path / "A.review")) == [(first, "Slide notation.")]
