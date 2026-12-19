"""Read optional developer feedback from Astra reports across a song library."""

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path


def notes(root: Path) -> Iterator[tuple[Path, str]]:
    for path in sorted(root.rglob("jobs/*/report.json")):
        if not path.parents[2].name.endswith(".review"):
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as error:
            print(f"Skipping {path}: {error}", file=sys.stderr)
            continue
        feedback = report.get("feedback") if isinstance(report, dict) else None
        if isinstance(feedback, str) and feedback.strip():
            yield path, feedback.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Song library or individual .review folder")
    root = parser.parse_args().folder.resolve()
    if not root.is_dir():
        parser.error(f"No such folder: {root}")
    found = False
    for path, feedback in notes(root):
        found = True
        print(f"{path}\n{feedback}\n")
    if not found:
        print("No Astra feedback found.")


if __name__ == "__main__":
    main()
