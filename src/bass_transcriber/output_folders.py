"""Reserve separate output folders for desktop and Explorer runs."""

from pathlib import Path


def create_run_folder(source: Path, output_root: Path, strings: int, profile: str, *,
                      tuning: str | None = None) -> Path:
    """Atomically reserve a folder, keeping earlier runs and concurrent runs intact.

    A tuning other than standard joins the string count, as in ``song.4-string-DADG.combined``.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    source_name = (source.name or "Music") if source.is_dir() else source.stem
    bass = f"{strings}-string"
    if tuning not in (None, "EADG", "BEADG"):
        bass += f"-{tuning}"
    name = f"{source_name}.{bass}.{profile}"
    number = 1
    while True:
        folder = output_root / (name if number == 1 else f"{name}.{number}")
        try:
            folder.mkdir()
        except FileExistsError:
            number += 1
        else:
            return folder
