"""The running pass of a song: its lock, heartbeat, progress, cancellation and end."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from bass_transcriber.review.session import Document, Session, read_json

Progress = Callable[[str], None]
HEARTBEAT_SECONDS = 15
CANCEL_POLL_SECONDS = 0.5


class Cancelled(RuntimeError):
    """The player stopped the pass; nothing was saved."""

    def __init__(self) -> None:
        super().__init__("Cancelled. Nothing was changed.")


class ActiveJob:
    """One pass while it runs. ``cancelled`` is set when the player asks to stop."""

    def __init__(self, session: Session, record: Document, progress: Progress) -> None:
        self.session, self.record, self._progress = session, record, progress
        self.id = str(record["id"])
        self.folder: Path = session.root / "jobs" / self.id
        self.cancelled = threading.Event()

    def report(self, message: str) -> None:
        self.check()
        self.session.update_job(self.record, message=message)
        self._progress(message)

    def check(self) -> None:
        if self.cancelled.is_set() or self.session.cancel_requested(self.record):
            self.cancelled.set()
            raise Cancelled

    def finish(self, outcome: Document) -> Document:
        self.session.update_job(self.record, state="done", message="Finished", result=outcome)
        return outcome

    def runner_details(self) -> Document:
        """What the runner noted about itself, such as the model that answered."""
        path = self.folder / "runner.json"
        return read_json(path) if path.is_file() else {}


@contextmanager
def running_job(session: Session, base_version: int, comments: list[str], progress: Progress,
                *, mode: str = "review") -> Iterator[ActiveJob]:
    """Hold a song's job for a pass, and record how it ended."""
    job = ActiveJob(session, session.begin_job(base_version, comments, mode), progress)
    stop = threading.Event()

    def watch() -> None:
        ticks = 0
        while not stop.wait(CANCEL_POLL_SECONDS):
            if session.cancel_requested(job.record):
                job.cancelled.set()
            ticks += 1
            if ticks % int(HEARTBEAT_SECONDS / CANCEL_POLL_SECONDS) == 0:
                session.update_job(job.record)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        job.folder.mkdir(parents=True, exist_ok=True)
        yield job
    except BaseException as error:
        _stop(stop, watcher)
        if job.cancelled.is_set():  # Stopping a runner can surface as some other error.
            cancelled = error if isinstance(error, Cancelled) else Cancelled()
            session.update_job(job.record, state="cancelled", message=str(cancelled))
            raise cancelled from None
        session.update_job(job.record, state="failed", message=str(error) or type(error).__name__)
        raise
    finally:
        _stop(stop, watcher)


def _stop(stop: threading.Event, watcher: threading.Thread) -> None:
    """End the heartbeat first, so it cannot overwrite the final state."""
    stop.set()
    watcher.join(timeout=5)
