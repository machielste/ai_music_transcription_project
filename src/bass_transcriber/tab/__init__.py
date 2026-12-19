"""Bass tablature fingering generation and optimization."""

from bass_transcriber.tab.fingering import (
    BEADG_STRINGS,
    DROP_D_STRINGS,
    EADG_STRINGS,
    FINGERING_PROFILES,
    TUNINGS,
    FingeringCandidate,
    FingeringEvent,
    FingeringProfile,
    generate_candidates,
    optimize_fingering,
    tuning_name,
)
from bass_transcriber.tab.timeline import (
    FingeringTimeline,
    PrunedChord,
    ResolvedTabNote,
    build_fingering_timeline,
    slot_duration_seconds,
    source_aligned_seconds,
)

__all__ = [
    "BEADG_STRINGS",
    "DROP_D_STRINGS",
    "EADG_STRINGS",
    "FINGERING_PROFILES",
    "TUNINGS",
    "FingeringCandidate",
    "FingeringEvent",
    "FingeringProfile",
    "FingeringTimeline",
    "PrunedChord",
    "ResolvedTabNote",
    "build_fingering_timeline",
    "generate_candidates",
    "optimize_fingering",
    "slot_duration_seconds",
    "source_aligned_seconds",
    "tuning_name",
]
