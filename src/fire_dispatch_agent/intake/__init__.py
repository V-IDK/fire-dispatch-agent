"""Upstream call intake: audio prep, speaker-role guard, open proposal compiler & pipeline."""

from fire_dispatch_agent.intake.audio import (
    WavMetadata,
    align_speaker_id,
    inspect_wav,
    prepare_wav_16k,
    transcribe_audio_to_task_input,
)
from fire_dispatch_agent.intake.pipeline import run_intake_pipeline
from fire_dispatch_agent.intake.proposal import (
    ROWS_SCHEMA,
    bind_registered_roles,
    compile_extract_rows,
    prepare_extraction_input,
    quarantine_observation_targets,
)
from fire_dispatch_agent.intake.speaker_roles import (
    SPEAKER_ROLES_SCHEMA,
    infer_speaker_roles,
    make_role_input,
    recompute_task_content_hash,
    validate_role_evidence,
)

__all__ = [
    "ROWS_SCHEMA",
    "SPEAKER_ROLES_SCHEMA",
    "WavMetadata",
    "align_speaker_id",
    "bind_registered_roles",
    "compile_extract_rows",
    "infer_speaker_roles",
    "inspect_wav",
    "make_role_input",
    "prepare_extraction_input",
    "prepare_wav_16k",
    "quarantine_observation_targets",
    "recompute_task_content_hash",
    "run_intake_pipeline",
    "transcribe_audio_to_task_input",
    "validate_role_evidence",
]
