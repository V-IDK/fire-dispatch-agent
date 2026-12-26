"""Optional 16kHz mono PCM WAV inspection/preparation and ASR interface hooks."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TARGET_SAMPLE_RATE = 16_000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # 16-bit PCM


@dataclass(frozen=True)
class WavMetadata:
    path: Path
    sample_rate: int
    channels: int
    sample_width: int
    frame_count: int
    duration_seconds: float

    @property
    def is_standard_16k_mono(self) -> bool:
        return (
            self.sample_rate == TARGET_SAMPLE_RATE
            and self.channels == TARGET_CHANNELS
            and self.sample_width == TARGET_SAMPLE_WIDTH
        )


def inspect_wav(wav_path: str | Path) -> WavMetadata:
    """Inspect a PCM WAV file using Python stdlib `wave`."""
    path = Path(wav_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    with wave.open(str(path), "rb") as stream:
        rate = stream.getframerate()
        channels = stream.getnchannels()
        width = stream.getsampwidth()
        frames = stream.getnframes()
    duration = frames / float(rate) if rate > 0 else 0.0
    return WavMetadata(
        path=path,
        sample_rate=rate,
        channels=channels,
        sample_width=width,
        frame_count=frames,
        duration_seconds=round(duration, 3),
    )


def prepare_wav_16k(wav_path: str | Path, output_path: str | Path | None = None) -> WavMetadata:
    """Validate 16kHz mono PCM WAV input; fail explicitly if external resampling is needed."""
    meta = inspect_wav(wav_path)
    if meta.is_standard_16k_mono:
        if output_path is not None:
            dest = Path(output_path).resolve()
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest != meta.path:
                dest.write_bytes(meta.path.read_bytes())
                return inspect_wav(dest)
        return meta
    raise ValueError(
        f"Audio {meta.path.name} is {meta.sample_rate}Hz/{meta.channels}ch/"
        f"{meta.sample_width * 8}bit; resample to 16kHz 16-bit mono PCM before live ASR."
    )


def align_speaker_id(
    start: float,
    end: float,
    speaker_segments: list[tuple[float, float, str]] | None,
) -> str | None:
    """Bind a transcript segment `[start, end]` to the diarization cluster with maximum overlap."""
    if not speaker_segments or end <= start:
        return None
    best_speaker: str | None = None
    best_overlap = 0.0
    for seg_start, seg_end, speaker_id in speaker_segments:
        if not speaker_id:
            continue
        overlap = min(end, float(seg_end)) - max(start, float(seg_start))
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = str(speaker_id)
    return best_speaker


def transcribe_audio_to_task_input(
    wav_path: str | Path,
    *,
    incident_id: str,
    call_id: str,
    asr_backend: str = "none",
    whisper_model: str = "small",
    speaker_segments: list[tuple[float, float, str]] | None = None,
) -> dict[str, Any]:
    """Optional ASR entrypoint (requires `pip install 'fire-dispatch-agent[asr]'`).

    When external diarization spans `speaker_segments=[(start_s, end_s, speaker_id), ...]`
    are supplied, each turn is bound to its maximum-overlap acoustic cluster so downstream
    `infer_speaker_roles` can adjudicate `caller` / `dispatcher` safely. Without diarization,
    `speaker_id` remains `None` and `role` stays `unknown` to preserve same-cluster safety.
    """
    meta = prepare_wav_16k(wav_path)
    if asr_backend == "none":
        raise RuntimeError(
            "Live ASR is disabled (FDA_ASR_BACKEND=none). "
            "Supply a JSON transcript (`task_input.json`) or enable faster-whisper."
        )
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Optional ASR backend 'faster-whisper' is not installed. "
            "Install with: pip install 'fire-dispatch-agent[asr]'"
        ) from exc

    from fire_dispatch_agent.intake.speaker_roles import recompute_task_content_hash

    model = WhisperModel(whisper_model)
    segments, _ = model.transcribe(str(meta.path), language="zh")
    turns = []
    for idx, seg in enumerate(segments, 1):
        text = str(seg.text or "").strip()
        if not text:
            continue
        start_t = round(float(seg.start), 3)
        end_t = round(float(seg.end), 3)
        turns.append(
            {
                "turn_id": f"{call_id}_S{idx:04d}",
                "turn_index": len(turns) + 1,
                "source_segment_index": idx,
                "speaker_id": align_speaker_id(start_t, end_t, speaker_segments),
                "role": "unknown",
                "text": text,
                "start_time": start_t,
                "end_time": end_t,
            }
        )
    if not turns:
        raise ValueError("ASR produced zero non-empty segments")
    task = {
        "schema_version": "A_v2_candidate.1",
        "object_type": "task_input",
        "initial_report_profile": "initial_fields.1",
        "case": {
            "incident_id": incident_id,
            "call_id": call_id,
            "text_version": "pending",
            "content_hash": "0" * 64,
            "cutoff_id": "end",
            "cutoff_turn": len(turns),
        },
        "turns": turns,
    }
    return recompute_task_content_hash(task)
