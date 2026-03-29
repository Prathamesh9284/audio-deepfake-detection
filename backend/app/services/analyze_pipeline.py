from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from fastapi import UploadFile

from app.schemas import AudioAnalysisResponse, ModelResult
from app.services.align import aggregate_speaker_stats, align_transcript
from app.services.cnn_logmel import predict_fake_probability
from app.services.diarize import run_diarization
from app.services.features import compute_quality, per_second_rms_silence
from app.services.preprocess import load_mono_16k
from app.services.transcribe import run_whisper

logger = logging.getLogger(__name__)


async def save_upload_to_temp(file: UploadFile) -> tuple[Path, str]:
    suffix = Path(file.filename or "audio").suffix or ".wav"
    fd, name = tempfile.mkstemp(suffix=suffix)
    import os

    os.close(fd)
    path = Path(name)
    content = await file.read()
    path.write_bytes(content)
    return path, file.filename or path.name


def run_analysis_sync(path: Path, filename: str) -> AudioAnalysisResponse:
    y, sr = load_mono_16k(path)
    duration_sec = float(len(y) / sr) if len(y) else 0.0

    diar = run_diarization(y, sr, uri=filename)
    if not diar and duration_sec > 0:
        logger.info("Diarization empty or skipped; using single speaker.")

    try:
        w_segs = run_whisper(y)
    except Exception as e:
        logger.exception("Whisper failed: %s", e)
        raise

    transcript = align_transcript(w_segs, diar)
    speaker_counts, speaker_time_sec = aggregate_speaker_stats(transcript, duration_sec)

    quality = compute_quality(y, sr)
    series = per_second_rms_silence(y, sr)

    cnn_out = predict_fake_probability(path)
    if cnn_out is None:
        model_result = ModelResult(label="unavailable", confidence=0.0)
    else:
        label, conf = cnn_out
        model_result = ModelResult(label=label, confidence=round(conf, 4))

    return AudioAnalysisResponse(
        filename=filename,
        durationSec=round(duration_sec, 3),
        sampleRate=sr,
        transcript=transcript,
        speakerCounts=speaker_counts,
        speakerTimeSec={k: round(v, 2) for k, v in speaker_time_sec.items()},
        modelResult=model_result,
        quality=quality,
        series=series,
    )
