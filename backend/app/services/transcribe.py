from __future__ import annotations

import logging

import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)

_model = None


def _get_whisper_model():
    global _model
    if _model is not None:
        return _model
    import torch
    import whisper

    device = settings.whisper_device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        _model = whisper.load_model(settings.whisper_model, device=device)
    except Exception as e:
        logger.error("Whisper load failed: %s", e)
        raise
    return _model


def run_whisper(waveform_16k_mono: np.ndarray) -> list[dict]:
    """
    Transcribe mono float32 audio at 16 kHz (same as librosa default load).
    Passes a numpy array into Whisper so subprocess `ffmpeg` is not required.
    """
    model = _get_whisper_model()
    audio = np.asarray(waveform_16k_mono, dtype=np.float32).flatten()
    result = model.transcribe(audio, verbose=False)
    segs = result.get("segments") or []
    out = []
    for s in segs:
        out.append(
            {
                "start": float(s.get("start", 0.0)),
                "end": float(s.get("end", 0.0)),
                "text": str(s.get("text", "")).strip(),
            }
        )
    return out
