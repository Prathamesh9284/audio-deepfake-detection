from __future__ import annotations

import logging
import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)

_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is not None:
        return _pipeline
    if not settings.hf_token:
        return None
    try:
        from pyannote.audio import Pipeline

        # huggingface_hub uses `token`; older stacks used `use_auth_token`
        try:
            _pipeline = Pipeline.from_pretrained(
                settings.pyannote_model,
                token=settings.hf_token,
            )
        except TypeError:
            _pipeline = Pipeline.from_pretrained(
                settings.pyannote_model,
                use_auth_token=settings.hf_token,
            )
    except Exception as e:
        logger.warning("pyannote pipeline load failed: %s", e)
        return None
    return _pipeline


def run_diarization(
    waveform: np.ndarray,
    sample_rate: int,
    uri: str = "upload",
) -> list[tuple[float, float, str]]:
    """
    Diarize using in-memory mono float audio (e.g. from librosa).
    Avoids pyannote/torchcodec reading files from disk (often broken without full CUDA/NPP stack).

    Returns list of (start_sec, end_sec, raw_speaker_label).
    """
    pipeline = _get_pipeline()
    if pipeline is None:
        return []

    try:
        import torch

        if torch.cuda.is_available() and hasattr(pipeline, "to"):
            pipeline.to(torch.device("cuda"))
    except Exception:
        pass

    w = np.asarray(waveform, dtype=np.float32).flatten()
    if w.size == 0:
        return []

    try:
        import torch

        # (channel, time) — pyannote convention
        tw = torch.from_numpy(w).unsqueeze(0)
        if torch.cuda.is_available():
            tw = tw.to(torch.device("cuda"))

        audio_file = {
            "uri": uri,
            "waveform": tw,
            "sample_rate": int(sample_rate),
        }
        diarization = pipeline(audio_file)
    except Exception as e:
        logger.warning("pyannote inference failed: %s", e)
        return []

    # pyannote.audio 4.x returns DiarizeOutput; legacy pipelines return Annotation directly.
    if hasattr(diarization, "exclusive_speaker_diarization"):
        annotation = diarization.exclusive_speaker_diarization
    elif hasattr(diarization, "speaker_diarization"):
        annotation = diarization.speaker_diarization
    else:
        annotation = diarization

    segments: list[tuple[float, float, str]] = []
    try:
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            segments.append((float(turn.start), float(turn.end), str(speaker)))
    except Exception as e:
        logger.warning("pyannote itertracks failed: %s", e)
        return []

    segments.sort(key=lambda x: x[0])
    return segments
