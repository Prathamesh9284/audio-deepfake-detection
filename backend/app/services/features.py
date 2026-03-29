from __future__ import annotations

import numpy as np

from app.schemas import ClippingRisk, QualityMetrics, SeriesBundle, SeriesPoint


def _rms_frames(y: np.ndarray, sr: int, hop: int = 400) -> np.ndarray:
    """Short-time RMS for noise heuristic."""
    if len(y) < hop:
        return np.array([float(np.sqrt(np.mean(y**2)))], dtype=np.float64)
    n = 1 + (len(y) - hop) // hop
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        sl = y[i * hop : i * hop + hop]
        out[i] = float(np.sqrt(np.mean(sl**2)))
    return out


def compute_quality(y: np.ndarray, sr: int) -> QualityMetrics:
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak < 0.92:
        clipping_risk: ClippingRisk = "Low"
    elif peak < 0.99:
        clipping_risk = "Medium"
    else:
        clipping_risk = "High"

    rms_f = _rms_frames(y, sr)
    med = float(np.median(rms_f)) if len(rms_f) else 0.0
    if med < 1e-8:
        silence_pct = 100.0
    else:
        silent = np.sum(rms_f < max(med * 0.08, 1e-5))
        silence_pct = 100.0 * float(silent) / max(len(rms_f), 1)

    if len(rms_f) > 1:
        cv = float(np.std(rms_f) / (np.mean(rms_f) + 1e-8))
        noise_level = float(min(1.0, cv / 2.0))
    else:
        noise_level = 0.0

    return QualityMetrics(
        noiseLevel=noise_level,
        silencePct=silence_pct,
        clippingRisk=clipping_risk,
    )


def per_second_rms_silence(y: np.ndarray, sr: int) -> SeriesBundle:
    duration_sec = int(np.ceil(len(y) / sr)) if len(y) else 0
    if duration_sec == 0:
        return SeriesBundle(rms=[], silence=[])

    frame = int(sr)
    rms_vals: list[float] = []
    for t in range(duration_sec):
        sl = y[t * frame : (t + 1) * frame]
        if len(sl) == 0:
            rms_vals.append(0.0)
        else:
            rms_vals.append(float(np.sqrt(np.mean(sl**2))))

    mx = max(rms_vals) if rms_vals else 1.0
    if mx < 1e-8:
        mx = 1.0
    rms_norm = [min(1.0, v / mx) for v in rms_vals]

    med = float(np.median(rms_norm)) if rms_norm else 0.0
    thr = max(med * 0.15, 0.02)

    rms_points = [SeriesPoint(t=t, v=float(v)) for t, v in enumerate(rms_norm)]
    silence_points = [
        SeriesPoint(t=t, v=1.0 if v < thr else 0.0) for t, v in enumerate(rms_norm)
    ]
    return SeriesBundle(rms=rms_points, silence=silence_points)
