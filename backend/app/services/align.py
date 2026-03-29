from __future__ import annotations

from app.schemas import TranscriptLine


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def speaker_for_interval(
    start: float,
    end: float,
    diar: list[tuple[float, float, str]],
) -> str:
    if not diar:
        return "S1"
    best_spk, best_ov = diar[0][2], -1.0
    for ds, de, spk in diar:
        ov = _overlap(start, end, ds, de)
        if ov > best_ov:
            best_ov, best_spk = ov, spk
    if best_ov <= 0:
        nearest = min(diar, key=lambda x: min(abs(start - x[1]), abs(end - x[0])))
        return nearest[2]
    return best_spk


def build_speaker_id_map(diar: list[tuple[float, float, str]]) -> dict[str, str]:
    raw = sorted({s[2] for s in diar})
    return {r: f"S{i + 1}" for i, r in enumerate(raw)}


def align_transcript(
    whisper_segments: list[dict],
    diar: list[tuple[float, float, str]],
) -> list[TranscriptLine]:
    id_map = build_speaker_id_map(diar) if diar else {}
    lines: list[TranscriptLine] = []
    for seg in whisper_segments:
        text = seg.get("text", "").strip()
        if not text:
            continue
        start = float(seg["start"])
        end = float(seg["end"])
        raw = speaker_for_interval(start, end, diar)
        speaker = id_map.get(raw, "S1")
        lines.append(TranscriptLine(start=start, end=end, speaker=speaker, text=text))
    return lines


def aggregate_speaker_stats(lines: list[TranscriptLine], duration_sec: float) -> tuple[dict[str, int], dict[str, float]]:
    counts: dict[str, int] = {}
    times: dict[str, float] = {}
    for ln in lines:
        counts[ln.speaker] = counts.get(ln.speaker, 0) + 1
        dur = max(0.0, ln.end - ln.start)
        times[ln.speaker] = times.get(ln.speaker, 0.0) + dur
    if not lines and duration_sec > 0:
        counts["S1"] = 0
        times["S1"] = 0.0
    return counts, times
