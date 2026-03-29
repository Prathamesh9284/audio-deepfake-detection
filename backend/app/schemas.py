from typing import Literal

from pydantic import BaseModel, Field


class SeriesPoint(BaseModel):
    t: int
    v: float


class TranscriptLine(BaseModel):
    start: float
    end: float
    speaker: str
    text: str


ClippingRisk = Literal["Low", "Medium", "High"]


class QualityMetrics(BaseModel):
    noiseLevel: float = Field(ge=0, le=1, description="Heuristic 0–1, higher = noisier")
    silencePct: float = Field(ge=0, le=100)
    clippingRisk: ClippingRisk


class ModelResult(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1)


class SeriesBundle(BaseModel):
    rms: list[SeriesPoint]
    silence: list[SeriesPoint]


class AudioAnalysisResponse(BaseModel):
    filename: str
    durationSec: float
    sampleRate: int
    transcript: list[TranscriptLine]
    speakerCounts: dict[str, int]
    speakerTimeSec: dict[str, float]
    modelResult: ModelResult
    quality: QualityMetrics
    series: SeriesBundle
