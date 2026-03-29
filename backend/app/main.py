"""
Run from the `backend` directory:

  uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

Environment (optional `.env` in `backend/`):

  HF_TOKEN=...           # Hugging Face token (accept model license on the hub) for pyannote
  WHISPER_MODEL=base     # tiny, base, small, medium, large, etc.
  ARTIFACTS_DIR=...      # defaults to ../model_artifacts from repo root

Whisper uses in-memory audio from librosa, so `ffmpeg` is not required for `/api/analyze`.
Install `ffmpeg` only if you call Whisper with file paths elsewhere. Without HF_TOKEN,
diarization is skipped (single speaker S1).
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.analyze import router as analyze_router
from app.config import settings


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(title="Audio Analysis API", lifespan=lifespan)

origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analyze_router)


@app.get("/health")
async def health():
    return {"status": "ok"}
