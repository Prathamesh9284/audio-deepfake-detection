import logging
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas import AudioAnalysisResponse
from app.services.analyze_pipeline import run_analysis_sync, save_upload_to_temp

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["analyze"])


@router.post("/analyze", response_model=AudioAnalysisResponse)
async def analyze_audio(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "Missing filename")
    path: Path | None = None
    try:
        path, name = await save_upload_to_temp(file)
        return run_analysis_sync(path, name)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Analyze failed")
        raise HTTPException(500, detail=str(e)) from e
    finally:
        if path is not None:
            path.unlink(missing_ok=True)
