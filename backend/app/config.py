from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_artifacts() -> Path:
    return Path(__file__).resolve().parents[2] / "model_artifacts"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    hf_token: str = ""
    artifacts_dir: Path = _default_artifacts()
    cnn_weights_name: str = "cnn_logmel_state.pt"

    whisper_model: str = "base"
    whisper_device: str | None = None  # e.g. "cuda" or "cpu"; None = auto

    pyannote_model: str = "pyannote/speaker-diarization-3.1"

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def cnn_weights_path(self) -> Path:
        return self.artifacts_dir / self.cnn_weights_name


settings = Settings()
