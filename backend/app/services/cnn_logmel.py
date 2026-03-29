from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)

# Must match training notebook
SR = 16000
FIXED_SEC = 4.0
FIXED_SAMPLES = int(SR * FIXED_SEC)
N_FFT = 1024
HOP_LENGTH = 160
WIN_LENGTH = 400
N_MELS = 80
FMIN = 20
FMAX = 7600

_cnn = None
_device = None


def _build_cnn_class():
    import torch.nn as nn

    class SimpleLogMelCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
            )
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.head = nn.Linear(64, 1)

        def forward(self, x):
            x = self.features(x)
            return self.head(self.pool(x).flatten(1)).squeeze(1)

    return SimpleLogMelCNN


def pad_or_crop(y: np.ndarray, target_len: int) -> np.ndarray:
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")
    elif len(y) > target_len:
        y = y[:target_len]
    return y


def z_norm(y: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return (y - np.mean(y)) / (np.std(y) + eps)


def extract_logmel(y: np.ndarray) -> np.ndarray:
    import librosa

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def _get_cnn():
    global _cnn, _device
    if _cnn is not None and _device is not None:
        return _cnn, _device
    try:
        import torch
    except ImportError:
        logger.warning("torch not installed; CNN inference disabled")
        return None, None

    path = settings.cnn_weights_path
    if not path.is_file():
        logger.info("CNN weights not found at %s", path)
        return None, None

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SimpleLogMelCNN = _build_cnn_class()
    model = SimpleLogMelCNN().to(_device)
    try:
        state = torch.load(path, map_location=_device, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=_device)
    model.load_state_dict(state)
    model.eval()
    _cnn = model
    return _cnn, _device


def predict_fake_probability(audio_path: Path) -> tuple[str, float] | None:
    """
    Returns (label, confidence) where label is synthetic vs authentic
    from CNN prob_fake, or None if model unavailable.
    """
    model, device = _get_cnn()
    if model is None or device is None:
        return None

    import librosa
    import torch

    y, _ = librosa.load(str(audio_path), sr=SR, mono=True)
    y = z_norm(pad_or_crop(y.astype(np.float32), FIXED_SAMPLES))
    x = extract_logmel(y)
    x = (x - x.mean()) / (x.std() + 1e-8)
    t = torch.from_numpy(x).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        logit = model(t)
        prob_fake = float(torch.sigmoid(logit).cpu().item())

    threshold = 0.5
    if prob_fake >= threshold:
        return "synthetic", prob_fake
    return "authentic", 1.0 - prob_fake
