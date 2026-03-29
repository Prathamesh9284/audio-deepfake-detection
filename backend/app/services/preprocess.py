from pathlib import Path

import librosa
import numpy as np


def load_mono_16k(path: Path | str) -> tuple[np.ndarray, int]:
    y, sr = librosa.load(str(path), sr=16000, mono=True)
    return y.astype(np.float32), int(sr)
