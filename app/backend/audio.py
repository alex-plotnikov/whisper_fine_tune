import soundfile as sf
import librosa
import numpy as np


def load_audio(path: str, target_sr: int = 16000) -> np.ndarray:
    audio, sr = sf.read(path)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)

    return audio
