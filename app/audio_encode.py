"""Codifica o waveform gerado (float32 mono) no formato de resposta pedido
pelo cliente, usando ffmpeg. (Velocidade não entra aqui: o Piper já
controla isso nativamente via length_scale, dentro do model_manager.)
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

MEDIA_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "pcm": "audio/pcm",
}

_FFMPEG_FORMAT = {
    "wav": ["-f", "wav"],
    "mp3": ["-f", "mp3", "-c:a", "libmp3lame"],
    "opus": ["-f", "ogg", "-c:a", "libopus"],
    "aac": ["-f", "adts", "-c:a", "aac"],
    "flac": ["-f", "flac"],
    "pcm": ["-f", "s16le", "-acodec", "pcm_s16le"],
}


def encode(waveform: np.ndarray, sample_rate: int, response_format: str) -> bytes:
    if response_format not in _FFMPEG_FORMAT:
        raise ValueError(f"response_format '{response_format}' não suportado")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as src:
        sf.write(src.name, waveform, sample_rate, format="WAV")
        src_path = src.name

    dst_path = f"{src_path}.{response_format}"
    cmd = (
        ["ffmpeg", "-y", "-loglevel", "error", "-i", src_path]
        + _FFMPEG_FORMAT[response_format]
        + [dst_path]
    )

    try:
        subprocess.run(cmd, check=True)
        return Path(dst_path).read_bytes()
    finally:
        Path(src_path).unlink(missing_ok=True)
        Path(dst_path).unlink(missing_ok=True)
