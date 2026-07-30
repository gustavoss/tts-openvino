"""Baixa (sob demanda) os arquivos de uma voz Piper a partir do repositório
oficial no Hugging Face Hub: rhasspy/piper-voices.

Convenção de nomes do próprio projeto Piper:
    <lang>_<PAIS>-<locutor>-<qualidade>          ex: pt_BR-faber-medium
Caminho no repositório:
    {idioma}/{lang}_{PAIS}/{locutor}/{qualidade}/{voice_id}.onnx(.json)
    ex: pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx

Vozes pt_BR conhecidas hoje (ver VOICES.md do projeto Piper — pode ter
mudado, confira https://rhasspy.github.io/piper-samples/ pra lista atual):
  - pt_BR-edresson-low
  - pt_BR-faber-medium
  - pt_BR-jeff-medium

hf_hub_download já cuida do cache: se o arquivo já foi baixado antes, não
baixa de novo — é isso que dá o comportamento de "baixa na 1ª vez, reusa
depois" pedido.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

HF_CACHE_DIR = Path(os.environ.get("HF_HOME", "/data/hf-cache"))
VOICES_REPO = os.environ.get("VOICES_REPO", "rhasspy/piper-voices")

HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)


class InvalidVoiceId(ValueError):
    pass


def _parse_voice_id(voice_id: str) -> tuple[str, str, str, str]:
    parts = voice_id.split("-")
    if len(parts) != 3:
        raise InvalidVoiceId(
            f"'{voice_id}' não parece um voice_id válido do Piper. "
            "Formato esperado: <lang>_<PAIS>-<locutor>-<qualidade>, "
            "ex: pt_BR-faber-medium"
        )
    lang_code, speaker, quality = parts
    lang_family = lang_code.split("_")[0]
    return lang_family, lang_code, speaker, quality


def resolve_voice_files(voice_id: str) -> tuple[Path, Path]:
    """Retorna (onnx_path, config_path) locais, baixando do Hugging Face
    Hub na primeira vez que essa voz for pedida."""
    lang_family, lang_code, speaker, quality = _parse_voice_id(voice_id)
    remote_dir = f"{lang_family}/{lang_code}/{speaker}/{quality}"

    onnx_path = hf_hub_download(
        VOICES_REPO, f"{remote_dir}/{voice_id}.onnx", cache_dir=str(HF_CACHE_DIR)
    )
    config_path = hf_hub_download(
        VOICES_REPO, f"{remote_dir}/{voice_id}.onnx.json", cache_dir=str(HF_CACHE_DIR)
    )
    return Path(onnx_path), Path(config_path)


def load_config(config_path: Path) -> dict:
    with open(config_path, encoding="utf-8") as f:
        return json.load(f)
