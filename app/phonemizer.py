"""Fonemização via espeak-ng (linha de comando) e conversão pros IDs de
fonema que o grafo ONNX do Piper espera como entrada.

Segue exatamente a convenção do próprio projeto Piper: token de início
'^', token de preenchimento '_' inserido entre cada fonema, token de fim
'$'. Isso não é uma reinvenção -- é o formato que o modelo foi treinado
pra consumir, então precisa bater certinho.
"""
from __future__ import annotations

import subprocess


def phonemize(text: str, espeak_voice: str) -> list[list[str]]:
    """Roda o espeak-ng em modo IPA e devolve uma lista de "frases", cada
    uma como lista de fonemas (o espeak-ng já quebra o texto em frases,
    uma por linha da saída)."""
    result = subprocess.run(
        ["espeak-ng", "-v", espeak_voice, "-q", "--ipa=2", "-x", text],
        capture_output=True,
        text=True,
        check=True,
    )
    out = result.stdout.strip()
    return [list(line.replace("_", " ")) for line in out.split("\n") if line.strip()]


def phonemes_to_ids(phonemes: list[str], phoneme_id_map: dict) -> list[int]:
    ids = [phoneme_id_map["^"][0], phoneme_id_map["_"][0]]
    for p in phonemes:
        if p in phoneme_id_map:
            ids.extend(phoneme_id_map[p])
            ids.append(phoneme_id_map["_"][0])
    ids.append(phoneme_id_map["$"][0])
    return ids
