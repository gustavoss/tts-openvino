"""Carrega vozes Piper (arquivo .onnx pronto) sob demanda e roda a
inferência via OpenVINO -- sem onnxruntime, sem optimum, sem torch.

Fluxo por voice_id (ex: "pt_BR-faber-medium"):
  1. Baixa (ou reaproveita do cache) o .onnx + .onnx.json do Hugging Face.
  2. Importa o grafo ONNX direto no OpenVINO (Core().read_model) -- o
     frontend ONNX do OpenVINO lê o grafo como está, sem precisar de
     conversão prévia via optimum.
  3. Compila pro device configurado (GPU por padrão); se falhar, cai pra
     CPU automaticamente.

Vozes ficam compiladas em memória e são descarregadas após
MODEL_IDLE_TTL_SECONDS de inatividade (0 desativa).
"""
from __future__ import annotations

import logging
import os
import threading
import time

import numpy as np
import openvino as ov

from .phonemizer import phonemes_to_ids, phonemize
from .voice_repository import load_config, resolve_voice_files

logger = logging.getLogger("tts-openvino.model_manager")

DEVICE = os.environ.get("OPENVINO_DEVICE", "GPU")
MODEL_IDLE_TTL = int(os.environ.get("MODEL_IDLE_TTL_SECONDS", "600"))

_core = ov.Core()


class _LoadedVoice:
    def __init__(self, compiled_model, config: dict):
        self.compiled_model = compiled_model
        self.config = config
        self.last_used = time.time()
        self.has_speaker_input = any(
            "sid" in inp.get_names() for inp in compiled_model.inputs
        )


class ModelManager:
    def __init__(self) -> None:
        self._voices: dict[str, _LoadedVoice] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._master_lock = threading.Lock()
        if MODEL_IDLE_TTL > 0:
            threading.Thread(target=self._reaper, daemon=True).start()

    def loaded_ids(self) -> list[str]:
        return list(self._voices.keys())

    def _lock_for(self, voice_id: str) -> threading.Lock:
        with self._master_lock:
            lock = self._locks.get(voice_id)
            if lock is None:
                lock = threading.Lock()
                self._locks[voice_id] = lock
            return lock

    def _get(self, voice_id: str) -> _LoadedVoice:
        entry = self._voices.get(voice_id)
        if entry is not None:
            entry.last_used = time.time()
            return entry

        with self._lock_for(voice_id):
            entry = self._voices.get(voice_id)
            if entry is not None:
                entry.last_used = time.time()
                return entry

            entry = self._load(voice_id)
            self._voices[voice_id] = entry
            return entry

    def _load(self, voice_id: str) -> _LoadedVoice:
        onnx_path, config_path = resolve_voice_files(voice_id)
        config = load_config(config_path)

        logger.info("Importando '%s' no OpenVINO (device %s)", voice_id, DEVICE)
        model = _core.read_model(str(onnx_path))

        try:
            compiled = _core.compile_model(model, DEVICE)
        except Exception:
            if DEVICE.upper() == "CPU":
                raise
            logger.exception(
                "Falha ao compilar '%s' no device '%s'; tentando fallback para CPU",
                voice_id,
                DEVICE,
            )
            compiled = _core.compile_model(model, "CPU")

        return _LoadedVoice(compiled, config)

    def synthesize(
        self,
        voice_id: str,
        text: str,
        speed: float = 1.0,
        speaker_id: int | None = None,
    ) -> tuple[np.ndarray, int]:
        entry = self._get(voice_id)
        config = entry.config
        compiled = entry.compiled_model

        espeak_voice = config["espeak"]["voice"]
        phoneme_id_map = config["phoneme_id_map"]
        sample_rate = config["audio"]["sample_rate"]

        inference_cfg = config.get("inference", {})
        noise_scale = inference_cfg.get("noise_scale", 0.667)
        length_scale = inference_cfg.get("length_scale", 1.0)
        noise_w = inference_cfg.get("noise_w", 0.8)
        # "speed" da API OpenAI é o inverso do length_scale do Piper:
        # speed=2.0 (2x mais rápido) -> length_scale pela metade.
        if speed and speed > 0:
            length_scale = length_scale / speed

        chunks: list[np.ndarray] = []
        for sentence in phonemize(text, espeak_voice):
            ids = phonemes_to_ids(sentence, phoneme_id_map)
            if len(ids) < 3:
                continue

            inputs = {
                "input": np.array([ids], dtype=np.int64),
                "input_lengths": np.array([len(ids)], dtype=np.int64),
                "scales": np.array([noise_scale, length_scale, noise_w], dtype=np.float32),
            }
            if entry.has_speaker_input:
                inputs["sid"] = np.array([speaker_id or 0], dtype=np.int64)

            result = compiled(inputs)
            audio = result[compiled.output(0)]
            chunks.append(np.asarray(audio).squeeze())

        if not chunks:
            raise ValueError("Nenhum fonema reconhecido no texto enviado")

        waveform = np.concatenate(chunks).astype(np.float32)
        return waveform, sample_rate

    def _reaper(self) -> None:
        while True:
            time.sleep(60)
            now = time.time()
            with self._master_lock:
                stale = [k for k, v in self._voices.items() if now - v.last_used > MODEL_IDLE_TTL]
                for k in stale:
                    logger.info("Descarregando voz ociosa: %s", k)
                    del self._voices[k]
