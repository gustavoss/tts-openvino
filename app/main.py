import logging
import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .audio_encode import MEDIA_TYPES, encode
from .model_manager import ModelManager

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger("tts-openvino")

# "tts-1" / "tts-1-hd" são os nomes fixos da API oficial da OpenAI. Aqui são
# só apelidos: mapeiam pro voice_id real do Piper (configurável via env).
MODEL_ALIASES = {
    "tts-1": os.environ.get("DEFAULT_VOICE", "pt_BR-faber-medium"),
    "tts-1-hd": os.environ.get("DEFAULT_VOICE", "pt_BR-faber-medium"),
}

app = FastAPI(title="tts-openvino", version="0.2.0")
manager = ModelManager()


class SpeechRequest(BaseModel):
    model: str
    input: str
    voice: Optional[str] = None  # id de locutor, só relevante em vozes multi-speaker
    response_format: str = "mp3"
    speed: float = 1.0


def _resolve_voice_id(model: str) -> str:
    return MODEL_ALIASES.get(model, model)


def _resolve_speaker_id(voice: Optional[str]) -> Optional[int]:
    if not voice:
        return None
    try:
        return int(voice.strip())
    except ValueError:
        return None


@app.post("/v1/audio/speech")
async def speech(req: SpeechRequest):
    if not req.input or not req.input.strip():
        raise HTTPException(status_code=400, detail="Campo 'input' vazio")

    response_format = req.response_format.lower()
    if response_format not in MEDIA_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"response_format '{response_format}' não suportado (use: {', '.join(MEDIA_TYPES)})",
        )

    voice_id = _resolve_voice_id(req.model)
    speaker_id = _resolve_speaker_id(req.voice)

    try:
        waveform, sample_rate = await run_in_threadpool(
            manager.synthesize, voice_id, req.input, req.speed, speaker_id
        )
    except Exception as exc:
        logger.exception("Falha ao gerar áudio com a voz '%s'", voice_id)
        raise HTTPException(
            status_code=400,
            detail=f"Falha ao gerar áudio com a voz '{voice_id}': {exc}",
        )

    try:
        audio_bytes = await run_in_threadpool(encode, waveform, sample_rate, response_format)
    except Exception as exc:
        logger.exception("Falha ao codificar áudio")
        raise HTTPException(status_code=500, detail=f"Falha ao codificar áudio: {exc}")

    return Response(content=audio_bytes, media_type=MEDIA_TYPES[response_format])


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": vid, "object": "model"} for vid in manager.loaded_ids()],
    }


@app.get("/health")
def health():
    from openvino import Core

    core = Core()
    return {
        "status": "ok",
        "available_devices": core.available_devices,
        "configured_device": os.environ.get("OPENVINO_DEVICE", "GPU"),
        "loaded_voices": manager.loaded_ids(),
    }
