# Mesma base do whisper-openvino, por consistência.
FROM openvino/ubuntu22_runtime:2026.0.0

USER root

# espeak-ng -> fonemização de texto (é o que o Piper usa por baixo)
# ffmpeg    -> transcodifica o wav gerado para mp3/opus/aac/flac/pcm
# demais    -> runtime de GPU Intel (Level Zero / OpenCL) para a Iris Xe
RUN apt-get update && apt-get install -y --no-install-recommends \
        espeak-ng \
        ffmpeg \
        wget \
        gnupg2 \
        ca-certificates \
    && wget -qO - https://repositories.intel.com/gpu/intel-graphics.key \
        | gpg --dearmor --output /usr/share/keyrings/intel-graphics.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu jammy client" \
        > /etc/apt/sources.list.d/intel-gpu-jammy.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        ocl-icd-libopencl1 \
        intel-opencl-icd \
        intel-level-zero-gpu \
        level-zero \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Sem torch/optimum aqui: o Piper já é distribuído em ONNX pronto, o
# frontend ONNX do próprio OpenVINO importa o grafo direto, sem conversão.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

ENV HF_HOME=/data/hf-cache \
    OPENVINO_DEVICE=GPU \
    MODEL_IDLE_TTL_SECONDS=600 \
    DEFAULT_VOICE=pt_BR-faber-medium \
    PYTHONUNBUFFERED=1

VOLUME ["/data"]
EXPOSE 4051

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "4051"]
