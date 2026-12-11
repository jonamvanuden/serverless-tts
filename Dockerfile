FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf \
    VOICES_DIR=/voices

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libsndfile1 git \
 && rm -rf /var/lib/apt/lists/*

# CUDA 12.8 build of torch: required for Blackwell (RTX 50xx / PRO 6000), works on older GPUs too
RUN pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
RUN pip install qwen-tts soundfile numpy runpod huggingface_hub

# Bake the model (and its speech tokenizer) into the image: no download at cold start
ARG TTS_MODEL=Qwen/Qwen3-TTS-12Hz-1.7B-Base
ENV TTS_MODEL=${TTS_MODEL}
RUN python -c "from huggingface_hub import snapshot_download as s; s('${TTS_MODEL}'); s('Qwen/Qwen3-TTS-Tokenizer-12Hz')"

# Voices: voices/<name>.wav + voices/<name>.txt (exact transcript). "default" is used when no voice is given.
COPY voices/ /voices/
COPY handler.py /handler.py

CMD ["python", "-u", "/handler.py"]
