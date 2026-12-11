"""RunPod serverless worker: text in, cloned-voice WAV out (Qwen3-TTS 1.7B Base).

Works exactly like the voice-clone tab of the official Qwen3-TTS Gradio demo:
one generate_voice_clone call with the full text, reference audio + reference text,
x_vector_only_mode=False, max_new_tokens=2048, bf16, sdpa. No chunking.

Input (job["input"]):
  text          str  required  text to speak (whole text in one call, like the demo)
  language      str  optional  "English" (default), "German", ... (no Dutch)
  voice         str  optional  voice in VOICES_DIR (default "default"): <name>.wav + <name>.txt
  ref_audio     str  optional  override: URL or base64 of a reference wav
  ref_text      str  optional  transcript of ref_audio (required with ref_audio)
  pad_start_ms  int  optional  silence added before the speech (default 0 = demo output)
  pad_end_ms    int  optional  silence added after the speech (default 0 = demo output)

Output: audio_base64, sample_rate, duration_seconds, timing
"""
import base64
import io
import os
import re
import time
import urllib.request

import numpy as np
import soundfile as sf

MODEL_ID = os.getenv("TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
VOICES_DIR = os.getenv("VOICES_DIR", "/voices")
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "2048"))  # demo value

_model = None
_voice_cache = {}


def get_model():
    global _model
    if _model is None:
        import torch
        from qwen_tts import Qwen3TTSModel

        t0 = time.time()
        _model = Qwen3TTSModel.from_pretrained(
            MODEL_ID,
            device_map="cuda",
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        print(f"[tts] model {MODEL_ID} loaded in {time.time() - t0:.1f}s", flush=True)
    return _model


def _normalize_audio(data, sr):
    """Same as the demo's _normalize_audio: float32, mono, scaled to [-1, 1], clipped."""
    y = np.asarray(data)
    if np.issubdtype(y.dtype, np.integer):
        y = y.astype(np.float32) / np.iinfo(y.dtype).max
    y = y.astype(np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    peak = float(np.abs(y).max()) if y.size else 0.0
    if peak > 1.0:
        y = y / peak
    return np.clip(y, -1.0, 1.0), int(sr)


def _read_audio_bytes(raw):
    data, sr = sf.read(io.BytesIO(raw), always_2d=False)
    return _normalize_audio(data, sr)


def resolve_voice(job_input):
    """Returns ((audio_array, sr), ref_text), cached per voice."""
    ref_audio = job_input.get("ref_audio")
    if ref_audio:
        ref_text = job_input.get("ref_text")
        if not ref_text:
            raise ValueError("ref_text is required when ref_audio is given")
        if re.match(r"^https?://", ref_audio):
            with urllib.request.urlopen(ref_audio, timeout=30) as r:
                raw = r.read()
        else:
            raw = base64.b64decode(ref_audio.split(",", 1)[-1])
        return _read_audio_bytes(raw), ref_text.strip()

    name = job_input.get("voice", "default")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"invalid voice name: {name!r}")
    if name not in _voice_cache:
        wav = os.path.join(VOICES_DIR, f"{name}.wav")
        txt = os.path.join(VOICES_DIR, f"{name}.txt")
        if not (os.path.isfile(wav) and os.path.isfile(txt)):
            raise ValueError(f"voice '{name}' not found: need {wav} and {txt}")
        data, sr = sf.read(wav, always_2d=False)
        with open(txt, encoding="utf-8") as f:
            _voice_cache[name] = (_normalize_audio(data, sr), f.read().strip())
    return _voice_cache[name]


def _to_numpy(w):
    if hasattr(w, "detach"):
        w = w.detach().float().cpu().numpy()
    return np.asarray(w, dtype=np.float32).reshape(-1)


def synthesize(job_input):
    text = job_input.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("'text' is required")
    language = job_input.get("language", "English")
    pad_start = max(0, int(job_input.get("pad_start_ms", 0)))
    pad_end = max(0, int(job_input.get("pad_end_ms", 0)))

    t0 = time.time()
    model = get_model()
    audio_tuple, ref_text = resolve_voice(job_input)
    t_prep = time.time() - t0

    # Identical to the demo's voice-clone call
    t1 = time.time()
    wavs, sr = model.generate_voice_clone(
        text=text.strip(),
        language=language,
        ref_audio=audio_tuple,
        ref_text=ref_text or None,
        x_vector_only_mode=False,
        max_new_tokens=MAX_NEW_TOKENS,
    )
    t_gen = time.time() - t1

    audio = _to_numpy(wavs[0])
    if pad_start or pad_end:
        audio = np.concatenate([
            np.zeros(int(sr * pad_start / 1000), np.float32),
            audio,
            np.zeros(int(sr * pad_end / 1000), np.float32),
        ])

    buf = io.BytesIO()
    sf.write(buf, np.clip(audio, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    return {
        "audio_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "sample_rate": int(sr),
        "duration_seconds": round(len(audio) / sr, 3),
        "timing": {"prepare_s": round(t_prep, 2), "generate_s": round(t_gen, 2)},
    }


def handler(job):
    try:
        return synthesize(job.get("input") or {})
    except ValueError as e:
        return {"error": str(e)}


if __name__ == "__main__":
    import runpod

    get_model()  # load during cold start, before the first job
    runpod.serverless.start({"handler": handler})
