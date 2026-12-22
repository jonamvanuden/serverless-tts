# tts-serverless

RunPod serverless worker: **text in → WAV in a cloned voice out** (Qwen3-TTS 1.7B Base).

Works exactly like the voice-clone tab of the official Qwen3-TTS Gradio demo: one call with the whole text, reference audio + reference text, `x_vector_only_mode=False`, `max_new_tokens=2048`, bf16, sdpa. **No chunking.**

## Project status

This project was developed to evaluate cost-efficient, on-demand GPU inference using RunPod Serverless, avoiding the expense of continuously running dedicated GPU instances.

Testing revealed that GPU availability could be unpredictable, occasionally resulting in extended provisioning delays. Consequently, dedicated GPU instances are currently preferred for production workloads that require predictable availability and throughput.

This repository remains available as a reference implementation.

## Voice

Put your reference voice in `voices/`:

- `voices/default.wav`: 10–20 s of clean speech (no music, no echo, one speaker)
- `voices/default.txt`: the **exact** words spoken in that wav

More voices: `voices/<name>.wav` + `voices/<name>.txt`, then pass `"voice": "<name>"`.

## Request

```json
{"input": {
  "text": "Your script ...",
  "language": "English",
  "voice": "default",
  "pad_start_ms": 500,
  "pad_end_ms": 1000
}}
```

Languages: Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian (no Dutch).
`pad_start_ms` / `pad_end_ms` (default 0 = exactly the demo output) add silence, so the avatar video doesn't swallow the first and last words.

Optional voice override per request: `"ref_audio": "<url or base64 wav>", "ref_text": "<transcript>"`.

## Response

```json
{"audio_base64": "...", "sample_rate": 24000, "duration_seconds": 61.2,
 "timing": {"prepare_s": 0.4, "generate_s": 18.3}}
```

The whole text goes in one call, like the demo. `max_new_tokens=2048` at 12 tokens/s allows roughly 2.5–3 minutes of speech per request; much longer texts get cut off (the demo has the same limit).

## Deploy

1. Add `voices/default.wav` + `voices/default.txt`.
2. Build and push the image (or let RunPod build it from the GitHub repo):
   ```
   docker build -t <dockerhub-user>/tts-serverless:v1 .
   docker push <dockerhub-user>/tts-serverless:v1
   ```
3. RunPod → Serverless → New Endpoint → custom image `<dockerhub-user>/tts-serverless:v1`.
   - GPU: a 16–24 GB card is plenty (the model needs a few GB).
   - No network volume needed: model and voice are in the image.
   - Max workers 1, idle timeout ~60 s.
4. Test:
   ```
   export RUNPOD_API_KEY=...  RUNPOD_TTS_ENDPOINT=<endpoint id>
   python call_tts.py --text "Fire don't hire." --pad-start-ms 500 --pad-end-ms 1000 --out test.wav
   ```

## Settings (env vars)

| Var | Default |
|---|---|
| `TTS_MODEL` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (also a build arg) |
| `MAX_NEW_TOKENS` | 2048 (demo value) |
