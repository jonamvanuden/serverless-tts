"""Call the TTS endpoint and save the WAV.

  export RUNPOD_API_KEY=...  RUNPOD_TTS_ENDPOINT=<endpoint id>
  python call_tts.py --text "Hello there." --out hello.wav
  python call_tts.py --text-file script.txt --language German --out script.wav
"""
import argparse
import base64
import os
import sys
import time

import requests

p = argparse.ArgumentParser()
g = p.add_mutually_exclusive_group(required=True)
g.add_argument("--text")
g.add_argument("--text-file")
p.add_argument("--language", default="English")
p.add_argument("--voice", default="default")
p.add_argument("--pad-start-ms", type=int, default=0)
p.add_argument("--pad-end-ms", type=int, default=0)
p.add_argument("--out", default="out.wav")
p.add_argument("--endpoint", default=os.getenv("RUNPOD_TTS_ENDPOINT"))
a = p.parse_args()

key = os.getenv("RUNPOD_API_KEY")
if not key or not a.endpoint:
    sys.exit("set RUNPOD_API_KEY and RUNPOD_TTS_ENDPOINT (or --endpoint)")

text = a.text if a.text is not None else open(a.text_file, encoding="utf-8").read()
base = f"https://api.runpod.ai/v2/{a.endpoint}"
headers = {"Authorization": f"Bearer {key}"}
payload = {"input": {
    "text": text, "language": a.language, "voice": a.voice,
    "pad_start_ms": a.pad_start_ms, "pad_end_ms": a.pad_end_ms,
}}

job = requests.post(f"{base}/run", json=payload, headers=headers, timeout=30).json()
job_id = job.get("id") or sys.exit(f"submit failed: {job}")
print(f"job {job_id} submitted")

t0 = time.time()
while True:
    st = requests.get(f"{base}/status/{job_id}", headers=headers, timeout=30).json()
    status = st.get("status")
    if status == "COMPLETED":
        break
    if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
        sys.exit(f"job {status}: {st.get('error') or st.get('output')}")
    print(f"  {status} ({time.time() - t0:.0f}s)")
    time.sleep(3)

out = st["output"]
if "error" in out:
    sys.exit(f"worker error: {out['error']}")
with open(a.out, "wb") as f:
    f.write(base64.b64decode(out["audio_base64"]))
print(f"saved {a.out}: {out['duration_seconds']}s, timing {out['timing']}, total {time.time() - t0:.0f}s")
