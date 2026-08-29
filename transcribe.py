import os, sys, json
from faster_whisper import WhisperModel

FILES = ["5127", "5128", "5129", "5130", "5131", "5132"]
WAV = "/tmp/IMG_{}.wav"
OUT = "/home/deathstar/Videos/transcripts/IMG_{}.txt"

print("loading large-v3 on cuda...", flush=True)
model = WhisperModel("large-v3", device="cuda", compute_type="float16")

results = {}
for f in FILES:
    wav = WAV.format(f)
    print(f"=== transcribing IMG_{f} ===", flush=True)
    segments, info = model.transcribe(wav, language=None, vad_filter=True,
                                      beam_size=5)
    text = " ".join(s.text.strip() for s in segments).strip()
    with open(OUT.format(f), "w") as fh:
        fh.write(text + "\n")
    results[f] = {"lang": info.language, "dur": round(info.duration, 1),
                  "chars": len(text)}
    print(f"  lang={info.language} dur={info.duration:.0f}s chars={len(text)}", flush=True)

print("DONE", flush=True)
print(json.dumps(results), flush=True)
