#!/usr/bin/env python3
"""General faster-whisper CLI — transcribe ANY audio/video file.

Generalises the old hardcoded IMG_5127-5132 batch script (transcribe.py) into a
reusable tool: pass any input path, get a transcript out. Same model family
(large-v3) the codebase standardised on.

Usage:
    transcribe_cli.py INPUT [-o OUT.txt] [--device cuda|cpu]
                            [--compute int8|int8_float16|float16] [--model large-v3]

Defaults: device=cuda, compute=int8  (fits ~1.6 GB VRAM — coexists with a
running vLLM server on the same 4090 instead of evicting it).
"""
import argparse
import sys
from faster_whisper import WhisperModel


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="audio or video file (ffmpeg-decodable)")
    ap.add_argument("-o", "--out", help="output .txt (default: stdout)")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--compute", default="int8",
                    help="int8 | int8_float16 | float16 (default int8)")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--lang", default=None, help="force language (default: auto-detect)")
    args = ap.parse_args()

    print(f"loading {args.model} on {args.device} ({args.compute})...",
          file=sys.stderr, flush=True)
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute)

    segments, info = model.transcribe(args.input, language=args.lang,
                                      vad_filter=True, beam_size=args.beam)
    text = " ".join(s.text.strip() for s in segments).strip()

    print(f"lang={info.language} dur={info.duration:.0f}s chars={len(text)}",
          file=sys.stderr, flush=True)

    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
        print(f"wrote {args.out}", file=sys.stderr, flush=True)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
