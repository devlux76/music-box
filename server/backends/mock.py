"""Test backend: no model, no third-party packages.

It writes the same set of files as the MLX backend, with small made-up
contents that depend only on the seed and request, so the whole app (queue,
storage, seeds, export, import) can be tried and tested on any machine.
The audio is a short sine-wave tune, not music from YuE2.
"""
from __future__ import annotations

import math
import random
import struct
import time
import wave
from pathlib import Path
from typing import Any, Dict, Optional

from .. import npy
from .common import Timer, base_versions, write_json

SAMPLE_RATE = 48000
FRAME_RATE = 25  # same codec frame rate as YuE2's semantic tokens
SCALE = [0, 2, 4, 5, 7, 9, 11, 12]
ABC_NOTES = ["C", "D", "E", "F", "G", "A", "B", "c"]


class MockBackend:
    name = "mock"

    def __init__(self, delay: float = 0.4, seconds: int = 6, **_):
        self.delay = float(delay)
        self.seconds = int(seconds)

    def info(self) -> Dict[str, Any]:
        return {
            "backend": self.name,
            "model": "music-box test tone generator (not YuE2)",
            "variant": "mock",
            "versions": {**base_versions(), "mock": "1"},
            "deterministic": True,
        }

    # ── helpers ────────────────────────────────────────────────────────────
    def _sleep(self, progress, stage, steps=4, base=0.0, span=0.25):
        for i in range(steps):
            progress.stage(stage, base + span * (i + 1) / steps)
            time.sleep(self.delay / steps)

    @staticmethod
    def _write_wav(path: Path, left, right) -> None:
        frames = bytearray()
        for a, b in zip(left, right):
            frames += struct.pack("<hh", int(max(-1, min(1, a)) * 32767), int(max(-1, min(1, b)) * 32767))
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(bytes(frames))

    @staticmethod
    def _render(notes, seconds, rng_pan):
        total = int(SAMPLE_RATE * seconds)
        per = total // len(notes)
        left, right = [], []
        for idx in range(total):
            n = notes[min(idx // per, len(notes) - 1)]
            freq = 220.0 * 2 ** (n / 12)
            t = idx / SAMPLE_RATE
            local = (idx % per) / per
            env = min(1.0, local * 20) * (1 - local) ** 0.5
            s = 0.3 * env * (math.sin(2 * math.pi * freq * t) + 0.3 * math.sin(4 * math.pi * freq * t))
            left.append(s * (1 - rng_pan))
            right.append(s * rng_pan + 0.05 * math.sin(2 * math.pi * 55 * t))
        return left, right

    # ── main entry ─────────────────────────────────────────────────────────
    def run(self, request: Dict[str, Any], out: Path, progress, input_path: Optional[Path] = None) -> None:
        timer = Timer()
        seed = request["seed"]
        rng = random.Random(seed)
        seconds = min(self.seconds, request.get("max_seconds") or self.seconds)
        truncated = {"abc": False, "semantic": False}
        write_json(out / "request.json", {**request, "backend": self.name})

        if request["type"] == "decode":
            timer.start("decode")
            progress.stage("decoding", 0.2, "Rendering audio from saved latents")
            shape, _, values = npy.loads(input_path.read_bytes())
            notes = [SCALE[int(abs(v) * 1000) % len(SCALE)] for v in values[: shape[0] * 64: 64][:16] or [0]]
            seconds = max(1, shape[0] // FRAME_RATE)
            left, right = self._render(notes, seconds, 0.5)
            self._write_wav(out / "audio.wav", left, right)
        else:
            notes = [rng.choice(SCALE) for _ in range(16)]
            if request["cot"] != "off":
                timer.start("plan")
                progress.log("[plan] writing a score")
                self._sleep(progress, "planning", base=0.0)
                abc = request.get("abc") or (
                    "X:1\nT:music-box test\nM:4/4\nL:1/8\nK:C\n" +
                    " ".join(ABC_NOTES[SCALE.index(n)] for n in notes) + " |]\n")
                (out / "score.abc").write_text(abc, encoding="utf-8")
                if request.get("abc"):
                    notes = [SCALE[sum(map(ord, request["abc"][i::16])) % len(SCALE)] for i in range(16)]
            timer.start("semantic")
            progress.log("[semantic] sampling tokens")
            self._sleep(progress, "semantic tokens", base=0.25)
            frames = seconds * FRAME_RATE
            tokens = [rng.randrange(32768) for _ in range(frames)]
            (out / "semantic_tokens.npy").write_bytes(npy.dumps(tokens, (frames,), "<i4"))
            prompt = [ord(c) % 151643 for c in (request["style"] + "\n" + request["lyrics"])][:4096] or [0]
            (out / "prompt_tokens.npy").write_bytes(npy.dumps(prompt, (len(prompt),), "<i4"))
            timer.start("acoustic")
            progress.log("[nar] flow matching")
            self._sleep(progress, "acoustic latents", base=0.5)
            latents = [rng.gauss(0, 1) for _ in range(frames * 64)]
            (out / "latents.npy").write_bytes(npy.dumps(latents, (frames, 64), "<f4"))
            timer.start("decode")
            progress.log("[vae] decoding")
            progress.stage("decoding audio", 0.8)
            left, right = self._render(notes, seconds, rng.random())
            self._write_wav(out / "audio.wav", left, right)

        progress.stage("saving", 0.95)
        write_json(out / "run.json", {
            **self.info(),
            "seed": seed,
            "sample_rate": SAMPLE_RATE,
            "duration_seconds": seconds,
            "timings_seconds": timer.summary(),
            "truncated": truncated,
        })
