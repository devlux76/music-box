"""YuE2 on Apple Silicon through the community MLX port (ahmadw/YuE2-3B-MLX).

The port is plain Python files plus a weights folder per variant. We import its
Yue2Pipeline once, keep the model loaded between songs, and hook its progress
callbacks so every intermediate result is written to disk:

    audio.wav            48 kHz stereo, 16-bit (what the port writes)
    score.abc            the melody-and-chord plan (plan modes full / melody)
    semantic_tokens.npy  int32 codec tokens, 25 per second of audio
    prompt_tokens.npy    int32 token ids of the full conditioning prefix
    latents.npy          float32 [frames, 64] acoustic latents (re-decodable)
    request.json         the effective request, sampling settings included
    run.json             model identity, versions, timings, truncation flags
    log.txt              the run log
"""
from __future__ import annotations

import dataclasses
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from .common import Timer, base_versions, write_json

FRAME_RATE = 25
_STEP = re.compile(r"\[nar\] step (\d+)/(\d+)")


class MlxBackend:
    name = "mlx"

    def __init__(self, model_dir: Optional[str] = None, variant: str = "8bit", **_):
        if model_dir is None:
            raise ValueError("the mlx backend needs --model-dir (start.sh sets it up)")
        self.root = Path(model_dir).expanduser().resolve()
        self.variant = variant
        weights = self.root / variant
        if not (weights / "model.safetensors").exists():
            raise FileNotFoundError(f"no MLX weights in {weights}; run ./start.sh to download them")
        sys.path.insert(0, str(self.root))
        import mlx.core as mx  # noqa: F401  (fail early with a clear error)
        import generate as port  # the port's own generate.py
        self.port = port
        self.mx = mx
        self.pipe = port.Yue2Pipeline(weights, log=lambda msg: None)
        meta_path = self.root / "music-box-model.json"
        self.model_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    def info(self) -> Dict[str, Any]:
        import mlx.core as mx
        import numpy as np
        versions = {**base_versions(), "mlx": getattr(mx, "__version__", "unknown"), "numpy": np.__version__}
        return {
            "backend": self.name,
            "model": self.model_meta.get("repo", "ahmadw/YuE2-3B-MLX"),
            "base_model": "m-a-p/YuE2-3B",
            "revision": self.model_meta.get("revision"),
            "variant": self.variant,
            "versions": versions,
            "deterministic": "same seed, request, variant and versions should repeat on this Mac (not verified)",
        }

    def _clear_cache(self) -> None:
        for fn in (getattr(self.mx, "clear_cache", None), getattr(getattr(self.mx, "metal", None), "clear_cache", None)):
            if fn:
                try:
                    fn()
                    return
                except Exception:
                    pass

    def run(self, request: Dict[str, Any], out: Path, progress, input_path: Optional[Path] = None) -> None:
        import numpy as np

        port, pipe, mx = self.port, self.pipe, self.mx
        timer = Timer()
        truncated = {"abc": False, "semantic": False}
        try:
            if request["type"] == "decode":
                timer.start("decode")
                progress.stage("decoding audio", 0.3, "Rendering audio from saved latents")
                latents = np.load(input_path)
                audio = pipe.decode(mx.array(latents))
                port.write_wav(out / "audio.wav", audio)
                write_json(out / "request.json", {**request, "backend": self.name})
                duration = latents.shape[0] / FRAME_RATE
            else:
                duration = self._generate(request, out, progress, timer, truncated, np)
            progress.stage("saving", 0.98)
            write_json(out / "run.json", {
                **self.info(),
                "seed": request["seed"],
                "sample_rate": port.SAMPLE_RATE,
                "duration_seconds": round(duration, 3),
                "timings_seconds": timer.summary(),
                "truncated": truncated,
            })
        finally:
            self._clear_cache()

    def _generate(self, request, out, progress, timer, truncated, np) -> float:
        port, pipe = self.port, self.pipe
        cot = request["cot"]
        semantic = pipe.semantic_sampling
        if request.get("max_seconds"):
            cap = int(request["max_seconds"] * FRAME_RATE)
            semantic = dataclasses.replace(semantic, max_tokens=cap, min_tokens=min(semantic.min_tokens, cap))
        steps = request.get("steps") or pipe.ode_steps
        guidance = request.get("cfg_scale")
        effective = {
            **request,
            "backend": self.name,
            "variant": self.variant,
            "cfg_scale_effective": guidance if guidance is not None else (1.01 if cot == "off" else 1.0),
            "steps_effective": steps,
            "abc_sampling": dataclasses.asdict(pipe.abc_sampling),
            "semantic_sampling": dataclasses.asdict(semantic),
        }
        write_json(out / "request.json", effective)

        abc_budget = max(1, pipe.abc_sampling.max_tokens)
        sem_budget = max(1, semantic.max_tokens)

        def on_token_factory(label):
            count = [0]
            if label == "abc":
                timer.start("plan")
            else:
                timer.start("semantic")

            def on_token(_phase, _token):
                count[0] += 1
                if label == "abc":
                    progress.stage("planning score", 0.15 * min(1.0, count[0] / abc_budget))
                else:
                    progress.stage("semantic tokens", 0.15 + 0.55 * min(1.0, count[0] / sem_budget),
                                   f"{count[0]} tokens ({count[0] / FRAME_RATE:.0f} s of music)")
                if count[0] % 200 == 0:
                    progress.log(f"[{label}] {count[0]} tokens")
            return on_token

        def log(msg: str) -> None:
            progress.log(msg)
            if "[plan] ABC hit max_tokens" in msg:
                truncated["abc"] = True
            elif "[semantic] hit max_tokens" in msg:
                truncated["semantic"] = True
            elif msg.startswith("[nar]") and "frames" in msg:
                timer.start("acoustic")
                progress.stage("acoustic latents", 0.7)
            elif _STEP.search(msg):
                i, n = map(int, _STEP.search(msg).groups())
                progress.stage("acoustic latents", 0.7 + 0.25 * i / n)
            elif msg.startswith("[vae]"):
                timer.start("decode")
                progress.stage("decoding audio", 0.95)
            progress.check()

        pipe.log = log
        pipe._progress = on_token_factory  # the port's per-token hook; lets us report and cancel
        latents_path = out / "latents.npy"
        audio, info = pipe(
            request["style"], request["lyrics"], cot=cot, seed=request["seed"], abc=request.get("abc"),
            cfg_scale=guidance, semantic_sampling=semantic, steps=steps,
            on_latents=lambda z: np.save(latents_path, np.array(z, dtype=np.float32)),
        )
        port.write_wav(out / "audio.wav", audio)
        if info.get("abc"):
            (out / "score.abc").write_text(info["abc"], encoding="utf-8")
        np.save(out / "semantic_tokens.npy", np.asarray(info["codec"], dtype=np.int32))
        np.save(out / "prompt_tokens.npy", np.asarray(info["prefix"], dtype=np.int32))
        return len(info["codec"]) / FRAME_RATE
