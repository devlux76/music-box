"""Checks the MLX backend's wiring against a stand-in for the MLX port.

The stand-in copies the port's public surface (Yue2Pipeline, write_wav,
SAMPLE_RATE, Sampling, the log lines it prints) so we can test that every
artifact is captured, progress moves and cancel works, without a Mac or the
4 GB model. It does not test YuE2 itself.
"""
from __future__ import annotations

import json
import sys
import textwrap
import types
import wave
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from server.backends.mlx_backend import MlxBackend  # noqa: E402
from server.jobs import Cancelled  # noqa: E402

FAKE_PORT = textwrap.dedent('''
    import dataclasses, wave
    import numpy as np
    import mlx.core as mx
    SAMPLE_RATE = 48000

    @dataclasses.dataclass(frozen=True)
    class Sampling:
        temperature: float = 1.0
        top_p: float = 0.95
        top_k: int = 100
        repetition_penalty: float = 1.2
        penalty_window: int = 50
        min_tokens: int = 200
        max_tokens: int = 9000

    class Yue2Pipeline:
        def __init__(self, path, log=print):
            self.path, self.log = path, log
            self.abc_sampling = Sampling(max_tokens=50)
            self.semantic_sampling = Sampling()
            self.ode_steps = 32

        def _progress(self, label):
            return lambda phase, token: None

        def __call__(self, style, lyrics, cot="full", seed=1, abc=None, cfg_scale=None,
                     semantic_sampling=None, steps=None, on_latents=None):
            rng = np.random.default_rng(seed)
            s = semantic_sampling or self.semantic_sampling
            abc_text = None
            if cot != "off":
                self.log("[plan] generating ABC score")
                tick = self._progress("abc")
                for i in range(20):
                    tick("abc", i)
                abc_text = abc or "X:1\\nK:C\\nCDEF|]"
                self.log("[plan] ABC hit max_tokens")
            self.log("[semantic] prefix 10 tokens, cfg 1.0")
            tick = self._progress("semantic")
            n = min(s.max_tokens, 100)
            codec = [int(x) for x in rng.integers(0, 32768, n)]
            for i, c in enumerate(codec):
                tick("semantic", c)
            self.log(f"[nar] {n} frames ({n * 1920 / SAMPLE_RATE:.1f}s), {steps or 32} midpoint steps")
            for i in range(8, (steps or 32) + 1, 8):
                self.log(f"[nar] step {i}/{steps or 32}")
            latents = rng.standard_normal((n, 64)).astype("float32")
            if on_latents:
                on_latents(latents)
            self.log("[vae] decoding")
            return self.decode(latents), {"abc": abc_text, "codec": codec, "latents": latents, "prefix": [1, 2, 3]}

        def decode(self, latents):
            frames = np.asarray(latents).shape[0] * 1920
            return np.zeros((frames, 2), dtype="float32")

    def write_wav(path, audio, sample_rate=SAMPLE_RATE):
        pcm = (np.clip(np.array(audio, dtype=np.float32), -1, 1) * 32767).astype("<i2")
        with wave.open(str(path), "wb") as f:
            f.setnchannels(pcm.shape[1]); f.setsampwidth(2); f.setframerate(sample_rate)
            f.writeframes(pcm.tobytes())
''')


class FakeProgress:
    def __init__(self, cancel_after=None):
        self.stages, self.lines, self.cancel_after = [], [], cancel_after

    def stage(self, name, progress=None, message=""):
        self.stages.append((name, progress))
        self.check()

    def log(self, line):
        self.lines.append(line)

    def check(self):
        if self.cancel_after is not None and len(self.stages) > self.cancel_after:
            raise Cancelled()


@pytest.fixture()
def backend(tmp_path, monkeypatch):
    port_dir = tmp_path / "port"
    (port_dir / "8bit").mkdir(parents=True)
    (port_dir / "8bit" / "model.safetensors").write_bytes(b"x")
    (port_dir / "generate.py").write_text(FAKE_PORT)
    (port_dir / "music-box-model.json").write_text(json.dumps({"repo": "ahmadw/YuE2-3B-MLX", "revision": "abc123"}))
    mlx = types.ModuleType("mlx")
    core = types.ModuleType("mlx.core")
    core.array = lambda x: np.asarray(x)
    core.__version__ = "fake"
    mlx.core = core
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.delitem(sys.modules, "generate", raising=False)
    yield MlxBackend(model_dir=str(port_dir), variant="8bit")
    sys.path.remove(str(port_dir.resolve()))


REQ = {"type": "generate", "style": "s", "lyrics": "l", "cot": "full", "abc": None, "cfg_scale": None,
       "steps": 16, "max_seconds": 3, "seed": 5}


def test_mlx_backend_saves_every_artifact(backend, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    progress = FakeProgress()
    backend.run(REQ, out, progress)
    names = sorted(p.name for p in out.iterdir())
    assert names == ["audio.wav", "latents.npy", "prompt_tokens.npy", "request.json", "run.json", "score.abc",
                     "semantic_tokens.npy"]
    run = json.loads((out / "run.json").read_text())
    assert run["revision"] == "abc123" and run["truncated"] == {"abc": True, "semantic": False}
    assert run["duration_seconds"] == 3.0
    assert set(run["timings_seconds"]) >= {"plan", "semantic", "acoustic", "decode", "total"}
    req = json.loads((out / "request.json").read_text())
    assert req["semantic_sampling"]["max_tokens"] == 75 and req["steps_effective"] == 16
    assert np.load(out / "latents.npy").shape == (75, 64)
    assert np.load(out / "semantic_tokens.npy").dtype == np.int32
    with wave.open(str(out / "audio.wav")) as w:
        assert w.getframerate() == 48000 and w.getnchannels() == 2
    values = [p for _, p in progress.stages if p is not None]
    assert all(b >= a - 1e-9 for a, b in zip(values, values[1:])) and values[-1] >= 0.95


def test_mlx_backend_cancel_stops_the_run(backend, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(Cancelled):
        backend.run(REQ, out, FakeProgress(cancel_after=5))
    assert not (out / "audio.wav").exists()


def test_mlx_backend_decode_job(backend, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    src = tmp_path / "in.npy"
    np.save(src, np.zeros((50, 64), dtype=np.float32))
    backend.run({"type": "decode", "seed": 1}, out, FakeProgress(), src)
    assert (out / "audio.wav").exists() and json.loads((out / "run.json").read_text())["duration_seconds"] == 2.0
