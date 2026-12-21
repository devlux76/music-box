"""The official YuE2 PyTorch pipeline (multimodal-art-projection/YuE, yue2_infer).

Needs Linux and an NVIDIA GPU with BF16 and about 24 GB of VRAM, so it is for a
rented or desktop GPU machine, not the MacBook. It calls the pipeline and then
its own save_artifacts(), which writes the upstream artifact set (audio.flac,
score.abc, plan.json, latent.npy, result.json, tokens, settings, timings,
model identities, integrity records). Every file it writes is kept.

Not run during development: no GPU was available. The calls follow the
upstream README; check them against the installed yue2_infer version.
"""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Dict, Optional

from .common import Timer, base_versions, write_json


class OfficialBackend:
    name = "official"

    def __init__(self, model_id: str = "m-a-p/YuE2-3B", vae: Optional[str] = None, device: str = "cuda", **_):
        from yue2_infer import YuE2Pipeline  # noqa: provided by `pip install .` in the YuE repo
        kwargs: Dict[str, Any] = {"device": device}
        if vae:
            kwargs["vae"] = vae
        self.model_id, self.vae = model_id, vae
        self.pipe = YuE2Pipeline.from_pretrained(model_id, **kwargs)
        self._accepts = set(inspect.signature(self.pipe.__call__).parameters)

    def info(self) -> Dict[str, Any]:
        versions = base_versions()
        for mod in ("torch", "yue2_infer"):
            try:
                versions[mod] = __import__(mod).__version__
            except Exception:
                pass
        return {
            "backend": self.name,
            "model": self.model_id,
            "vae": self.vae or "m-a-p/YuE2-Vae",
            "versions": versions,
            "deterministic": "same seed, GPU, versions and revisions should repeat (upstream says changes can differ)",
        }

    def run(self, request: Dict[str, Any], out: Path, progress, input_path: Optional[Path] = None) -> None:
        if request["type"] == "decode":
            raise NotImplementedError("use `yue2 decode` from the YuE repo to re-decode saved latents")
        timer = Timer()
        call: Dict[str, Any] = {"style": request["style"], "lyrics": request["lyrics"], "cot": request["cot"],
                                "seed": request["seed"]}
        if request.get("abc"):
            call["abc"] = request["abc"]
        if request.get("cfg_scale") is not None:
            call["cfg_scale"] = request["cfg_scale"]

        def on_progress(*args, **kwargs):
            progress.log(f"[progress] {args} {kwargs}")
            progress.stage("generating", None)

        if "on_progress" in self._accepts:
            call["on_progress"] = on_progress
        write_json(out / "request.json", {**request, "backend": self.name, "pipeline_call": sorted(call)})
        timer.start("generate")
        progress.stage("generating", 0.1, "Running the official pipeline")
        song = self.pipe(**{k: v for k, v in call.items() if k in self._accepts or k in ("style", "lyrics")})
        timer.start("save")
        progress.stage("saving", 0.95)
        song.save_artifacts(str(out))
        write_json(out / "run.json", {
            **self.info(),
            "seed": request["seed"],
            "timings_seconds": timer.summary(),
            "truncated": getattr(song, "truncated", None),
        })
