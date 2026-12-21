"""Generation backends. Each one exposes:

    name: str                 short id shown in the app ("mlx", "official", "mock")
    info() -> dict            model, variant, versions; stored with every song
    run(request, out_dir, progress, input_path)
                              writes every artifact into out_dir and reports
                              stages through progress.stage(...) / progress.log(...)

Every backend writes request.json (the effective request) and run.json
(backend identity, versions, timings, truncation flags) next to its outputs.
"""
from __future__ import annotations


def load_backend(name: str, **options):
    if name == "mock":
        from .mock import MockBackend
        return MockBackend(**options)
    if name == "mlx":
        from .mlx_backend import MlxBackend
        return MlxBackend(**options)
    if name == "official":
        from .official import OfficialBackend
        return OfficialBackend(**options)
    raise ValueError(f"unknown backend {name!r} (use mlx, official or mock)")
