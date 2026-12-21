"""Download the MLX port of YuE2 (one variant) into models/YuE2-3B-MLX.

The revision is pinned so the inference code and weights stay exactly the ones
music-box was written against; every song records this revision.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = "ahmadw/YuE2-3B-MLX"
REVISION = "fe0a9050fd658257b486b880422d8872ee1f81e3"  # checked 2026-12-21
ROOT = Path(__file__).resolve().parent.parent


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", default="8bit", choices=["8bit", "4bit", "bf16"])
    p.add_argument("--dest", default=str(ROOT / "models" / "YuE2-3B-MLX"))
    p.add_argument("--revision", default=REVISION)
    args = p.parse_args(argv)
    dest = Path(args.dest)
    meta_path = dest / "music-box-model.json"
    weights = dest / args.variant / "model.safetensors"
    if weights.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("revision") == args.revision and args.variant in meta.get("variants", []):
            print(f"model ready: {REPO} {args.variant} @ {args.revision[:10]}")
            return 0
    from huggingface_hub import snapshot_download

    size = {"8bit": "4.2 GB", "4bit": "3.4 GB", "bf16": "7.0 GB"}[args.variant]
    print(f"Downloading {REPO} ({args.variant}, about {size}) — this happens once…", flush=True)
    snapshot_download(REPO, revision=args.revision, local_dir=str(dest),
                      allow_patterns=["*.py", f"{args.variant}/*", "README.md"])
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    variants = sorted(set(meta.get("variants", [])) | {args.variant}) if meta.get("revision") == args.revision else [args.variant]
    meta_path.write_text(json.dumps({"repo": REPO, "revision": args.revision, "variants": variants,
                                     "license": "CC BY-NC 4.0 (weights)"}, indent=2))
    print("model ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
