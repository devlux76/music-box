"""Job queue for music-box.

Jobs run one at a time on a worker thread (the model can only hold one song in
memory at once). Every job lives in its own folder on disk:

    <data_dir>/jobs/<job id>/job.json      status, timings, manifest
    <data_dir>/jobs/<job id>/out/...        every file the backend produced

so finished songs survive a server restart until the browser has saved them.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

SEED_MAX = 2**32 - 1
COT_MODES = ("full", "melody", "off")
MAX_TEXT = 20000

MIME = {
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".abc": "text/vnd.abc",
    ".json": "application/json",
    ".txt": "text/plain",
    ".log": "text/plain",
    ".npy": "application/x-npy",
    ".npz": "application/x-npz",
}

# What each file is, so the browser can label it. Unknown files are kept too.
ROLES = {
    "audio.wav": "audio",
    "audio.flac": "audio",
    "score.abc": "score",
    "plan.json": "plan",
    "semantic_tokens.npy": "semantic-tokens",
    "prompt_tokens.npy": "prompt-tokens",
    "latents.npy": "latents",
    "latent.npy": "latents",
    "request.json": "request",
    "run.json": "run",
    "result.json": "result",
    "log.txt": "log",
}


class Cancelled(Exception):
    """Raised inside a backend when the user cancels a job."""


class ValidationError(ValueError):
    pass


def validate_request(body: Dict[str, Any]) -> Dict[str, Any]:
    """Return a clean generation request or raise ValidationError."""
    if not isinstance(body, dict):
        raise ValidationError("request must be a JSON object")
    kind = body.get("type", "generate")
    if kind not in ("generate", "decode"):
        raise ValidationError("type must be generate or decode")
    seed = body.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= SEED_MAX:
        raise ValidationError(f"seed must be a whole number from 0 to {SEED_MAX}")
    clean: Dict[str, Any] = {"type": kind, "seed": seed}
    if kind == "decode":
        return clean
    style = body.get("style", "")
    lyrics = body.get("lyrics", "")
    if not isinstance(style, str) or not isinstance(lyrics, str):
        raise ValidationError("style and lyrics must be text")
    if not style.strip():
        raise ValidationError("style is required")
    if len(style) > MAX_TEXT or len(lyrics) > MAX_TEXT:
        raise ValidationError("style or lyrics is too long")
    cot = body.get("cot", "full")
    if cot not in COT_MODES:
        raise ValidationError("cot must be full, melody or off")
    abc = body.get("abc")
    if abc is not None:
        if not isinstance(abc, str) or not abc.strip():
            abc = None
        elif cot == "off":
            raise ValidationError("a score needs plan mode full or melody")
        elif len(abc) > MAX_TEXT * 5:
            raise ValidationError("score is too long")
    clean.update(style=style, lyrics=lyrics, cot=cot, abc=abc)
    for key, lo, hi, kind_ in (("cfg_scale", 0.5, 5.0, float), ("steps", 4, 128, int), ("max_seconds", 5, 600, int)):
        value = body.get(key)
        if value is None or value == "":
            clean[key] = None
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(f"{key} must be a number")
        if kind_ is int and int(value) != value:
            raise ValidationError(f"{key} must be a whole number")
        if not lo <= value <= hi:
            raise ValidationError(f"{key} must be between {lo} and {hi}")
        clean[key] = kind_(value)
    return clean


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_manifest(out_dir: Path) -> List[Dict[str, Any]]:
    files = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(out_dir).as_posix()
        files.append({
            "name": rel,
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
            "mime": MIME.get(path.suffix.lower(), "application/octet-stream"),
            "role": ROLES.get(rel, "other"),
        })
    return files


class Job:
    def __init__(self, job_id: str, request: Dict[str, Any], folder: Path):
        self.id = job_id
        self.request = request
        self.folder = folder
        self.status = "queued"
        self.stage = "queued"
        self.progress = 0.0
        self.message = ""
        self.error: Optional[str] = None
        self.created_at = time.time()
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.files: List[Dict[str, Any]] = []
        self.cancel_event = threading.Event()

    @property
    def out_dir(self) -> Path:
        return self.folder / "out"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "stage": self.stage,
            "progress": round(self.progress, 4),
            "message": self.message,
            "error": self.error,
            "request": self.request,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "files": self.files,
        }

    def save(self) -> None:
        tmp = self.folder / "job.json.tmp"
        tmp.write_text(json.dumps(self.to_dict(), indent=2))
        os.replace(tmp, self.folder / "job.json")

    @classmethod
    def load(cls, folder: Path) -> "Job":
        data = json.loads((folder / "job.json").read_text())
        job = cls(data["id"], data["request"], folder)
        for key in ("status", "stage", "progress", "message", "error", "created_at", "started_at",
                    "finished_at", "files"):
            setattr(job, key, data.get(key, getattr(job, key)))
        return job


class Progress:
    """Handed to a backend so it can report stages and check for cancel."""

    def __init__(self, job: Job, on_change: Callable[[Job], None], log_file):
        self._job, self._on_change, self._log = job, on_change, log_file
        self._last_save = 0.0

    def stage(self, name: str, progress: Optional[float] = None, message: str = "") -> None:
        self.check()
        self._job.stage = name
        if progress is not None:
            self._job.progress = max(0.0, min(1.0, progress))
        if message:
            self._job.message = message
        now = time.time()
        if now - self._last_save > 0.5:
            self._last_save = now
            self._on_change(self._job)

    def log(self, line: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self._log.write(f"{stamp} {line}\n")
        self._log.flush()

    def check(self) -> None:
        if self._job.cancel_event.is_set():
            raise Cancelled()


class JobQueue:
    def __init__(self, data_dir: Path, backend, keep_finished: bool = True):
        self.root = Path(data_dir) / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self.keep_finished = keep_finished
        self.jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._order: List[str] = []
        self._stopping = False
        self._load_existing()
        self._thread = threading.Thread(target=self._run, name="music-box-worker", daemon=True)
        self._thread.start()

    def _load_existing(self) -> None:
        for folder in sorted(self.root.iterdir()):
            if not (folder / "job.json").exists():
                continue
            try:
                job = Job.load(folder)
            except Exception:  # unreadable leftovers are skipped, not deleted
                continue
            if job.status in ("queued", "running"):
                job.status, job.error = "failed", "the server stopped before this song finished"
                job.save()
            self.jobs[job.id] = job

    def submit(self, request: Dict[str, Any], upload: Optional[bytes] = None) -> Job:
        job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        folder = self.root / job_id
        (folder / "out").mkdir(parents=True)
        if upload is not None:
            (folder / "input.npy").write_bytes(upload)
        job = Job(job_id, request, folder)
        job.save()
        with self._wake:
            self.jobs[job_id] = job
            self._order.append(job_id)
            self._wake.notify()
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def list(self) -> List[Dict[str, Any]]:
        return [j.to_dict() for j in sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)]

    def cancel(self, job_id: str) -> Optional[Job]:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        with self._lock:
            if job.status == "queued":
                self._order.remove(job_id)
                job.status, job.stage, job.finished_at = "cancelled", "cancelled", time.time()
                job.save()
            elif job.status == "running":
                job.cancel_event.set()
        return job

    def delete(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job is None:
            return False
        if job.status in ("queued", "running"):
            self.cancel(job_id)
            if job.status == "running":
                return False  # the worker removes it once the cancel lands
        with self._lock:
            self.jobs.pop(job_id, None)
        shutil.rmtree(job.folder, ignore_errors=True)
        return True

    def stop(self) -> None:
        with self._wake:
            self._stopping = True
            self._wake.notify()

    def _run(self) -> None:
        while True:
            with self._wake:
                while not self._order and not self._stopping:
                    self._wake.wait()
                if self._stopping:
                    return
                job = self.jobs[self._order.pop(0)]
            self._execute(job)

    def _execute(self, job: Job) -> None:
        job.status, job.stage, job.started_at = "running", "starting", time.time()
        job.save()
        log_path = job.out_dir / "log.txt"
        outcome, stage, error = "done", "done", None
        with open(log_path, "a", encoding="utf-8") as log_file:
            progress = Progress(job, lambda j: j.save(), log_file)
            progress.log(f"job {job.id} started with backend {self.backend.name}")
            try:
                input_path = job.folder / "input.npy"
                self.backend.run(job.request, job.out_dir, progress,
                                 input_path if input_path.exists() else None)
                progress.log("job finished")
            except Cancelled:
                outcome, stage = "cancelled", "cancelled"
                progress.log("job cancelled")
            except Exception as exc:  # report, keep the server alive
                outcome, stage = "failed", "failed"
                error = f"{type(exc).__name__}: {exc}"
                progress.log("job failed\n" + traceback.format_exc())
        # Build the manifest before the status changes, so nobody sees
        # "done" with an empty file list.
        job.files = build_manifest(job.out_dir)
        job.error, job.finished_at = error, time.time()
        if outcome == "done":
            job.progress = 1.0
        job.stage, job.status = stage, outcome
        job.save()
