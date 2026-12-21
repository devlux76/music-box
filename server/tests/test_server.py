"""End-to-end tests of the server with the mock backend (no model needed)."""
from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from server import npy
from server.app import make_server
from server.backends.mock import MockBackend
from server.jobs import SEED_MAX, ValidationError, validate_request


@pytest.fixture()
def server(tmp_path):
    httpd = make_server(MockBackend(delay=0.05, seconds=2), tmp_path, port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield base, httpd, tmp_path
    httpd.shutdown()
    httpd.queue.stop()
    httpd.server_close()


def call(base, path, method="GET", body=None, ctype="application/json", headers=None):
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    req = urllib.request.Request(base + path, data=data, method=method, headers=headers or {})
    if data is not None:
        req.add_header("Content-Type", ctype)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read()
            return resp.status, raw, dict(resp.headers)
    except urllib.error.HTTPError as err:
        return err.code, err.read(), dict(err.headers)


def wait_done(base, job_id, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        status, raw, _ = call(base, f"/api/jobs/{job_id}")
        job = json.loads(raw)
        if job["status"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


SONG = {"style": "test style", "lyrics": "[Verse]\nla la", "cot": "full", "seed": 1234}


def test_validate_request_rules():
    assert validate_request(SONG)["seed"] == 1234
    for bad in ({**SONG, "seed": -1}, {**SONG, "seed": SEED_MAX + 1}, {**SONG, "seed": True},
                {**SONG, "seed": "12"}, {**SONG, "style": " "}, {**SONG, "cot": "maybe"},
                {**SONG, "cot": "off", "abc": "X:1"}, {**SONG, "cfg_scale": 99}, {**SONG, "steps": 3.5}):
        with pytest.raises(ValidationError):
            validate_request(bad)
    assert validate_request({**SONG, "seed": SEED_MAX})["seed"] == SEED_MAX
    assert validate_request({**SONG, "abc": "   "})["abc"] is None


def test_info_and_static(server):
    base, _, _ = server
    status, raw, _ = call(base, "/api/info")
    info = json.loads(raw)
    assert status == 200 and info["backend"] == "mock" and info["seed_max"] == SEED_MAX
    status, raw, headers = call(base, "/")
    assert status == 200 and b"music-box" in raw and headers["Content-Type"].startswith("text/html")
    assert call(base, "/../server/app.py")[0] in (403, 404)
    assert call(base, "/tests/zip.test.mjs")[0] == 404


def test_generate_writes_every_artifact_with_hashes(server):
    base, _, _ = server
    status, raw, _ = call(base, "/api/jobs", "POST", SONG)
    assert status == 202
    job = wait_done(base, json.loads(raw)["id"])
    assert job["status"] == "done", job
    names = {f["name"]: f for f in job["files"]}
    for name in ("audio.wav", "score.abc", "semantic_tokens.npy", "prompt_tokens.npy", "latents.npy",
                 "request.json", "run.json", "log.txt"):
        assert name in names, name
    for name, meta in names.items():
        status, body, headers = call(base, f"/api/jobs/{job['id']}/files/{name}")
        assert status == 200
        assert hashlib.sha256(body).hexdigest() == meta["sha256"] == headers["X-Content-SHA256"]
        assert len(body) == meta["size"]
    run = json.loads(call(base, f"/api/jobs/{job['id']}/files/run.json")[1])
    assert run["seed"] == 1234 and "timings_seconds" in run and "truncated" in run
    shape, dtype, _ = npy.loads(call(base, f"/api/jobs/{job['id']}/files/latents.npy")[1])
    assert shape == (50, 64) and dtype == "<f4"


def test_same_seed_repeats_and_new_seed_differs(server):
    base, _, _ = server
    hashes = []
    for seed in (77, 77, 78):
        job = wait_done(base, json.loads(call(base, "/api/jobs", "POST", {**SONG, "seed": seed})[1])["id"])
        hashes.append({f["name"]: f["sha256"] for f in job["files"] if f["name"].endswith((".wav", ".npy", ".abc"))})
    assert hashes[0] == hashes[1]
    assert hashes[0]["audio.wav"] != hashes[2]["audio.wav"]


def test_cot_off_has_no_score(server):
    base, _, _ = server
    job = wait_done(base, json.loads(call(base, "/api/jobs", "POST", {**SONG, "cot": "off"})[1])["id"])
    assert "score.abc" not in {f["name"] for f in job["files"]}


def test_bad_requests_are_refused(server):
    base, _, _ = server
    assert call(base, "/api/jobs", "POST", {**SONG, "seed": None})[0] == 400
    assert call(base, "/api/jobs", "POST", b"style=x", ctype="application/x-www-form-urlencoded")[0] == 415
    assert call(base, "/api/jobs/nope")[0] == 404
    assert call(base, "/api/jobs/nope/files/audio.wav")[0] == 404


def test_cross_site_requests_are_refused(server):
    base, _, _ = server
    status, _, _ = call(base, "/api/jobs", "POST", SONG, headers={"Origin": "https://evil.example"})
    assert status == 403
    status, _, _ = call(base, "/api/info", headers={"Host": "attacker.example"})
    assert status == 403


def test_cancel_and_delete(server, tmp_path):
    base, httpd, data_dir = server
    httpd.queue.backend.delay = 2.0
    first = json.loads(call(base, "/api/jobs", "POST", SONG)[1])
    second = json.loads(call(base, "/api/jobs", "POST", {**SONG, "seed": 9})[1])
    time.sleep(0.2)
    assert json.loads(call(base, f"/api/jobs/{second['id']}/cancel", "POST", b"", ctype="application/json")[1])["status"] == "cancelled"
    call(base, f"/api/jobs/{first['id']}/cancel", "POST", b"", ctype="application/json")
    assert wait_done(base, first["id"])["status"] == "cancelled"
    status, raw, _ = call(base, f"/api/jobs/{first['id']}", "DELETE")
    assert status == 200 and json.loads(raw)["deleted"] is True
    assert call(base, f"/api/jobs/{first['id']}")[0] == 404
    assert not (data_dir / "jobs" / first["id"]).exists()


def test_decode_from_latents(server):
    base, _, _ = server
    latents = npy.dumps([0.1] * (75 * 64), (75, 64), "<f4")
    status, raw, _ = call(base, "/api/decode?seed=5", "POST", latents, ctype="application/octet-stream")
    assert status == 202
    job = wait_done(base, json.loads(raw)["id"])
    assert job["status"] == "done" and "audio.wav" in {f["name"] for f in job["files"]}
    assert call(base, "/api/decode?seed=5", "POST", b"nope", ctype="application/octet-stream")[0] == 400


def test_jobs_survive_restart(tmp_path):
    httpd = make_server(MockBackend(delay=0.01, seconds=1), tmp_path, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    job = wait_done(base, json.loads(call(base, "/api/jobs", "POST", SONG)[1])["id"])
    httpd.shutdown(); httpd.queue.stop(); httpd.server_close()

    again = make_server(MockBackend(delay=0.01, seconds=1), tmp_path, port=0)
    threading.Thread(target=again.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{again.server_address[1]}"
    status, raw, _ = call(base, f"/api/jobs/{job['id']}")
    assert status == 200 and json.loads(raw)["status"] == "done"
    again.shutdown(); again.queue.stop(); again.server_close()


def test_npy_roundtrip():
    blob = npy.dumps([1, 2, 3, 4, 5, 6], (2, 3), "<i4")
    assert len(blob) % 64 == 6 * 4 % 64 or blob[6] == 1
    shape, dtype, values = npy.loads(blob)
    assert shape == (2, 3) and dtype == "<i4" and values == [1, 2, 3, 4, 5, 6]


def test_pages_copy_may_call_the_local_server(server):
    base, _, _ = server
    pages = "https://devlux76.github.io"
    status, _, headers = call(base, "/api/jobs", "OPTIONS", headers={
        "Origin": pages, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type", "Access-Control-Request-Private-Network": "true"})
    assert status == 204
    assert headers["Access-Control-Allow-Origin"] == pages
    assert headers["Access-Control-Allow-Private-Network"] == "true"
    status, raw, headers = call(base, "/api/jobs", "POST", SONG, headers={"Origin": pages})
    assert status == 202 and headers["Access-Control-Allow-Origin"] == pages
    status, _, headers = call(base, "/api/info", headers={"Origin": "https://evil.example"})
    assert "Access-Control-Allow-Origin" not in headers
