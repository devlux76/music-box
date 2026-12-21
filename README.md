# music-box

A song maker that runs on your own Mac and keeps everything. You write a style and lyrics, pick or roll a seed, and [YuE2](https://huggingface.co/m-a-p/YuE2-3B) makes the song. Every song stays in your browser with **all** of its generation data: the audio, the melody-and-chord score, the semantic tokens, the acoustic latents, the exact settings and seed, model versions, timings and the run log. Any song downloads as a single ZIP, and the whole library exports and imports again.

```
browser (the app, your library)  ⇄  music-box server on localhost  ⇄  YuE2 (MLX port, on the Mac's GPU)
```

YuE2 can't run inside a browser yet (there's no ONNX or WebGPU build), so a small local server runs the model and the browser does everything else.

## Open the app

- **On GitHub Pages:** https://devlux76.github.io/music-box/ opens the app from anywhere. Your library, playback, downloads, import and export work there without the server. Making songs needs the music-box server running on your Mac (below), which the page reaches at `http://localhost:8787`.
- **From the server itself:** `./start.sh` opens http://localhost:8787, which works in every browser.

The two copies keep separate libraries, because a browser stores data per site. Export and import move songs between them.

Chrome and Edge let an https page reach `http://localhost`. They may ask once for permission to reach devices on your local network. Firefox allows it too. **Safari may block it**, so in Safari use http://localhost:8787. The server only accepts the GitHub Pages copy and its own page, and `--no-pages` turns the Pages copy off.

## Start

On an Apple Silicon Mac (the default 8-bit model is 4.2 GB, so 16 GB of memory should be enough; not yet measured):

```bash
./start.sh
```

The first run makes a private Python environment in `.venv`, installs `mlx`, `tiktoken`, `numpy` and `huggingface_hub`, and downloads the 8-bit MLX port of YuE2 (about 4.2 GB) into `models/`. Then it opens http://localhost:8787. Later runs start straight away.

- **Try it without the model:** `./start.sh --mock` makes short test tones instead of songs, on any computer. It's handy for checking the library, seeds and exports.
- **Other model sizes:** `MUSICBOX_VARIANT=4bit ./start.sh` (3.4 GB, a bit rougher) or `bf16` (7 GB).
- **Another port:** `./start.sh --port 9000`.
- **Needs** Python 3.9 or newer (`brew install python@3.12` if `python3` is older).

## Making songs

- **Style:** genre, mood, instruments and voice, in plain words. The chips fill in a few starting points, and you can save your own as presets.
- **Lyrics:** use section tags like `[Verse]` and `[Chorus]` (the buttons insert them). Leave it empty for an instrumental.
- **Seed:** leave it empty and every song gets a fresh random seed. 🎲 rolls one into the box so you can see it first. Type one to reuse it. Tick **Keep** to hold that seed for every song until you untick it. With more than one version, the extra versions take the next seeds (seed+1, seed+2…), so the whole set can be made again.
- **Plan:** *Melody and chords* (the default) has YuE2 write an editable ABC score first. *Melody only* plans just the tune. *No plan* goes straight to audio.
- **Advanced:** guidance (classifier-free guidance scale), flow steps, a length cap, and your own ABC score.

The queue shows each song's stage (score, semantic tokens, acoustic latents, decoding) with progress, and you can cancel it there. When a song finishes, the browser downloads every file from the server, checks each one's SHA-256, and saves the song.

In the library, each song has **Audio** (the WAV), **Everything** (a ZIP with all its files) and **Details**. Details shows the seed, settings, model and versions, timings, the score, notes and the log, plus a download link for each file. It also has these actions:

- **Reuse settings** puts everything back in the form with a new random seed.
- **Same seed again** does the same and keeps the seed.
- **Edit score** loads the song's ABC score into the form so you can change the melody or chords and make a new version.
- **Re-render audio** decodes the saved latents into audio again, without sampling a new song.

## Where your songs live

| Where | What | Why |
|---|---|---|
| **OPFS** (the browser's private file system) | every file of every song, under `songs/<song id>/` | Big binary files. Writes go through a worker with `createSyncAccessHandle`, with a main-thread `createWritable` fallback. |
| **IndexedDB** (`music-box` database) | song records (title, seed, settings, model info, timings, file list with sizes, SHA-256 and CRC-32), queued jobs, style presets | Structured records you can search, which survive reloads. A job stays recorded until its song is saved, so a closed tab picks up where it left off. |
| **localStorage** (`music-box:settings:v1`) | small settings and the draft in the Create form | Tiny values that are fine to lose. |
| **Server data folder** (`data/jobs/`) | the server's own copy of every finished song | A backup. Settings can remove it once the browser has saved the song. |

After your first saved song, the app asks the browser for persistent storage (`navigator.storage.persist()`), so the browser won't clear your library when space runs low. The storage bar shows how much space is used and whether that protection is on.

Browser storage is still tied to this browser profile. **Export library** saves everything as ZIP files you can keep anywhere. A big library is split into parts under 4 GB each. **Import** (or dropping a ZIP on the page) brings songs back with every file, checking each file's checksum. Songs you already have are skipped.

## What a song keeps

From the MLX backend:

| File | What it is |
|---|---|
| `audio.wav` | 48 kHz stereo, 16-bit, about 40 MB for a 3½-minute song |
| `score.abc` | the melody-and-chord plan YuE2 wrote (plan modes only) |
| `semantic_tokens.npy` | int32 codec tokens, 25 per second of audio |
| `prompt_tokens.npy` | int32 token ids of the full conditioning prompt |
| `latents.npy` | float32 `[frames, 64]` acoustic latents, about 1.4 MB per 3½ minutes; re-decodable |
| `request.json` | the effective request: seed, style, lyrics, plan, guidance, steps and both sampling configs |
| `run.json` | backend, model repo and pinned revision, variant, Python/MLX/NumPy/macOS versions, timings per stage, length-limit flags, duration |
| `log.txt` | the generation log |

The official backend keeps whatever YuE2's own `save_artifacts()` writes (audio, score, plan, tokens, latents, settings, model identities, integrity records) plus `request.json`, `run.json` and `log.txt`.

### Song bundle format

A song ZIP holds one folder, `<title>-<seed>-<id>/`, with `song.json` (the IndexedDB record, schema `music-box/song@1`) and every file listed in it. A library export adds a `library.json` index and one folder per song. Files are stored uncompressed and can be opened with any unzip tool.

## Seeds and making a song again

The browser always chooses the seed (0 to 4294967295) and sends it, even for "random", so every song can be made again. The same seed, request, model variant and software versions should give the same song on the same Mac. Seeds from the MLX port do **not** match the official PyTorch pipeline, and a different model variant or updated MLX can change the result. That's why every song records all of those details. The model download is pinned to one revision (`server/setup_model.py`) for the same reason.

## Other ways to run the model

- **Official PyTorch pipeline** (Linux, NVIDIA GPU with 24 GB): install the [YuE repo](https://github.com/multimodal-art-projection/YuE) into the active Python, then `./start.sh --official`. Add `--vae m-a-p/YuE2-Vae-legacy` for the benchmark decoder.
- **A server on another machine:** run it with `--host 0.0.0.0 --allow-host <its name> --allow-origin http://localhost:8787`, then put its address under Settings in the app. The server only accepts requests from its own page, the GitHub Pages copy and the origins you list.

## Server API

| Method and path | What it does |
|---|---|
| `GET /api/info` | backend, model, versions, seed range |
| `GET /api/jobs` | jobs the server holds |
| `POST /api/jobs` | start a song (JSON: `style`, `lyrics`, `cot`, `abc`, `cfg_scale`, `steps`, `max_seconds`, `seed`) |
| `POST /api/decode?seed=N` | re-render audio from a latents `.npy` body |
| `GET /api/jobs/<id>` | status, stage, progress, file manifest with SHA-256 |
| `GET /api/jobs/<id>/files/<name>` | one output file |
| `POST /api/jobs/<id>/cancel` | cancel |
| `DELETE /api/jobs/<id>` | remove the server's copy |

The server uses only the Python standard library. It listens on 127.0.0.1, checks the Host header, refuses cross-site requests, and runs one song at a time.

## Tests

```bash
python3 -m pytest -q server/tests   # server, queue, seeds, cancel, decode, restart, MLX backend wiring
npm install && npm test             # seeds, settings, ZIP, IndexedDB + OPFS library, UI smoke test
```

The web tests start the server with the test backend and drive the real library code against an IndexedDB fake and an in-memory OPFS. The UI test loads `index.html` and `app.js` in jsdom.

## Not checked yet

These were built without a Mac or a GPU, so a few things haven't been run for real:

- The MLX backend with the real model. Its wiring is tested against a stand-in with the same interface, and the port's code was read at the pinned revision.
- Memory use and speed on a 16 GB M-series Air. The port's author reports "a few minutes" for a three-minute song.
- Whether the MLX port repeats a song exactly, run to run, with the same seed.
- The official backend, which follows the upstream README but has never run.
- The app in a real browser. It was tested in jsdom with fakes, so real OPFS, the worker and audio playback haven't been exercised yet.

## Licenses

- **YuE2 weights:** CC BY-NC 4.0 with an extra permission for creators. Personal users and creators may use and monetize outputs; companies need a license from the authors. See the [model card](https://huggingface.co/m-a-p/YuE2-3B).
- **MLX port** ([ahmadw/YuE2-3B-MLX](https://huggingface.co/ahmadw/YuE2-3B-MLX)): a community port, not an official release. Its weights inherit CC BY-NC 4.0.
- **music-box code:** no license chosen yet.
