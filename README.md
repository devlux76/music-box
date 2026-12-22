# music-box

A song maker that keeps everything. You write a style and lyrics, pick or roll a seed, and [YuE2](https://huggingface.co/m-a-p/YuE2-3B) makes the song **right in your browser**, on your GPU through WebGPU. Every song stays in the browser with **all** of its generation data: the audio, the melody-and-chord score, the score tokens, the semantic tokens, the acoustic latents, the prompt tokens, the exact settings and seed, model revision, timings and the log. Any song downloads as a single ZIP, and the whole library exports and imports again.

```
browser:  the app + YuE2 on WebGPU (ONNX build, about 2.2 GB, downloaded once)  →  your library (OPFS + IndexedDB)
optional: the music-box server on your Mac (MLX port of YuE2), for browsers without WebGPU
```

## Open the app

- **GitHub Pages:** https://devlux76.github.io/music-box/ (once the repo is public and Pages is on)
- **Locally, with no install:** serve the `web/` folder with any static server, for example `python3 -m http.server -d web 8080`, then open http://localhost:8080.

The first time, press **Download** in the model box. It saves the model one file at a time in Cache Storage. After download, press **Load now** to compile the GPU sessions. If the browser closes, completed cached files are retained when storage permits. A Home Screen install can help storage persistence, but does not increase the memory available to the model. The full 2.2 GB model may exceed an iPhone’s WebKit/GPU memory budget; desktop WebGPU or the optional server are alternatives.

### What it needs

- A browser with WebGPU: current Chrome or Edge, or Safari 26, on a Mac with Apple silicon. Firefox's WebGPU support varies by version.
- The fast path wants the GPU features `shader-f16` and `subgroups`. Without them the engine falls back to slower ONNX Runtime kernels.
- Plenty of memory. During loading the model files are held in memory, so a 16 GB Mac should manage, but that hasn't been measured.

### The browser build of YuE2

- **Weights:** [mrfakename/YuE2-3B-ONNX](https://huggingface.co/mrfakename/YuE2-3B-ONNX) at a pinned revision. It's an ONNX export of m-a-p/YuE2-3B and YuE2-Vae, with a 4-bit LM and flow-matching transformer and an fp16 VAE.
- **Inference code:** the worker from the author's Space [mrfakename/yue2-webgpu](https://huggingface.co/spaces/mrfakename/yue2-webgpu), which uses onnxruntime-web 1.30.0 with a small patch plus hand-written WebGPU kernels.
- **How music-box loads it:** music-box does not copy this code into the repo. At run time it downloads the worker files from Hugging Face at a pinned revision. It checks each file against a SHA-256 hash in `web/js/engine-webgpu.js` and refuses to run anything that differs. Then it points the worker's imports at those checked copies and pins the model files to one revision.
- **License:** the model weights and the Space are **CC BY-NC 4.0** (non-commercial), per their authors. The app shows this in the model box.
- **Limits:** classifier-free guidance is only approximated, so the Guidance field is off in the browser. Length runs from 10 to 240 seconds (default 60), and flow steps default to 12.

## The local server (optional)

The server is only needed if a browser can't use WebGPU, or if you'd rather use the MLX port. In Settings, **Make songs with** picks the browser, the server, or Default (the browser only). If WebGPU is unavailable, the browser shows that limitation instead of probing localhost. The server is only contacted when you select it explicitly.

On an Apple Silicon Mac (the default 8-bit MLX model is 4.2 GB; 16 GB of memory should be enough, not yet measured):

```bash
./start.sh
```

The first run makes a private Python environment in `.venv`, installs `mlx`, `tiktoken`, `numpy` and `huggingface_hub`, and downloads the 8-bit MLX port of YuE2 into `models/`. Then it opens http://localhost:8787, which serves the same app.

- **Try it without the model:** `./start.sh --mock` makes short test tones instead of songs.
- **Other model sizes:** `MUSICBOX_VARIANT=4bit ./start.sh` (3.4 GB) or `bf16` (7 GB).
- **Another port:** `./start.sh --port 9000`.
- **Needs** Python 3.9 or newer (`brew install python@3.12` if `python3` is older).

The GitHub Pages copy can also use the server at `http://localhost:8787`. Chrome and Edge allow that, and may ask once for permission to reach devices on your local network. Firefox allows it too. **Safari may block an https page from reaching localhost**, so in Safari open http://localhost:8787 instead. Each copy of the app (Pages, localhost:8787, localhost:8080) keeps its own library, because a browser stores data per site. Export and import move songs between them.

## Making songs

- **Style:** genre, mood, instruments and voice, in plain words. The chips fill in a few starting points, and you can save your own as presets.
- **Lyrics:** use section tags like `[Verse]` and `[Chorus]` (the buttons insert them). Leave it empty for an instrumental.
- **Seed:** leave it empty and every song gets a fresh random seed. 🎲 rolls one into the box so you can see it first. Type one to reuse it. Tick **Keep** to hold that seed for every song until you untick it. With more than one version, the extra versions take the next seeds (seed+1, seed+2…), so the whole set can be made again.
- **Plan:** *Melody and chords* (the default) has YuE2 write an editable ABC score first. *Melody only* plans just the tune. *No plan* goes straight to audio.
- **Advanced:** flow steps, a length cap, your own ABC score, and guidance (classifier-free guidance scale, server only).

The queue shows each song's stage (loading the model, score, semantic tokens, acoustic latents, decoding) with progress, and you can cancel it there. Songs run one at a time. When a song finishes, every file is saved with its SHA-256 and CRC-32. From the server, each file is downloaded and checked against the server's hash first. If the page closes while a browser song is running, it starts over with the same seed the next time the app opens.

In the library, each song has **Audio** (the WAV), **Everything** (a ZIP with all its files) and **Details**. Details shows the seed, settings, model and versions, timings, the score, notes and the log, plus a download link for each file. It also has these actions:

- **Reuse settings** puts everything back in the form with a new random seed.
- **Same seed again** does the same and keeps the seed.
- **Edit score** loads the song's ABC score into the form so you can change the melody or chords and make a new version.
- **Re-render audio** decodes the saved latents into audio again, without sampling a new song. This needs the server.

## Where your songs live

| Where | What | Why |
|---|---|---|
| **OPFS** (the browser's private file system) | every file of every song, under `songs/<song id>/` | Big binary files. Writes go through a worker with `createSyncAccessHandle`, with a main-thread `createWritable` fallback. |
| **IndexedDB** (`music-box` database) | song records (title, seed, settings, model info, timings, file list with sizes, SHA-256 and CRC-32), queued jobs, style presets | Structured records you can search, which survive reloads. A job stays recorded until its song is saved, so a closed tab picks up where it left off. |
| **Cache Storage** (`yue2-onnx-v2`) | the YuE2 browser model files, about 2.2 GB | Downloaded once. The model box and the storage bar show its size, and **Remove** deletes it. |
| **localStorage** (`music-box:settings:v1`) | small settings and the draft in the Create form | Tiny values that are fine to lose. |
| **Server data folder** (`data/jobs/`) | the server's own copy of every finished song | A backup. Settings can remove it once the browser has saved the song. |

After your first saved song, the app asks the browser for persistent storage (`navigator.storage.persist()`), so the browser won't clear your library when space runs low. The storage bar shows how much space is used and whether that protection is on.

Browser storage is still tied to this browser profile. **Export library** saves everything as ZIP files you can keep anywhere. A big library is split into parts under 4 GB each. **Import** (or dropping a ZIP on the page) brings songs back with every file, checking each file's checksum. Songs you already have are skipped.

## What a song keeps

From the browser engine:

| File | What it is |
|---|---|
| `audio.wav` | 48 kHz stereo, 16-bit |
| `score.abc` | the melody-and-chord plan (or the score you gave it) |
| `abc_tokens.npy` | int32 token ids of the score |
| `semantic_tokens.npy` | int32 codec tokens, 25 per second |
| `prompt_tokens.npy` | int32 token ids of the full prompt |
| `latents.npy` | float32 `[frames, 64]` acoustic latents |
| `request.json` | seed, style, lyrics, plan, length, flow steps and the sampling settings |
| `run.json` | model and engine revisions, GPU adapter and kernel paths, timings per stage (model load included), length-limit flag |
| `log.txt` | the generation log |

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

The app always chooses the seed (0 to 4294967295) and sends it, even for "random", so every song can be made again.

- **In the browser,** the seed drives the score sampler, the semantic-token sampler and the latent noise. The same seed and request should give the same song in the same browser on the same GPU.
- **On the MLX server,** the same seed, request, model variant and software versions should give the same song on the same Mac.

Seeds don't carry across engines: the browser build, the MLX port and the official PyTorch pipeline each give a different song for the same seed. That's why every song records its engine, revisions and versions. Both model downloads are pinned to one revision for the same reason.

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
npm install && npm test             # seeds, settings, ZIP, IndexedDB + OPFS library, browser engine, UI smoke test
```

The web tests start the server with the test backend and drive the real library code against an IndexedDB fake and an in-memory OPFS. The browser-engine tests check the pinned engine code against its hashes and run the song pipeline with a stand-in worker that speaks the engine's message protocol, since there's no WebGPU here. The UI test loads `index.html` and `app.js` in jsdom.

## Not checked yet

These were built in a cloud machine with no GPU, WebGPU or Mac, so a few things haven't been run for real:

- The browser engine on a real GPU. Its message protocol was read from the pinned worker code, the code's checksums and rewrite are tested, and a stand-in worker exercises saving every file, but no song has been made in a browser yet.
- Speed, memory and whether a seed repeats exactly in the browser.

- The MLX backend with the real model. Its wiring is tested against a stand-in with the same interface, and the port's code was read at the pinned revision.
- Memory use and speed on a 16 GB M-series Air. The port's author reports "a few minutes" for a three-minute song.
- Whether the MLX port repeats a song exactly, run to run, with the same seed.
- The official backend, which follows the upstream README but has never run.
- The app in a real browser. It was tested in jsdom with fakes, so real OPFS, the worker and audio playback haven't been exercised yet.

## Licenses

- **YuE2 weights:** CC BY-NC 4.0 with an extra permission for creators. Personal users and creators may use and monetize outputs; companies need a license from the authors. See the [model card](https://huggingface.co/m-a-p/YuE2-3B).
- **Browser build** ([mrfakename/YuE2-3B-ONNX](https://huggingface.co/mrfakename/YuE2-3B-ONNX) and the [yue2-webgpu](https://huggingface.co/spaces/mrfakename/yue2-webgpu) Space): CC BY-NC 4.0, non-commercial. It is loaded at run time and not included in this repo.
- **MLX port** ([ahmadw/YuE2-3B-MLX](https://huggingface.co/ahmadw/YuE2-3B-MLX)): a community port, not an official release. Its weights inherit CC BY-NC 4.0.
- **music-box code:** no license chosen yet.
