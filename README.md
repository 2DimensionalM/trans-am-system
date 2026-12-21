# trans-am-system

A local cockpit with two workstations. **GN-Drive** translates between
Simplified Chinese and English using TranslateGemma through Ollama. **Veda**
records audio, transcribes it locally with Qwen3-ASR on Apple Silicon, and lets
you refine and copy prompts with Qwen3 8B. Successful recordings are archived
automatically in local SQLite. Both workstations use the same local address.

## Quick start

You need Python 3 and [Ollama](https://ollama.com/). Start Ollama and run
`ollama list` to check for `translategemma:4b`. If it is missing, download
it once with `ollama pull translategemma:4b`. With the model installed,
translation works offline.

```sh
git clone https://github.com/2DimensionalM/trans-am-system.git
cd trans-am-system
python3 dev.py
```

Open [http://127.0.0.1:18741](http://127.0.0.1:18741). Use **⌘ + Enter** on
macOS or **Ctrl + Enter** to translate. The first request can take longer
while Ollama loads the model. Press **Ctrl + C** in the terminal to stop the
web app. If the port is occupied, run `python3 dev.py --port 18743` and open
the address shown in the terminal.

Use **Swap languages** to reverse the direction. If a translation is present,
it moves to the source field for a quick reverse translation.

## Veda setup on Apple Silicon

Veda requires Python 3.11 or newer and `uv`. Install `ffmpeg` on your PATH
for upload formats that need decoding.
Prepare the optional voice runtime from the project directory:

```sh
uv venv --python 3.13 .voice/venv
uv pip install --python .voice/venv/bin/python 'mlx-audio[stt]==0.6.10'
HF_HOME="$PWD/.voice/cache" HF_HUB_DISABLE_TELEMETRY=1 .voice/venv/bin/hf download \
  mlx-community/Qwen3-ASR-1.7B-8bit --revision a8379a2 \
  --local-dir .voice/models/Qwen3-ASR-1.7B-8bit
```

For prompt cleanup, start Ollama and check for `qwen3:8b` with `ollama list`.
If needed, install it once with `ollama pull qwen3:8b`.

In the running app, select **Veda**, click **Record**, and grant browser
microphone access. Veda streams PCM audio from an AudioWorklet over WebSocket,
shows live text, and finalizes the transcript when you stop. If streaming
setup fails, Veda can record with MediaRecorder and upload the clip after you
stop. Failed uploads can be retried. **Monitor** only previews microphone input.
Qwen3 then refines the draft automatically and displays it as it generates.
**Raw transcript** remains available while the editor is working or if it
fails. Edit either view and click **Copy** to copy that view.
Use **Refine again** after correcting a term in the raw text.

Each recording can be up to five minutes. Veda reports timing for transcription
and refinement, including model loading. The ASR worker has a default idle
timeout of 900 seconds, configurable with `VEDA_MODEL_IDLE_SECONDS`.
Refinement requests set Ollama's `keep_alive` to `10m`.
The play/pause icon controls the orbital scene. The music icon
toggles ambient audio, which is off by default and pauses during recording.

## Local prompt archive

Veda automatically saves the raw transcript when transcription succeeds and
updates the same record when refinement succeeds. A recording retry reuses
its record ID.

The database is `.data/prompts.sqlite3` in the project directory. Git ignores
`.data/`. Earlier saved entries are preserved. View the latest captures with
the SQLite command line:

```sh
sqlite3 -readonly .data/prompts.sqlite3 \
  "SELECT created_at, title, body FROM prompts ORDER BY created_at DESC LIMIT 10;"
```

`raw_transcript` contains the first ASR output. `body` contains the latest
generated prompt, or the transcript if refinement has yet to finish.

## Development

- `dist/` contains the browser interface. Refresh the browser after editing it.
- `server.py` serves the page, translation, and voice endpoints on loopback.
- `translator.py` builds the [TranslateGemma prompt](https://ollama.com/library/translategemma)
  and calls the local Ollama API.
- `voice.py` uses an isolated local MLX worker for transcription and requests
  prompt cleanup from local Ollama. Streaming PCM and 16 kHz mono PCM16 WAV
  uploads bypass FFmpeg. Other uploads use it for decoding. Veda installation
  is optional for GN-Drive.
- `prompt_library.py` updates the local SQLite archive.
- `python3 dev.py` watches the backend files. When they change, it lets
  accepted requests finish and restarts the server inside the same terminal
  session. Requests made during the restart may need a retry. Use
  `python3 server.py` to run with file watching disabled.

For bug reports, include your OS, Python and Ollama versions, reproduction
steps, and a sample that is safe to share.

Run the local tests with `python3 -m unittest discover -s tests`. The tests use
temporary SQLite files and simulated model responses.

## Data and scope

The web server listens on `127.0.0.1` and sends GN-Drive requests to local
Ollama on `127.0.0.1:11434`. Veda uses its installed ASR model with Hub access
disabled and sends transcripts to local Ollama for refinement. The browser
holds failed recordings for retry until a new recording or page reload. Audio
files used for decoding are temporary. Text is written to the local archive
and omitted from application logs.

Optional response-language instructions are a future direction.

## License

Application code is available under the [MIT License](LICENSE). Model weights
are obtained separately and are subject to their own terms.

The orbital background is an original procedurally rendered animation.
