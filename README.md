# trans-am-system

A local web app for translating between Simplified Chinese and English with
Google's TranslateGemma 4B through Ollama. Translate a word, a sentence, or
a short passage, then copy the result. The app uses Python's standard library
and serves the page and its assets from your machine.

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
web app. If the port is occupied, run `python3 dev.py --port 18742` and open
the address shown in the terminal.

## 中文快速开始

打开 Ollama，运行 `ollama list` 确认已安装 `translategemma:4b`。首次安装模型可用
`ollama pull translategemma:4b`。在项目目录运行 `python3 dev.py`，然后打开
[本地翻译网页](http://127.0.0.1:18741)。输入原文后按 **⌘ + Enter** 翻译。
「交换」可以反转翻译方向，有译文时会把它放回原文栏，方便回译。

## Development

- `dist/` contains the browser interface. Refresh the browser after editing it.
- `server.py` serves the page and translation endpoint on loopback.
- `translator.py` builds the [TranslateGemma prompt](https://ollama.com/library/translategemma)
  and calls the local Ollama API.
- `python3 dev.py` watches the two backend files. When they change, it lets
  accepted requests finish and restarts the server inside the same terminal
  session. Requests made during the restart may need a retry. Use
  `python3 server.py` to run with file watching disabled.

For bug reports, include your OS, Python and Ollama versions, reproduction
steps, and a sample that is safe to share.

## Data and scope

The web server listens on `127.0.0.1` and sends translation requests to
Ollama on `127.0.0.1:11434`. The app does not save translation history or
write input and output to its logs.

Version 0.1 focuses on text translation. Local speech transcription, prompt
cleanup, and optional response-language instructions are future directions.

## License

Application code is available under the [MIT License](LICENSE). Model weights
are obtained separately through Ollama and are subject to the model's terms.
