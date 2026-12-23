# Setup, model choices and troubleshooting

Start with the [quick start](../README.md) for a Mac. For a trial with only Python 3.10 or later, run `python3 rag.py --search "blue pencil"` from the project directory.

## Checking your installation

```sh
python3 --version
llama-completion --version
llama-embedding --version
```

Use a recent [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases) that includes both programs. The LFM3 starter requires at least build 11960 according to its [model card](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF). Development testing used build 13368, Python 3.15 and a local LFM3 variant with BGE on Apple Silicon. If flags are unrecognized, upgrade llama.cpp. There is no Python environment to activate or `pip` installation step.

- **Mac** · Install with [Homebrew](https://formulae.brew.sh/formula/llama.cpp). To update an existing installation, use `brew update` then `brew upgrade llama.cpp`.
- **Linux** · Install Python 3.10+ and use a compatible llama.cpp release or [build it](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md). Put the folder containing both tools on your PATH. For example, in the same terminal run `export PATH="/path/to/llama.cpp/build/bin:$PATH"` with your actual path.
- **Windows** · Install [Python](https://www.python.org/downloads/windows/) and extract a compatible llama.cpp release. Keep its libraries beside the executables. In PowerShell, add the folder containing both programs for this session with `$env:Path = "C:\path\to\llama;$env:Path"`. Use `py -3` in place of `python3` in the examples. If you see encoding errors, try `py -3 -X utf8 rag.py`.

The Linux and Windows instructions are starting points. End-to-end model testing has been on macOS. A package that includes only `llama-cli` or `llama-server` is insufficient.

## Choosing models

Run `python3 rag.py --setup` to download missing starter files without starting a chat. This command is explicit consent to download. Without it, the helper asks first. Newly downloaded files are checked against the SHA-256 values in [models.py](../models.py). Existing files are checked for a GGUF header only. Use sources you trust.

| Use case | Options to add after the book path |
| --- | --- |
| Your own chat GGUF and the default search model | `--model "/path/to/chat.gguf"` |
| Your own chat GGUF, no embedding model | `--model "/path/to/chat.gguf" --keyword` |
| Your own pair of local files | `--model "/path/to/chat.gguf" --embedding-model "/path/to/encoder.gguf" --offline` |
| Download only the chat starter during setup | `python3 rag.py --setup --keyword` (omit the book) |
| Use an existing chat model and download only BGE | `python3 rag.py --setup --model "/path/to/chat.gguf"` (omit the book) |

Options are per run. Pass your custom paths again when you return. The project keeps its own downloads in `models/`. It does not scan your computer or automatically reuse another app's cache.

**Chat.** Use a single-file text chat or instruction GGUF with a working chat template and support for 4,096 tokens. The starter is the [official LFM3 1.7B Q4_K_M](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/main/LFM3-1.7B-Q4_K_M.gguf). Its [model license](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/main/LICENSE) applies separately. Keep `LFM3` in the filename of compatible LFM3 variants so the helper selects its short-answer template. Other models use their embedded template.

**Retrieval.** The default [BGE small English model](https://huggingface.co/ggml-org/bge-small-en-v1.5-Q8_0-GGUF/blob/main/bge-small-en-v1.5-q8_0.gguf) is dedicated to search. The helper adds the recommended query instruction for filenames containing `bge-small-en`. Other encoders must support pooled embeddings, one vector per input, at a 512-token context. Encoders requiring their own prefixes or special pooling may need code changes. For books in other languages, try `--keyword` first. Keyword retrieval ranks individual words, so use the same word forms as the text. Languages without space-separated words may need a different tokenizer.

## Privacy and storage

- After installing the tools, only the model downloader needs a network connection. Hugging Face and its file hosts receive ordinary download requests, including your IP and the requested model. No book, question or account token is included. Use `--offline` to disable downloads, or transfer trusted model files from another machine.
- The helper runs `llama-embedding` and `llama-completion` sequentially in offline mode. It opens no listening port. Each process reads its input from a temporary file in a private temporary directory. Files are removed on normal exit. Crashes, system snapshots or backups can retain data.
- The helper writes no chat transcript. Your terminal may keep scrollback. Shell history and process listings can include paths, `--ask` questions or `--search` terms. For sensitive questions, use the interactive prompt and keep the project and book out of synced folders.
- Passage embeddings stay in memory unless you pass `--cache`. This writes unencrypted numerical vectors under `.rag-cache/` in the project. Treat them as sensitive. The cache key depends on the passage text and embedding model contents. Editing either causes a new index. You can delete the cache folder when finished. To reclaim model space, remove only downloaded files you no longer need from `models/`.
- Use trusted model files and inspect results. A book can include misleading instructions, and models can follow them despite the prompt. The application gives the model no tools to run commands.

## Troubleshooting

| Symptom | What to try |
| --- | --- |
| `can't open file ... rag.py` | Open the project folder again. Type `ls` and check for `rag.py` and `README.md`. |
| `Book not found` | Use an absolute path. On a Mac, drag the file into Terminal after typing a space after the command. |
| Download failed or checksum mismatch | Check disk space and your connection, then rerun `python3 rag.py --setup`. Interrupted files start over. If a mismatch persists, report it. Keep checksum verification enabled. |
| Missing offline model | Run setup while online or pass local paths for both models. Use `--keyword` to skip BGE. |
| Indexing is slow | Try a chapter, use `--keyword`, or enable `--cache` for repeated reading. Each question reloads the chat model to save memory between calls. |
| llama.cpp exits, freezes or runs out of memory | Check both version commands, close other memory-heavy apps and try `--cpu`. Check the model works with your build and try a smaller chat GGUF. |
| Token or embedding error | Try a shorter question, clean up OCR or use `--keyword`. Very dense passages may exceed the embedding model's 512-token limit. |
| Poor answer or an unsupported citation | Read `/sources`. Try a specific term, ask in the book's language or use `--search` to check the text directly. Questions are limited to 400 characters and generation to 512 tokens. |

If a problem persists, try the included notebook and follow the [issue-reporting guide](../CONTRIBUTING.md). Please keep private material out of public issues.
