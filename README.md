# RAG Research Helper

Ask a question about a book on your laptop. Read a short answer, then open the passages the model used and check the wording yourself.

Designed for students, researchers and anyone who wants to read privately on modest hardware. It runs in a terminal with Python and [llama.cpp](https://github.com/ggml-org/llama.cpp). No account, API key, Python packages, database or running server required.

> **Try a question** · *Why did Clara prefer the second take?*
> In the [sample rehearsal notebook](examples/listening.txt#L11-L17), the silence made her expect the last chord. Both pauses lasted almost exactly the same time. Type `/sources` after asking to check the passage. The model's wording will vary.

## Get started on a Mac

You need a recent Python 3 (3.10 or later), llama.cpp and about **1.2 GB of disk space for the two starter models**. Leave additional space for the tools and your books. The models run one at a time to keep memory use down. The local workflow has been tested on an Apple Silicon Mac in CPU mode.

### 1. Install the tools once

Open **Terminal** with Spotlight (Command + Space, then type Terminal). If you don't have [Homebrew](https://brew.sh/), follow its installation instructions first, including its **Next steps**. Then paste this command and press Return.

```sh
brew install python llama.cpp
```

Already have the tools? Check them with `python3 --version`, `llama-completion --version` and `llama-embedding --version`. Update older versions if necessary. [Other operating systems and troubleshooting](docs/setup.md)

### 2. Open the project folder

[Download the ZIP](https://github.com/martinkaptein/rag-research-helper/archive/refs/heads/main.zip) and unzip it. In Terminal, type `cd` followed by a space, drag the unzipped **folder** from Finder into Terminal, then press Return. Keep using that window for the next steps.

<details>
<summary>Prefer Git?</summary>

```sh
git clone https://github.com/martinkaptein/rag-research-helper.git
cd rag-research-helper
```
</details>

### 3. Try the included book

```sh
python3 rag.py
```

The first run lists the missing models. Type **y** and press Return to download them from Hugging Face. The larger file may take a few minutes. The helper checks each new download and keeps it in the project's `models` folder for future sessions.

When you see **You >**, type *Why did Clara prefer the second take?* Press Return and wait for the answer. Then try these commands at the same prompt.

| Type this in the chat | What happens |
| --- | --- |
| `/sources` | Read the passages behind the last answer, with their locations in your text. |
| `/follow Were the pauses different in length?` | Include the preceding question for context. |
| `What did the strip of felt do?` | Start a fresh question about the same book. |
| `/help` | Show the chat commands. |
| `/quit` | Return to the terminal. |

**Want to look around without downloading models?** With just Python, run `python3 rag.py --search "blue pencil"` to see keyword matches in the sample.

### 4. Ask about your own book

Prepare a **UTF-8 plain-text file**. See [Converting EPUBs, PDFs and scans](docs/books.md). Keep your books outside the project folder, especially if you plan to contribute.

After leaving the chat, type `python3 rag.py` followed by a space, drag the **text file** into Terminal and press Return. Or enter a path directly, with quotes around filenames that contain spaces.

```sh
python3 rag.py "$HOME/Documents/My Book.txt"
```

For a long book, add `--cache` to save the passage embeddings for later. Use the same flag when you return. In a new terminal window, open the project folder again as in step 2.

## Bring your own model or work offline

A GGUF is a model file that llama.cpp can load. Choose a **chat or instruction** model with a chat template. To use only your model, with keyword retrieval and no further downloads, run the following command after replacing both paths.

```sh
python3 rag.py "Book.txt" --model "/path/to/chat.gguf" --keyword --offline
```

Omit `--keyword` to also search by meaning. Supply `--embedding-model "/path/to/encoder.gguf"` or let the helper offer the default encoder when online.

| Goal | Terminal command |
| --- | --- |
| Download the starter models now, read later | `python3 rag.py --setup` |
| Start the sample without any downloads | `python3 rag.py --offline` (after setup) |
| Ask once and print the underlying passages | `python3 rag.py "Book.txt" --ask "What does the author mean by form?"` |
| Find matching passages without AI | `python3 rag.py "Book.txt" --search "Scriabin"` |
| Read a long book again | `python3 rag.py "Book.txt" --cache` |
| Run without GPU acceleration | `python3 rag.py "Book.txt" --cpu` |
| List all options | `python3 rag.py --help` |

## What is RAG?

**Retrieval-augmented generation** means looking up passages before writing an answer. Python splits the book into short passages. A small embedding model turns each passage into numbers representing its meaning. The helper combines similarity search with keyword matches, then sends up to three passages and your question to the local chat model. The book never becomes part of the model's training.

| Starter model | Job | Download |
| --- | --- | --- |
| [Liquid AI LFM3 1.7B Q4_K_M](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) | Write the answer | ~1.1 GB |
| [BGE small English v1.5 Q8_0](https://huggingface.co/ggml-org/bge-small-en-v1.5-Q8_0-GGUF) | Find related passages in English | ~37 MB |

For other languages, start with `--keyword` and ask in the language of the book. You can also try a compatible multilingual encoder. See [model choices and limitations](docs/setup.md#choosing-models).

## Research and privacy

- **Check the text.** A model can misread a passage, invent a quotation or cite the wrong number. The list below each answer shows what the program actually selected. Use `/sources` and cite your original edition. The line and character numbers refer to the text file.
- **Ask focused questions.** The model sees a few passages. It can miss relevant evidence, especially when asked to summarize an entire book. A missing result cannot establish that the author never discussed something.
- **Read locally.** Only model downloads require internet access after installation. Questions and book text stay on your machine. Temporary inputs, optional caches and terminal history deserve care on shared or synced computers. [Privacy details](docs/setup.md#privacy-and-storage)

## Contributing

Issues, documentation fixes, forks and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to test changes and replace the starter model. [AGENTS.md](AGENTS.md) gives coding assistants a short project guide.

Created by Martin Kaptein with programming and documentation assistance from OpenAI's ChatGPT (Codex). Released under the [MIT License](LICENSE). Downloaded models and books have their own terms.
