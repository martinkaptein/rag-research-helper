# Contributing to RAG Research Helper

Improvements to the first ten minutes of using this project are especially welcome. A clearer sentence in the setup guide, a reproducible retrieval example or a test on a different laptop can be as useful as a code change.

## Reporting problems

Please include your operating system, Python version, llama.cpp build, model filenames, the command you tried and the result you expected. Replace personal paths with examples. Try to reproduce the issue using [the sample](examples/listening.txt). Keep private books, questions, logs and screenshots containing personal information out of public issues.

## Making a change

1. Fork the repository, clone your fork and create a branch, for example `git switch -c improve-book-guide`.
2. Make a focused change. Update user-facing instructions alongside changes to commands or defaults.
3. Run the tests from the project directory. They need only Python 3.10+ and use no network or model weights.

   ```sh
   python3 -m unittest discover -s tests -v
   python3 rag.py --search "blue pencil"
   ```

4. If you changed the inference path, also try a real model. After setup, run the following command and check that the Tuesday entry appears in the source list and that the answer is supported by it.

   ```sh
   python3 rag.py --offline --ask "Why did Clara prefer the second take?"
   ```

5. Check `git status --short` and `git diff --cached` before committing. Push your branch to your fork and open a pull request describing what you tested. Mention any platform or model you couldn't check.

## How it fits together

| File | Responsibility |
| --- | --- |
| [rag.py](rag.py) | Command-line options, text validation, interactive questions and source display |
| [models.py](models.py) | Starter file names, download consent, checksums and local paths |
| [retrieval.py](retrieval.py) | Passage boundaries, source offsets, BM25 keyword search and reciprocal rank fusion |
| [inference.py](inference.py) | Local llama.cpp subprocesses, embedding cache, prompt and answer cleanup |
| [tests/test_helper.py](tests/test_helper.py) | Offline tests and simulated model calls |

The input is decoded as UTF-8 with an optional byte order mark. Newlines are normalized. Offsets shown to readers count Unicode characters starting at 1. Splitting prefers blank lines. Longer paragraphs use windows of up to 720 characters with up to 120 characters of overlap. Character limits are approximations, so token-dense text can exceed a model's limits.

The embedding tool processes at most 128 passages per invocation. The index searches by cosine similarity and by BM25 keyword relevance. Each ranking contributes up to 20 results with weight `1 / (5 + rank)`, where ranks start at 1. The three highest combined scores become the numbered passages. These are candidates, with no calibrated confidence threshold. The chat model does not decide which source locations to display. A model-generated citation can still be wrong.

## Updating the starter model

For personal experiments, pass `--model` or `--embedding-model`. To change the public default, edit the corresponding `CHAT` or `EMBED` entry in [models.py](models.py).

1. Choose a trusted, publicly downloadable, single-file GGUF. Check the model license, hardware requirements and compatible llama.cpp builds.
2. Enter the Hugging Face repository (`owner/name`), exact top-level filename, approximate size and full **SHA-256** from the file details. Avoid the Xet hash. Use a distinct filename so that existing installations do not silently reuse the old file.
3. Verify the download from a fresh checkout. Test `--offline`, a custom model and the sample question. Review chat template and query-prefix handling. If embedding preprocessing or pooling changes, bump the cache version in `cache_file`.
4. Update the model links, license references, setup examples and disk requirements in the README and setup guide. Keep model weights out of the repository.

Keep new dependencies optional where practical. The basic experience should still run with standard Python and a normal llama.cpp installation.
