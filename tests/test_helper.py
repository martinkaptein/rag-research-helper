import hashlib
import io
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import inference
import models
import rag
from retrieval import Index, Passage, split_book


class RetrievalTests(unittest.TestCase):
    def test_exact_offsets_and_coverage(self):
        for text in ["A" * 1700, "äö Ж文\n" * 500, ("A sentence. " * 47 + "\n\n") * 7]:
            covered = set()
            for p in split_book(text):
                end = p.start + len(p.text)
                self.assertEqual(p.text, text[p.start:end])
                self.assertEqual(p.line, text.count("\n", 0, p.start) + 1)
                self.assertLessEqual(len(p.text), 720)
                covered.update(range(p.start, end))
            self.assertTrue(all(i in covered or c.isspace() for i, c in enumerate(text)))

    def test_rare_words_and_missing_topic(self):
        idx = Index(rag.read_book(rag.EXAMPLE))
        self.assertIn("felt", idx.search("PEDAL")[0].text)
        self.assertEqual(idx.search("What is photosynthesis?"), [])

    def test_hybrid_recovers_paraphrase(self):
        cases = [Passage("sound", 0, 1), Passage("hue", 10, 2)]
        idx = Index(cases, [[1, 0], [0, 1]])
        self.assertEqual(idx.search("colour", [0, 1])[0], cases[1])
        self.assertEqual(idx.search("sound", [1, 0])[0], cases[0])
        with self.assertRaises(ValueError):
            idx.search("a", [0])

    def test_search_alone_needs_no_dependencies(self):
        output = io.StringIO()
        with patch("rag.prepare") as prepare, patch("inference.check_tools") as check:
            with redirect_stdout(output):
                rag.main(["--search", "pedal"])
            check.assert_not_called()
            prepare.assert_not_called()
        self.assertIn("strip of felt", output.getvalue())


class LocalTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.model = self.folder / "local model.gguf"
        self.model.write_bytes(b"GGUFtest")
        self.output = io.StringIO()
        stdout = redirect_stdout(self.output)
        stdout.__enter__()
        self.addCleanup(stdout.__exit__, None, None, None)

    def test_book_input(self):
        book = self.folder / "book with spaces.txt"
        book.write_bytes(b"\xef\xbb\xbfMusic\r\nIdeas")
        self.assertEqual(rag.read_book(book)[0].text, "Music\nIdeas")
        for data in (b"", b"   ", b"\xff", b"\0", b"%PDF-1.6"):
            book.write_bytes(data)
            with self.assertRaises(ValueError):
                rag.read_book(book)

    def test_offline_never_downloads(self):
        with patch("models.MODELS", self.folder), patch("models.download") as download:
            with self.assertRaisesRegex(ValueError, "offline"):
                models.prepare([(models.CHAT, None)], offline=True)
            self.assertEqual(models.prepare([(models.CHAT, self.model)], offline=True), [self.model])
            download.assert_not_called()

    def test_no_download_without_consent(self):
        with patch("models.MODELS", self.folder), patch("models.download") as download:
            with patch("builtins.input", return_value=""), self.assertRaises(ValueError):
                models.prepare([(models.CHAT, None)])
            download.assert_not_called()

    def test_download_verifies_before_installing(self):
        data = b"GGUFsample"
        starter = models.Model("org/repo", "demo.gguf", "10 bytes", hashlib.sha256(data).hexdigest())
        target = self.folder / starter.filename
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b"wrong")):
            with self.assertRaisesRegex(ValueError, "Checksum"):
                models.download(starter, target)
            self.assertFalse(target.exists())
            self.assertFalse(list(self.folder.glob("*.part")))
        with patch("urllib.request.urlopen", return_value=io.BytesIO(data)):
            models.download(starter, target)
        self.assertEqual(target.read_bytes(), data)

    def test_private_prompt_and_cleanup(self):
        seen = []

        def fake_process(args, **kwargs):
            path = Path(args[args.index("-f") + 1])
            seen.append(path)
            self.assertIn("--offline", args)
            self.assertNotIn("sensitive", str(args))
            self.assertNotIn("LLAMA_ARG_RPC", kwargs["env"])
            self.assertIn("sensitive", path.read_text())
            return subprocess.CompletedProcess(args, 0, b"draft</think>Answer [1] [end of text]", b"")

        with patch.dict(os.environ, LLAMA_ARG_RPC="remote"), patch("subprocess.run", fake_process):
            result = inference.answer(self.model, "sensitive", "", [], True)
        self.assertEqual(result, "Answer [1]")
        self.assertFalse(seen[0].exists())

    def test_invalid_embedding_output(self):
        for output in ("bad", "[[]]", "[[1],[1]]", "[[NaN]]"):
            with patch("inference.run", return_value=output), self.assertRaises(ValueError):
                inference.embed(self.model, ["test"], True)

    def test_cache_identity_and_recovery(self):
        passages = [Passage("piano", 0, 1)]
        with patch("inference.CACHE", self.folder), patch("inference.embed", return_value=[[1]]) as enc:
            for _ in range(2):
                inference.index_vectors(self.model, passages, True, True)
            self.assertEqual(enc.call_count, 1)
            path = inference.cache_file(self.model, passages)
            self.assertNotIn("piano", path.read_text())
            path.write_text("invalid")
            inference.index_vectors(self.model, passages, True, True)
            self.model.write_bytes(b"GGUFnew")
            inference.index_vectors(self.model, passages, True, True)
            inference.index_vectors(self.model, [Passage("violin", 0, 1)], True, True)
            self.assertEqual(enc.call_count, 4)

    def test_interactive_flow(self):
        commands = ["Why the second take?", "/sources", "/follow How long?", "/quit"]
        with patch("builtins.input", side_effect=commands), patch("inference.check_tools"), \
                patch("inference.answer", return_value="A reply [1]") as answer:
            rag.main(["--offline", "--keyword", "--model", str(self.model)])
        self.assertEqual(answer.call_count, 2)
        self.assertEqual(answer.call_args.args[2], commands[0])
        self.assertIn("the silence made her expect the chord", self.output.getvalue())


if __name__ == "__main__":
    unittest.main()
