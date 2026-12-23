"""Ask questions about one plain-text book with local llama.cpp models."""

import argparse
import http.client
import re
import sys
from pathlib import Path

import inference
from models import CHAT, EMBED, ROOT, prepare
from retrieval import Index, split_book

EXAMPLE = ROOT / "examples" / "listening.txt"


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", nargs="?", type=Path, help="UTF-8 text file (default: sample notebook)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--setup", action="store_true", help="download missing starter models and exit")
    mode.add_argument("--ask", metavar="QUESTION", help="answer one question and exit")
    mode.add_argument("--search", metavar="WORDS", help="show keyword matches without models and exit")
    parser.add_argument("--model", type=Path, help="path to your own GGUF chat model")
    retrieval = parser.add_mutually_exclusive_group()
    retrieval.add_argument("--embedding-model", type=Path, help="local GGUF embedding model")
    retrieval.add_argument("--keyword", action="store_true", help="skip the embedding model")
    parser.add_argument("--offline", action="store_true", help="never offer or attempt downloads")
    parser.add_argument("--cache", action="store_true", help="save and reuse passage embeddings locally")
    parser.add_argument("--cpu", action="store_true", help="disable GPU acceleration")
    args = parser.parse_args(argv)
    if args.ask is not None and not 1 <= len(args.ask.strip()) <= 400:
        parser.error("--ask requires a question of 1–400 characters.")
    if args.setup and args.book:
        parser.error("--setup does not take a book. Run it separately.")
    return args


def read_book(path):
    if path.suffix.casefold() in (".pdf", ".epub", ".docx", ".rtf"):
        raise ValueError("Convert the book to UTF-8 plain text first. See docs/books.md.")
    if not path.is_file():
        raise ValueError(f"Book not found: {path}. Put quotes around paths with spaces.")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("Save the book as UTF-8 plain text. See docs/books.md.") from None
    if "\x00" in text or text.startswith("%PDF-"):
        raise ValueError("This looks like a binary file. Export UTF-8 plain text first.")
    if not text.strip():
        raise ValueError("This book is empty. Check the text conversion or OCR.")
    return split_book(text)


def show_sources(passages, full=False):
    for i, p in enumerate(passages, 1):
        print(f"[{i}] {p.location()}")
        if full:
            print(re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", p.text).strip() + "\n")


def chat(args, index, model, encoder):
    previous, sources = "", []
    if args.ask is None:
        print("Ask about the book. /sources shows the last passages, /help lists commands, /quit exits.")
        if not args.book:
            print("Try: Why did Clara prefer the second take?")
    while True:
        question = (args.ask if args.ask is not None else input("\nYou > ")).strip()
        if args.ask is None:
            if question == "/quit":
                return
            if question == "/help":
                print("Each question starts fresh. Type /follow followed by a question to include "
                      "the previous question. /sources shows passages. /quit exits.")
                continue
            if question == "/follow" or (question.startswith("/follow ") and not previous):
                print("Ask a first question, then type /follow followed by your next question.")
                continue
            if question == "/sources":
                if not sources:
                    print("No passages to show yet.")
                show_sources(sources, full=True)
                continue
            if not question:
                continue
        follow = args.ask is None and question.startswith("/follow ")
        if follow:
            question = question[len("/follow "):].strip()
        if not question or len(question) > 400:
            if args.ask is not None:
                raise ValueError("Enter a question of 1–400 characters.")
            print("Please ask a question of 1–400 characters.")
            continue
        context = previous if follow else ""
        query = (context + " " + question).strip()
        vector = None
        if encoder:
            prefix = inference.BGE_PREFIX if "bge-small-en" in encoder.name.lower() else ""
            vector = inference.embed(encoder, [prefix + query], args.cpu)[0]
        sources = index.search(query, vector)
        if sources:
            print("Reading the selected passages…", flush=True)
            try:
                result = inference.answer(model, question, context, sources, args.cpu)
            except ValueError as error:
                if args.ask is not None:
                    show_sources(sources, full=True)
                    raise
                print(f"Could not generate an answer. {error} Type /sources to read the passages.")
                continue
            print(f"\n{result}\n\nPassages sent to the model")
            show_sources(sources, full=args.ask is not None)
        else:
            print("No keyword matches. Try a name or phrase from the book.")
        previous = question
        if args.ask is not None:
            return


def main(argv=None):
    args = arguments(argv)
    if not args.setup:
        path = (args.book or EXAMPLE).expanduser()
        passages = read_book(path)
        print(f"{path.name} · {len(passages)} passages")
        if args.search is not None:
            hits = Index(passages).search(args.search)
            if not hits:
                print("No keyword matches.")
            show_sources(hits, full=True)
            return
    inference.check_tools(not args.keyword)
    requests = [(CHAT, args.model)]
    if not args.keyword:
        requests.append((EMBED, args.embedding_model))
    paths = prepare(requests, setup=args.setup, offline=args.offline)
    if args.setup:
        print("Model files ready. To try the example, run the same command without --setup.")
        return
    model = paths[0]
    encoder = None if args.keyword else paths[1]
    print(f"Chat: {model.name} · Search: " + (f"keywords + {encoder.name}" if encoder else "keywords"))
    vectors = inference.index_vectors(encoder, passages, args.cpu, args.cache) if encoder else None
    chat(args, Index(passages, vectors), model, encoder)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, http.client.HTTPException) as error:
        sys.exit(f"\nCould not continue: {error}")
    except EOFError:
        print("\nGoodbye.")
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(130)
