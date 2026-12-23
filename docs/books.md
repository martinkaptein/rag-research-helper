# Preparing a book for research

The helper reads **one UTF-8 plain-text file at a time**. Use a copy of a book you have permission to process. Keep the original edition handy for checking quotations, page numbers and musical examples. Work locally if your source is confidential.

## From a text editor

Copy a chapter into a plain-text editor. In macOS TextEdit, choose **Format → Make Plain Text** before saving. Save as UTF-8 with a `.txt` extension. Renaming a PDF or Word file does not convert it.

## From an EPUB

In [Calibre](https://calibre-ebook.com/), choose **Add books**, select your EPUB, then **Convert books**. Choose **TXT** as the output format. When conversion finishes, save the TXT version to a folder you can find.

If you have the [Calibre command-line tools](https://manual.calibre-ebook.com/generated/en/ebook-convert.html), you can also run this from the book's folder.

```sh
ebook-convert "My Book.epub" "My Book.txt"
```

## From a PDF

Can you select a paragraph and paste it into a text editor in the correct order? If so, try copying a chapter first. For a whole book on a Mac, [Poppler](https://formulae.brew.sh/formula/poppler) includes a text extraction tool.

```sh
brew install poppler
pdftotext -enc UTF-8 "My Book.pdf" "My Book.txt"
```

If the pages are images, use **optical character recognition (OCR)** first. The following example makes a new searchable PDF, then extracts the text from all pages, including pages that already had text. It assumes English.

```sh
brew install ocrmypdf poppler
ocrmypdf --skip-text --rotate-pages --deskew "Scan.pdf" "Searchable.pdf"
pdftotext -enc UTF-8 "Searchable.pdf" "My Book.txt"
```

For German, install the Tesseract language data (on Homebrew, `brew install tesseract-lang`) and add `-l deu` after `ocrmypdf`. For mixed German and English, use `-l deu+eng`. See the [OCRmyPDF cookbook](https://ocrmypdf.readthedocs.io/en/latest/cookbook.html) for other options, including correcting an existing poor OCR layer.

## Before asking questions

1. Read a few paragraphs at the beginning, middle and end. Check columns, footnotes, accented characters and hyphenated words. Repeated headers can dominate searches.
2. Keep headings and blank lines between paragraphs. If printed page numbers matter, insert distinctive markers such as `[printed p. 42]` at verified boundaries. The helper treats them as ordinary text.
3. Check difficult names and technical terms. A search for *Scriabin* may miss *Skrjabin*, *Скрябин* or an OCR typo. Try the spelling in your edition.
4. Save the text file. In the **project folder**, run `python3 rag.py "/path/to/My Book.txt" --search "a distinctive name"`. See whether it finds the passage you expected.

## A practical reading workflow

Start with one chapter and a question whose answer you know. For a chapter on aesthetics, try *How does the author define the sublime?* Check `/sources`, then ask a narrower question using a phrase from the passage. Use a new question for a new subject. `/follow` passes only the previous question along with the new one.

For an argument across several chapters, check individual claims in each chapter and compare your notes. A short retrieval result cannot establish an author's position throughout a book. Scores, illustrations, diagrams and page layout are lost in a text conversion. Verify them in the original.

[Back to the quick start](../README.md)
