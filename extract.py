"""Normalize and chunk the documents that parse.py extracted: the text-search index.

Pipeline:  parse.py  ->  classify.py  ->  extract.py      (tools.py searches the output)

Input:  parsed/pages.jsonl            (written by parse.py; run automatically if missing)
        parsed/classifications.jsonl  (written by classify.py; optional)
Output: fab_chunks.jsonl              one chunk per line, next to this script

Every chunk keeps the document ID, page number, file location and source link of the
page it came from, plus the document's categories, type, dates, organizations and
individuals from classify.py. Chunks never cross a page boundary, so the page number
is exact. Markdown tables are never cut mid-row; each table chunk repeats the header row.

What goes in: all narrative text, and the tables of small documents. Table chunks of
documents over MAX_TABLE_DOC_CHARS (ledgers, registers, bank logs) are left out: text
search cannot add up or filter thousands of rows, so those are queried in meridian.db.

Run:  python extract.py   (--reparse runs parse.py first, --classify runs classify.py first,
                           --verbose prints a per-document summary)
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PAGES_FILE = HERE / "parsed" / "pages.jsonl"
CLASSIFICATIONS_FILE = HERE / "parsed" / "classifications.jsonl"
OUTPUT_FILE = HERE / "fab_chunks.jsonl"

MAX_TABLE_DOC_CHARS = 20_000   # table chunks of larger documents are left out (in meridian.db)
CHUNK_SIZE = 1000     # max characters per chunk
CHUNK_OVERLAP = 150   # characters repeated between consecutive text chunks

# metadata copied from each page onto its chunks
KEEP = ["doc_id", "file_name", "file_type", "file_path", "source_url",
        "page", "page_label", "method"]


# ---------------------------------------------------------------- 1. load
def load_pages(reparse=False):
    """Read parse.py's page records, running parse.py first if needed."""
    if reparse or not PAGES_FILE.exists():
        import parse
        parse.main()
    with PAGES_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_labels(pages, run_classify=False):
    """Return {doc_id: chunk fields} from classify.py's output.

    A classification is used only if it was made from the current version of the
    document (same sha256); otherwise the document's label fields are left empty.
    """
    if run_classify:
        import classify
        classify.main()
    if not CLASSIFICATIONS_FILE.exists():
        print("No parsed/classifications.jsonl - chunks will have no categories "
              "(run classify.py, or extract.py --classify).")
        return {}

    current = {p["doc_id"]: p["sha256"] for p in pages}
    labels = {}
    with CLASSIFICATIONS_FILE.open(encoding="utf-8") as f:
        for rec in map(json.loads, f):
            if current.get(rec["doc_id"]) != rec["sha256"]:
                print(f"  {rec['doc_id']}: classification is out of date, ignored")
                continue
            c = rec["classification"]
            labels[rec["doc_id"]] = {
                "categories": c["categories"],
                "document_type": c["document_type"],
                "dates": sorted({d["date"] for d in c["dates"]}),
                "organizations": [o["name"] for o in c["organizations"]],
                "individuals": [i["name"] or i["role"] for i in c["individuals"]],
            }
    return labels


EMPTY_LABELS = {"categories": [], "document_type": None, "dates": [],
                "organizations": [], "individuals": []}


# ---------------------------------------------------------------- 2. normalize
def normalize_text(text):
    """Unicode-normalize, unify quotes/dashes, and collapse whitespace (keeps line breaks)."""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.translate(str.maketrans({
        "‘": "'", "’": "'", "“": '"', "”": '"',
        "–": "-", "—": "-", " ": " ",
    }))
    text = re.sub(r"[ \t]+", " ", text)          # runs of spaces/tabs -> one space
    text = re.sub(r" *\n *", "\n", text)         # trim spaces around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)       # at most one blank line
    return text.strip()


def _caption(buffer, max_lines=3, max_len=80):
    """Short lines directly above a table (title, heading, date), stopping at a blank line."""
    lines = [l.strip() for l in buffer]
    while lines and not lines[-1]:
        lines.pop()
    caption = []
    for line in reversed(lines):
        if not line or len(line) > max_len or len(caption) == max_lines:
            break
        caption.insert(0, line.lstrip("#").strip())
    return caption


def split_blocks(text):
    """Split page text into ('text', str, None) and ('table', [lines], caption) blocks, in order.

    Each table carries the short lines just above it as its caption. If those lines are
    all the text before the table, they are not repeated as a separate text block.
    """
    blocks, buffer, table = [], [], []
    caption = []

    def flush_text():
        body = [l for l in buffer if l.strip()]
        if body and [l.strip().lstrip("#").strip() for l in body] != caption:
            blocks.append(("text", "\n".join(buffer).strip(), None))
        buffer.clear()

    for line in text.split("\n"):
        if line.startswith("|"):
            if not table:
                caption = _caption(buffer)
                flush_text()
            table.append(line)
            continue
        if table:
            blocks.append(("table", list(table), "\n".join(caption) or None))
            table.clear()
            caption = []
        buffer.append(line)
    if table:
        blocks.append(("table", list(table), "\n".join(caption) or None))
        caption = []
    flush_text()
    return blocks


# ---------------------------------------------------------------- 3. chunk
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split on paragraph/line boundaries; hard-split only paragraphs longer than `size`."""
    pieces = []
    for p in re.split(r"\n\s*\n", text):
        p = p.strip()
        while len(p) > size:
            cut = p.rfind("\n", 0, size)
            cut = cut if cut > 0 else p.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            pieces.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            pieces.append(p)

    chunks, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail   # start on a word
            current = f"{tail}\n\n{piece}" if tail else piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


def chunk_table(lines, caption=None, size=CHUNK_SIZE):
    """Group whole rows; every chunk starts with the caption, header row and separator."""
    header = lines[:2] if len(lines) > 1 and set(lines[1]) <= set("|-: ") else lines[:1]
    rows = lines[len(header):]
    prefix = ([caption] if caption else []) + header
    base = sum(len(l) + 1 for l in prefix)

    chunks, current = [], []
    for row in rows:
        if current and base + sum(len(r) + 1 for r in current) + len(row) > size:
            chunks.append("\n".join(prefix + current))
            current = []
        current.append(row)
    if current or not chunks:
        chunks.append("\n".join(prefix + current))
    return chunks


def chunk_page(page, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Normalize one page and return its chunks as (content_type, text) pairs."""
    pieces = []
    for kind, content, caption in split_blocks(normalize_text(page["text"])):
        if kind == "table":
            pieces += [("table", c) for c in chunk_table(content, caption, size)]
        else:
            pieces += [("text", c) for c in chunk_text(content, size, overlap)]
    return pieces


# ---------------------------------------------------------------- pipeline
def build_chunks(pages, labels=None):
    """Chunk every page. Table chunks from large documents are left out (see main)."""
    labels = labels or {}
    doc_size = {}
    for page in pages:
        doc_size[page["doc_id"]] = doc_size.get(page["doc_id"], 0) + len(page["text"])
    records, empty, dropped = [], [], {}
    for page in pages:
        if not page.get("text", "").strip():
            empty.append(f"{page['doc_id']} {page['page_label']} ({page['method']})")
            continue
        for i, (content_type, text) in enumerate(chunk_page(page)):
            if content_type == "table" and doc_size[page["doc_id"]] > MAX_TABLE_DOC_CHARS:
                dropped[page["doc_id"]] = dropped.get(page["doc_id"], 0) + 1
                continue
            records.append({
                "chunk_id": f"{page['doc_id']}::p{page['page']}::c{i}",
                **{k: page[k] for k in KEEP},
                **labels.get(page["doc_id"], EMPTY_LABELS),
                "chunk_index": i,
                "content_type": content_type,
                "text": text,
                "n_chars": len(text),
            })
    return records, empty, dropped


def main(reparse=False, run_classify=False):
    pages = load_pages(reparse)
    labels = load_labels(pages, run_classify)
    chunks, empty, dropped = build_chunks(pages, labels)

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for rec in chunks:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    df = pd.DataFrame(chunks)
    print(f"{len(chunks):,} chunks from {df['doc_id'].nunique()} documents -> {OUTPUT_FILE.name}")
    by_type = df.groupby("content_type").size().to_dict()
    print(f"  text chunks: {by_type.get('text', 0):,}   table chunks: {by_type.get('table', 0):,}")
    if dropped:
        print(f"  left out {sum(dropped.values()):,} table chunks from {len(dropped)} large "
              f"documents (> {MAX_TABLE_DOC_CHARS:,} chars) - query those tables in meridian.db")
    if "--verbose" in sys.argv:
        summary = df.groupby("doc_id").agg(pages=("page", "nunique"),
                                           chunks=("chunk_id", "count"),
                                           categories=("categories", "first"))
        summary["categories"] = [", ".join(c) or "-" for c in summary["categories"]]
        print(summary.to_string())
    if empty:
        print("\nPages with no text (not chunked):", *empty, sep="\n  ")
    return df


if __name__ == "__main__":
    chunks_df = main(reparse="--reparse" in sys.argv, run_classify="--classify" in sys.argv)
