# Due-diligence document pipeline (MGT 8803)

Turns a private-equity data room into classified documents, structured records and a
SQL database that an AI agent can search and query, with every fact traceable to its
source page.

Data: the Meridian data room from the
[Finance Agents Benchmark](https://github.com/SecondState-ai/finance-agents-benchmark)
(fictional company, data licensed CC BY 4.0). `parse.py` downloads it; it is not stored
in this repository.

## Pipeline

| Step | Script | Uses an LLM? | Output |
|---|---|---|---|
| Tier 1: download, raw text extraction, OCR | `parse.py` | No (Tesseract for scans) | `data/meridian/`, `parsed/pages.jsonl` |
| Tier 2: classification and entities | `classify.py` | Yes | `parsed/classifications.jsonl` |
| Tier 2: structured records (finance, tax, legal, operations) | `records.py` | Yes | `parsed/records.jsonl` |
| SQL database | `database.py` | No | Postgres, or `meridian.db` (SQLite) |
| Text-search index | `extract.py` | No | `fab_chunks.jsonl` |
| Agent tools: search and read-only SQL | `tools.py` | No | - |

`llm.py` holds the LLM settings, so the provider can be changed without editing the
other scripts.

## Setup

```bash
pip install -r requirements.txt
brew install tesseract            # optional: OCR for scanned pages
```

Environment variables:

| Variable | Needed for | Example |
|---|---|---|
| `GEMINI_API_KEY` or `OPENAI_API_KEY` | `classify.py`, `records.py` | from aistudio.google.com or platform.openai.com |
| `DATABASE_URL` | Postgres (optional; SQLite otherwise) | `postgresql://user@localhost:5432/diligence` |

## Run

```bash
python parse.py
python classify.py
python records.py
python database.py
python extract.py

python tools.py search "landlord settlement release"
python tools.py sql "SELECT * FROM _catalog LIMIT 10"
```

## Design choices

- An LLM is used only where reading comprehension is needed: classifying documents,
  mapping table columns to fields, and extracting facts from contracts, minutes and
  letters. Table rows are converted by code, so their values are copied exactly.
- Extracted values are checked against the cited source page; missing information is
  `null`, and anything ambiguous or unverifiable is marked `needs_review`.
- Records are grouped into four branches (finance, tax, legal, operations) and stored
  as `<branch>__<record type>` tables.
