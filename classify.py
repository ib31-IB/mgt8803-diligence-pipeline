"""Use an OpenAI model to classify each parsed document and pull out its key entities.

Pipeline:  parse.py  ->  classify.py  ->  records.py / extract.py

For every document in parsed/pages.jsonl, the model reads the document and returns:
  - categories     one or more of: financial, legal, tax, operational,
                   communications, reconciliations
  - document_type  e.g. "board minutes", "payroll summary"
  - record_types   which records.py schemas apply
  - dates, organizations, individuals  (each with what it refers to)

Long documents (big ledgers and registers) are sent as an excerpt: the first
MAX_PROMPT_CHARS characters, with a note saying how much was left out.
Documents are sent WORKERS at a time.

Results go to parsed/classifications.jsonl (one line per document). A document whose
content has not changed since the last run (same sha256) is not sent again, and results
are saved even if the run is interrupted.

Needs an LLM key in your shell: GEMINI_API_KEY (free) or OPENAI_API_KEY - see llm.py.
Run:  python classify.py            (--force to reclassify everything)
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum
from pathlib import Path
from typing import Optional

import openai

import llm
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
PAGES_FILE = HERE / "parsed" / "pages.jsonl"
OUTPUT_FILE = HERE / "parsed" / "classifications.jsonl"

MODEL = llm.describe()
SCHEMA_VERSION = 2            # bump when record types change, so old results are redone
MAX_PROMPT_CHARS = 30_000     # longer documents are sent as an excerpt
WORKERS = llm.WORKERS         # requests in flight at once (2 on the Gemini free tier)


# ---------------------------------------------------------------- output schema
class Category(str, Enum):
    financial = "financial"
    legal = "legal"
    tax = "tax"
    operational = "operational"
    communications = "communications"
    reconciliations = "reconciliations"


class RecordType(str, Enum):
    """Structured record schemas that records.py can extract (see records.py)."""
    invoice = "invoice"
    payment = "payment"
    financial_statement_line = "financial_statement_line"
    earnings_adjustment = "earnings_adjustment"
    budget_variance = "budget_variance"
    payroll_line = "payroll_line"
    contract_terms = "contract_terms"
    meeting_minutes = "meeting_minutes"
    bank_transaction = "bank_transaction"
    correspondence = "correspondence"
    tax_matter = "tax_matter"


class DateMention(BaseModel):
    date: str = Field(description="ISO format: YYYY-MM-DD, YYYY-MM or YYYY")
    refers_to: str = Field(description="What the date is, e.g. 'board meeting', 'invoice date'")
    page: int


class Organization(BaseModel):
    name: str
    role: str = Field(description="Role in the document, e.g. 'target company', 'vendor', 'former landlord'")


class Individual(BaseModel):
    name: Optional[str] = Field(description="Person's name, or null if only a role is given")
    role: str = Field(description="Title or role, e.g. 'CEO', 'employee receiving severance'")


class Classification(BaseModel):
    categories: list[Category] = Field(description="Every category that applies; at least one")
    category_reasons: str = Field(description="One or two sentences on why these categories apply")
    document_type: str = Field(description="Short lowercase label, e.g. 'board minutes'")
    record_types: list[RecordType] = Field(
        description="Every structured record type the document contains data for; empty if none")
    summary: str = Field(description="One-sentence summary of the document")
    dates: list[DateMention]
    organizations: list[Organization]
    individuals: list[Individual]


SYSTEM = """You classify documents from a private-equity due-diligence data room.

Categories (assign every one that applies; a document often has several):
- financial: income statements, balance sheets, management accounts, budgets, \
earnings adjustments, payroll costs, invoices and payments
- legal: contracts, employment or executive terms, settlements, disputes, releases, \
board resolutions with legal effect
- tax: tax returns, tax provisions, tax liabilities or tax treatment of items
- operational: headcount, staffing, systems and projects, vendors, day-to-day operations
- communications: minutes, memos, letters, emails, presentations written to inform \
people
- reconciliations: documents that tie one set of figures to another, e.g. budget vs \
actual, ledger vs schedule, bridges, variance analyses

Classify by what the document contains, not by the folder it sits in; the folder is \
only a hint.

Record types (list every one the document has data for; used to pick extraction schemas). \
Include the type of the document itself as well as the types of the data inside it: board \
minutes are meeting_minutes even when they also contain tables; an email is \
correspondence; an agreement is contract_terms; a tax notice is tax_matter.
- invoice: individual invoices, or listings of invoices
- payment: payments other than invoices, e.g. severance, settlement or bonus payments
- financial_statement_line: lines of an income statement, balance sheet or trial balance
- earnings_adjustment: proposed earnings / EBITDA add-backs or adjustments
- budget_variance: budget vs actual comparisons
- payroll_line: payroll figures by period and/or department
- contract_terms: contracts, employment terms, leases, settlement agreements
- meeting_minutes: minutes of board or committee meetings
- bank_transaction: bank statement or bank account activity lines
- correspondence: emails and letters
- tax_matter: tax notices, audits, assessments, disputes, filings or tax liabilities \
(a tax letter is both correspondence and tax_matter)

Long documents may be shown as an excerpt with a note on what was left out; classify \
the whole document from the excerpt and the note.

Extract:
- dates: every meaningful date (document date, meeting, invoice, contract, payment, \
period end), with what it refers to and the page it appears on. Normalize to ISO \
format. Do not list each row of a long table: summarize a repeated series as its \
first and last date (e.g. "first weekly invoice", "last weekly invoice").
- organizations: every company or institution named, with its role.
- individuals: every person named, or identified only by role (e.g. "the CEO") when \
the role refers to a specific person. Use null for the name when none is given.

Only report what the document says. Do not infer names or dates that are not there."""


# ---------------------------------------------------------------- helpers
def load_documents():
    """Group parse.py's page records into documents, in page order."""
    if not PAGES_FILE.exists():
        sys.exit(f"{PAGES_FILE} not found - run parse.py first.")
    docs = {}
    with PAGES_FILE.open(encoding="utf-8") as f:
        for line in f:
            page = json.loads(line)
            doc = docs.setdefault(page["doc_id"], {**{k: page[k] for k in (
                "doc_id", "file_name", "file_type", "file_path", "source_url", "sha256")},
                "pages": []})
            doc["pages"].append(page)
    for doc in docs.values():
        doc["pages"].sort(key=lambda p: p["page"])
    return list(docs.values())


def document_prompt(doc, max_chars=None, pages=None, part=None):
    """The document's text with page markers, plus its file metadata.

    max_chars: stop adding pages past this size and say how much was left out.
    pages / part: send only these pages, labelled e.g. "part 2 of 5" (used by records.py).
    """
    folder = str(Path(doc["doc_id"]).parent)
    parts = [f"File name: {doc['file_name']}", f"Folder: {folder}",
             f"File type: {doc['file_type']}"]
    if part:
        parts.append(f"This is {part} of the document.")
    parts += ["", "<document>"]
    size, shown = 0, 0
    page_list = doc["pages"] if pages is None else pages
    for p in page_list:
        text = p["text"] or "(no text)"
        if max_chars and shown and size + len(text) > max_chars:
            break
        if max_chars and len(text) > max_chars:            # a single very long page
            text = text[:max_chars] + "\n[... rest of this page left out ...]"
        parts += [f"=== {p['page_label']} (page {p['page']}) ===", text]
        size += len(text)
        shown += 1
    parts.append("</document>")
    if shown < len(page_list):
        total = sum(len(p["text"]) for p in page_list)
        parts.append(f"[Excerpt: showing the first {shown} of {len(page_list)} pages "
                     f"(~{size:,} of {total:,} characters). The rest continues the same "
                     f"document.]")
    return "\n".join(parts)


def load_previous():
    if not OUTPUT_FILE.exists():
        return {}
    with OUTPUT_FILE.open(encoding="utf-8") as f:
        # records made before record_types existed are redone
        return {r["doc_id"]: r for r in map(json.loads, f)
                if r.get("classification") and "record_types" in r["classification"]
                and r.get("schema_version") == SCHEMA_VERSION}


# ---------------------------------------------------------------- classify
def classify(client, doc):
    """Structured output: the response is validated against the Classification schema."""
    return llm.parse(SYSTEM, document_prompt(doc, max_chars=MAX_PROMPT_CHARS),
                     Classification, max_tokens=16000)


def main(force=False):
    llm.require()
    client = None

    previous = {} if force else load_previous()
    docs = load_documents()
    results, failed = {}, []
    todo = []
    for doc in docs:
        old = previous.get(doc["doc_id"])
        if old and old["sha256"] == doc["sha256"]:
            results[doc["doc_id"]] = old
        else:
            todo.append(doc)
    print(f"{len(results)} documents unchanged; classifying {len(todo)} with {MODEL} "
          f"({WORKERS} at a time)")

    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(classify, client, doc): doc for doc in todo}
            for n, future in enumerate(as_completed(futures), start=1):
                doc = futures[future]
                try:
                    classification, model = future.result()
                except (openai.APIError, RuntimeError) as e:   # API, schema or retry failure
                    failed.append(doc["doc_id"])
                    print(f"  [{n}/{len(todo)}] {doc['doc_id']}: FAILED - {e}")
                    continue
                results[doc["doc_id"]] = {
                    "doc_id": doc["doc_id"],
                    "sha256": doc["sha256"],
                    "schema_version": SCHEMA_VERSION,
                    "model": model,
                    "classification": classification.model_dump(mode="json"),
                }
                cats = ", ".join(c.value for c in classification.categories)
                print(f"  [{n}/{len(todo)}] {doc['doc_id']}: "
                      f"{classification.document_type} [{cats}]")
    finally:                                   # keep what was paid for, even on Ctrl-C
        OUTPUT_FILE.parent.mkdir(exist_ok=True)
        with OUTPUT_FILE.open("w", encoding="utf-8") as f:
            for doc in docs:
                if doc["doc_id"] in results:
                    f.write(json.dumps(results[doc["doc_id"]], ensure_ascii=False) + "\n")

    print(f"\nClassified {len(results)} documents -> {OUTPUT_FILE.relative_to(HERE)}")
    if failed:
        print("Failed (rerun to retry):", *failed, sep="\n  ")
    return list(results.values())


if __name__ == "__main__":
    main(force="--force" in sys.argv)
