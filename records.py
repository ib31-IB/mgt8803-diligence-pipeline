"""LLM agent: turn each document into structured JSON records using the right schema.

Pipeline:  parse.py  ->  classify.py  ->  records.py  ->  database.py

classify.py lists the record types each document contains (invoice, payment,
payroll_line, ...). Then, by file type:

  Tables (every spreadsheet/CSV table, and PDF/Word tables of MIN_MAPPED_ROWS+ rows such
  as bank statements): the LLM sees each table's title, header and a few sample rows
  ONCE and maps columns to schema fields. Python converts every row, so values come
  straight from the cells and size does not matter. Mappings are checked: columns must
  exist in the header, and table-wide values must be stated in the title or header.
  extraction_method = "table_mapping"

  Everything else (contracts, minutes, emails, single invoices, letters): the model gets
  the document text plus the schema and returns one JSON record per item.
  extraction_method = "llm"

Rules the model follows:
  - never invent: anything not written in the document is null
  - anything ambiguous is filled in literally and flagged for review

Python then checks every record against the source page:
  - each number, date and name/reference must appear on the page it cites
  - totals must add up where the schema allows (subtotal + tax = total, ...)
A record with any flag (from the model or the checks) gets verification_status
"needs_review"; the rest are "unverified" (no person has checked them yet).

Size limits (LLM path only):
  - Row-type records (invoices, payments, bank lines, ...) are extracted in batches of
    about BATCH_CHARS characters, so one answer never gets too long.
  - Non-spreadsheet documents over MAX_DOC_CHARS (the two bank-activity PDF logs) are
    skipped and listed; their tables are still queryable through database.py.

Out:  parsed/records.jsonl   one record per line
      parsed/records_cache.jsonl   raw model output, reused while a document is unchanged

Needs an LLM key (GEMINI_API_KEY or OPENAI_API_KEY, see llm.py) - only for work not
already in the cache.
Run:  python records.py            (--force to re-extract everything)
"""

import calendar
import json
import os
import re
import sys
import typing
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd
from pydantic import BaseModel, Field, create_model

import classify
import llm
from classify import RecordType
from database import collect_tables
from extract import chunk_page, normalize_text

HERE = Path(__file__).resolve().parent
CLASSIFICATIONS_FILE = HERE / "parsed" / "classifications.jsonl"
CACHE_FILE = HERE / "parsed" / "records_cache.jsonl"
OUTPUT_FILE = HERE / "parsed" / "records.jsonl"

MODEL = llm.describe()
MAX_DOC_CHARS = 60_000     # larger documents are skipped (load them with pandas instead)
BATCH_CHARS = 12_000       # document text per request for row-type records
WORKERS = llm.WORKERS      # requests in flight at once (2 on the Gemini free tier)


# ================================================================ field helpers
def _text(desc):
    return Field(description=f"{desc}. Null if not stated.")


def _verbatim(desc):
    return Field(description=f"{desc}, copied exactly as written. Null if not stated.")


def _date(desc):
    return Field(description=f"{desc}. ISO format: YYYY-MM-DD, or YYYY-MM / YYYY if the "
                             "document gives no day. Null if not stated.")


def _amount(desc):
    return Field(description=f"{desc}. Plain number, no symbols or separators; negative if "
                             "shown in parentheses or with a minus sign. Null if not stated.")


def _currency():
    return Field(description="ISO currency code (e.g. 'USD') if the document states it, "
                             "e.g. in a column header or with a '$' sign. Null otherwise.")


# ================================================================ schemas
class ReviewFlag(BaseModel):
    field: str = Field(description="Name of the field the issue is about")
    issue: str = Field(description="What is ambiguous, conflicting or uncertain")


class RecordBase(BaseModel):
    source_page: Optional[int] = Field(
        description="Page number from the '(page N)' marker where this record's data appears")
    review_flags: list[ReviewFlag] = Field(
        description="One entry per ambiguous or uncertain field; empty list if none")


class Invoice(RecordBase):
    invoice_number: Optional[str] = _verbatim("Invoice number or document reference")
    vendor: Optional[str] = _verbatim("Party that issued the invoice")
    customer: Optional[str] = _verbatim("Party that was billed")
    invoice_date: Optional[str] = _date("Invoice date")
    service_period: Optional[str] = _text("Contract or service dates/period, as written")
    description: Optional[str] = _text("What was invoiced")
    subtotal: Optional[float] = _amount("Amount before tax")
    sales_tax: Optional[float] = _amount("Sales tax or VAT")
    total: Optional[float] = _amount("Total amount of the invoice")
    payment_date: Optional[str] = _date("Date the invoice was paid")
    currency: Optional[str] = _currency()


class Payment(RecordBase):
    payment_reference: Optional[str] = _verbatim("Payment or document reference")
    payment_type: Optional[str] = _text("Kind of payment, e.g. 'severance', 'settlement'")
    payer: Optional[str] = _verbatim("Party that paid")
    payee: Optional[str] = _verbatim("Party that received the payment")
    payment_date: Optional[str] = _date("Date paid")
    amount: Optional[float] = _amount("Amount paid")
    currency: Optional[str] = _currency()
    description: Optional[str] = _text("Purpose of the payment")


class FinancialStatementLine(RecordBase):
    statement: Optional[str] = _text("Statement, e.g. 'income statement', 'balance sheet', "
                                    "'year-to-date income statement'")
    period: Optional[str] = _date("Period or balance date the line belongs to")
    account_id: Optional[str] = _verbatim("Account number")
    line_item: Optional[str] = _verbatim("Line caption")
    amount: Optional[float] = _amount("Amount, when the statement shows a single amount column")
    debit: Optional[float] = _amount("Debit amount, when shown")
    credit: Optional[float] = _amount("Credit amount, when shown")
    currency: Optional[str] = _currency()


class EarningsAdjustment(RecordBase):
    adjustment: Optional[str] = _verbatim("Name of the adjustment / add-back")
    period: Optional[str] = _date("Period the adjustment relates to")
    proposed_addback: Optional[float] = _amount("Proposed add-back amount")
    ledger_expense: Optional[float] = _amount("Expense recorded in the ledger")
    rationale: Optional[str] = _text("Management's stated rationale, summarized faithfully")
    proposed_by: Optional[str] = _text("Who proposes the adjustment, e.g. 'management'")
    currency: Optional[str] = _currency()


class BudgetVariance(RecordBase):
    period: Optional[str] = _date("Period (month or year)")
    line_item: Optional[str] = _verbatim("Line caption")
    budget: Optional[float] = _amount("Budget amount")
    actual: Optional[float] = _amount("Actual amount")
    variance: Optional[float] = _amount("Variance as stated in the document")
    currency: Optional[str] = _currency()


class PayrollLine(RecordBase):
    period: Optional[str] = _date("Payroll period")
    department: Optional[str] = _verbatim("Department")
    headcount: Optional[float] = _amount("Headcount")
    salary: Optional[float] = _amount("Salary")
    benefits: Optional[float] = _amount("Benefits")
    bonus_expense: Optional[float] = _amount("Bonus expense")
    bonus_payable: Optional[float] = _amount("Bonus payable")
    severance: Optional[float] = _amount("Severance")
    total_paid: Optional[float] = _amount("Total paid")
    currency: Optional[str] = _currency()


class KeyAmount(BaseModel):
    description: str = Field(description="What the amount is, e.g. 'annual base salary'")
    amount: Optional[float] = _amount("The amount")
    currency: Optional[str] = _currency()


class ContractTerms(RecordBase):
    agreement_type: Optional[str] = _text("Kind of agreement, e.g. 'employment terms', 'lease'")
    parties: list[str] = Field(description="Every party named, exactly as written")
    effective_date: Optional[str] = _date("Date the terms take effect or are dated")
    end_date: Optional[str] = _date("Expiry or end date")
    governing_law: Optional[str] = _text("Governing law")
    key_amounts: list[KeyAmount] = Field(description="Every amount the terms set; empty if none")
    key_terms: list[str] = Field(description="Material terms and restrictions, one short "
                                             "sentence each, faithful to the text")


class MeetingMinutes(RecordBase):
    meeting_body: Optional[str] = _text("Body that met, e.g. 'board of managers'")
    meeting_date: Optional[str] = _date("Meeting date")
    attendees: list[str] = Field(description="People named as attending, exactly as written")
    decisions: list[str] = Field(description="Decisions or resolutions, one short sentence each")
    action_items: list[str] = Field(description="Follow-up actions, one short sentence each")


class BankTransaction(RecordBase):
    transaction_date: Optional[str] = _date("Transaction date")
    bank_account: Optional[str] = _verbatim("Account number or label, e.g. '****4102'")
    reference: Optional[str] = _verbatim("Transaction reference")
    counterparty: Optional[str] = _verbatim("Counterparty")
    description: Optional[str] = _text("Narrative or description, if any")
    debit: Optional[float] = _amount("Amount in the column labelled debit")
    credit: Optional[float] = _amount("Amount in the column labelled credit")
    running_balance: Optional[float] = _amount("Running or closing balance after the line")
    currency: Optional[str] = _currency()


class Correspondence(RecordBase):
    sender: Optional[str] = _verbatim("Sender")
    recipients: list[str] = Field(description="Recipients, exactly as written")
    sent_date: Optional[str] = _date("Date sent")
    subject: Optional[str] = _verbatim("Subject line")
    key_points: list[str] = Field(description="What the message says, one short sentence "
                                              "per point, faithful to the text")
    amounts_mentioned: list[KeyAmount] = Field(description="Every amount mentioned; empty if none")
    commitments_or_requests: list[str] = Field(description="Commitments made, approvals given "
                                                           "or requests asked; empty if none")


class TaxMatter(RecordBase):
    tax_type: Optional[str] = _text("Kind of tax, e.g. 'use tax', 'sales tax', 'income tax'")
    taxing_authority: Optional[str] = _verbatim("Tax authority")
    taxpayer: Optional[str] = _verbatim("Taxpayer")
    jurisdiction: Optional[str] = _text("State or country, e.g. 'Ohio'")
    tax_period: Optional[str] = _text("Tax period(s) covered, as written, e.g. '2022-2023'")
    reference: Optional[str] = _verbatim("Case, notice or correspondence reference")
    document_date: Optional[str] = _date("Date of the notice, letter or filing")
    stage: Optional[str] = _text("Stage as the document states it, e.g. 'preliminary audit "
                                 "findings', 'final assessment', 'objection', 'filed return'")
    tax_amount: Optional[float] = _amount("Tax amount (excluding interest and penalties)")
    interest_and_penalties: Optional[float] = _amount("Interest and/or penalties, as stated")
    total_amount: Optional[float] = _amount("Total amount stated")
    currency: Optional[str] = _currency()
    taxpayer_position: Optional[str] = _text("Taxpayer's stated position, e.g. 'disputes the "
                                             "proposed assessment'")
    payment_or_collection_status: Optional[str] = _text("Payment or collection status as stated, "
                                                        "e.g. 'collection paused pending review'")
    open_items: list[str] = Field(description="Outstanding actions, missing documents or "
                                              "unresolved points, one short sentence each")


# record type -> (schema, default domain, extra instructions)
# domain = which branch the record belongs to: finance, tax, legal or operations
SCHEMAS = {
    RecordType.invoice: (Invoice, "finance", "One record per invoice (each row of an invoice list)."),
    RecordType.payment: (Payment, "finance", "One record per payment (each row of a payment list)."),
    RecordType.financial_statement_line: (FinancialStatementLine, "finance",
        "One record per statement line, including subtotal lines such as 'Gross profit'."),
    RecordType.earnings_adjustment: (EarningsAdjustment, "finance", "One record per adjustment."),
    RecordType.budget_variance: (BudgetVariance, "finance",
        "One record per budget-vs-actual row; skip grand-total rows."),
    RecordType.payroll_line: (PayrollLine, "operations", "One record per payroll row."),
    RecordType.contract_terms: (ContractTerms, "legal", "One record per agreement."),
    RecordType.meeting_minutes: (MeetingMinutes, None, "One record per meeting."),
    RecordType.bank_transaction: (BankTransaction, "finance",
        "One record per bank line, including opening/closing balance lines. Copy the debit "
        "and credit columns exactly as labelled; do not reinterpret them as money in or out."),
    RecordType.correspondence: (Correspondence, None, "One record per message or letter."),
    RecordType.tax_matter: (TaxMatter, "tax",
        "One record per tax matter (one notice, assessment, dispute or filing). Keep tax, "
        "interest and penalties separate only if the document separates them."),
}

# these need the whole document in one request; the rest are extracted in batches
WHOLE_DOCUMENT_TYPES = {RecordType.contract_terms, RecordType.meeting_minutes,
                        RecordType.correspondence, RecordType.earnings_adjustment,
                        RecordType.tax_matter}

# ---------------------------------------------------------------- domains (the four branches)
DOMAINS = ("finance", "tax", "legal", "operations")
DOMAIN_PREFIX = {"finance": "FIN", "tax": "TAX", "legal": "LEG", "operations": "OPS"}
CATEGORY_TO_DOMAIN = {"tax": "tax", "legal": "legal", "financial": "finance",
                      "operational": "operations"}          # in priority order
TAX_WORD = re.compile(r"\btax(es|ation)?\b", re.I)
TAX_HINT_FIELDS = ("line_item", "counterparty", "description", "payment_type", "payee",
                   "adjustment", "reference")


def record_domain(record_type, record, doc_categories):
    """Which branch a record goes to.

    1. Record types with a fixed domain use it (contracts -> legal, payroll -> operations,
       tax matters -> tax, invoices / ledger / bank lines -> finance) - except that a
       finance row whose caption, counterparty or description mentions tax goes to tax
       (income-tax lines, payments to a tax authority).
    2. Minutes and correspondence follow the document's categories from classify.py, in
       the order tax, legal, finance, operations; operations if none applies.
    """
    default = SCHEMAS[record_type][1]
    if default == "finance":
        if any(isinstance(record.get(f), str) and TAX_WORD.search(record[f]) for f in TAX_HINT_FIELDS):
            return "tax"
        return default
    if default:
        return default
    for category, domain in CATEGORY_TO_DOMAIN.items():
        if category in doc_categories:
            return domain
    return "operations"

SYSTEM = """You extract structured records from private-equity due-diligence documents into \
the JSON schema provided. Record type: {record_type}. {extra}

Rules:
1. Use only information written in the document. Never guess, infer or calculate a value \
that is not written - for example, do not compute a subtotal from a total and a tax \
amount. A field that is not stated is null.
2. If a value is written but ambiguous - unclear which field it belongs to, conflicting \
values, unclear which party is which, unclear whether an amount includes tax - fill in \
the most literal reading and add a review flag naming the field and the issue. If no \
reading is clearly better, use null and flag it.
3. Copy names, references and account numbers exactly as written.
4. source_page is the N from the '(page N)' marker of the page the record comes from.
5. If the document has no data of this type, return an empty list."""


# ================================================================ model call
def make_batches(doc, record_type):
    """Split a document into lists of (pseudo-)pages of about BATCH_CHARS characters.

    A page longer than BATCH_CHARS is cut between table rows (header repeated), so no
    row is split and none appears twice.
    """
    if record_type in WHOLE_DOCUMENT_TYPES:
        return [doc["pages"]]
    pieces = []
    for page in doc["pages"]:
        if len(page["text"]) <= BATCH_CHARS:
            pieces.append(page)
            continue
        parts = chunk_page(page, size=BATCH_CHARS, overlap=0)
        for k, (_, text) in enumerate(parts, start=1):
            pieces.append({**page, "text": text,
                           "page_label": f"{page['page_label']} - part {k} of {len(parts)}"})
    batches, current, size = [], [], 0
    for piece in pieces:
        if current and size + len(piece["text"]) > BATCH_CHARS:
            batches.append(current)
            current, size = [], 0
        current.append(piece)
        size += len(piece["text"])
    if current:
        batches.append(current)
    return batches


def call_model(client, doc, record_type, pages=None, part=None):
    """One structured-output call: returns (list of record dicts, model name)."""
    schema, _, extra = SCHEMAS[record_type]
    wrapper = create_model(f"{schema.__name__}Records",
                           records=(list[schema], Field(description="Extracted records")))
    parsed, model = llm.parse(SYSTEM.format(record_type=record_type.value, extra=extra),
                              classify.document_prompt(doc, pages=pages, part=part),
                              wrapper, max_tokens=32000)
    return [r.model_dump(mode="json") for r in parsed.records], model


# ================================================================ verification
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
ISO_RE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")


def numbers_in(text_):
    return {float(m.replace(",", "")) for m in NUM_RE.findall(text_)}


def number_found(value, page_text):
    return any(abs(abs(value) - n) < 0.006 for n in numbers_in(page_text))


def date_forms(iso):
    """Ways an ISO date might be written in a document."""
    parts = [int(p) for p in iso.split("-")]
    if len(parts) == 1:
        return [iso]
    y, m = parts[0], parts[1]
    month, mon = calendar.month_name[m], calendar.month_abbr[m]
    if len(parts) == 2:
        return [iso, f"{month} {y}", f"{mon} {y}", f"{m:02d}/{y}"]
    d = parts[2]
    date(y, m, d)                                   # raises ValueError if not a real date
    return [iso, f"{month} {d}, {y}", f"{month} {d:02d}, {y}", f"{d} {month} {y}",
            f"{d:02d} {month} {y}", f"{mon} {d}, {y}", f"{d} {mon} {y}",
            f"{m:02d}/{d:02d}/{y}", f"{m}/{d}/{y}", f"{d:02d}/{m:02d}/{y}"]


def text_found(value, page_text):
    return normalize_text(value).lower() in page_text.lower()


def check_value(field, value, page_text, doc_text, kind):
    """Return an issue string if `value` can't be found on its source page, else None."""
    if kind == "number":
        on_page, in_doc = number_found(value, page_text), number_found(value, doc_text)
    elif kind == "date":
        try:
            forms = date_forms(value)
        except (ValueError, IndexError):
            return f"'{value}' is not a valid date"
        on_page = any(f.lower() in page_text.lower() for f in forms)
        in_doc = any(f.lower() in doc_text.lower() for f in forms)
    else:
        on_page, in_doc = text_found(value, page_text), text_found(value, doc_text)
    if on_page:
        return None
    if in_doc:
        return f"'{value}' appears in the document but not on the cited page"
    return f"'{value}' was not found in the document"


VERBATIM_FIELDS = {"invoice_number", "vendor", "customer", "payment_reference", "payer",
                   "payee", "account_id", "line_item", "adjustment", "department",
                   "parties", "attendees", "bank_account", "reference", "counterparty",
                   "sender", "recipients", "subject"}


def verify(record, record_type, pages):
    """Automated checks; returns a list of {field, issue} flags."""
    flags = []
    page_no = record.get("source_page")
    doc_text = normalize_text("\n".join(p["text"] for p in pages.values()))
    if page_no not in pages:
        flags.append({"field": "source_page", "issue": f"page {page_no} does not exist"})
        page_text = doc_text
    else:
        page_text = normalize_text(pages[page_no]["text"])

    def visit(field, value):
        if value is None or field in ("source_page", "review_flags", "currency"):
            return
        if isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            issue = check_value(field, value, page_text, doc_text, "number")
        elif isinstance(value, str) and ISO_RE.match(value):
            issue = check_value(field, value, page_text, doc_text, "date")
        elif isinstance(value, str) and field in VERBATIM_FIELDS:
            issue = check_value(field, value, page_text, doc_text, "text")
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    for k, v in item.items():
                        visit(f"{field}.{k}", v)
                else:
                    visit(field, item)
            return
        else:
            return
        if issue:
            flags.append({"field": field, "issue": issue})

    for field, value in record.items():
        visit(field, value)
    return flags + check_arithmetic(record, record_type)


def check_arithmetic(r, record_type):
    """Totals must add up, checked only when every value involved is present."""
    def close(a, b):
        return abs(a - b) < 0.01

    flags = []
    if record_type == RecordType.invoice and None not in (r.get("subtotal"), r.get("sales_tax"), r.get("total")):
        if not close(r["subtotal"] + r["sales_tax"], r["total"]):
            flags.append({"field": "total", "issue": "subtotal + sales_tax does not equal total"})
    if record_type == RecordType.budget_variance and None not in (r.get("budget"), r.get("actual"), r.get("variance")):
        if not (close(r["actual"] - r["budget"], r["variance"]) or close(r["budget"] - r["actual"], r["variance"])):
            flags.append({"field": "variance", "issue": "variance does not equal actual - budget"})
    return flags


# ================================================================ table mapping (spreadsheets / CSVs)
# Spreadsheet and CSV rows are already structured, so the LLM never retypes them. It sees
# each table's title, header and a few sample rows ONCE and says which column feeds which
# schema field; Python then converts every row. Values come straight from the cells.
TABLE_FILE_TYPES = {"xlsx", "csv"}
TABLE_RECORD_TYPES = [t for t in SCHEMAS if t not in WHOLE_DOCUMENT_TYPES]
SAMPLE_ROWS = 8
MIN_MAPPED_ROWS = 20     # PDF/Word tables this long (statements, listings) are mapped too


class ColumnMapping(BaseModel):
    field: str = Field(description="Schema field name")
    column: str = Field(description="Column header, copied exactly")


class ConstantValue(BaseModel):
    field: str = Field(description="Schema field name")
    value: str = Field(description="Value for every row, e.g. 'USD' or '2025-12'")
    source_text: str = Field(description="The exact words in the sheet name, title or header "
                                         "that state this value")


class TableMapping(BaseModel):
    record_type: Optional[RecordType] = Field(
        description="Record type the table's rows are, from the candidates; null if none fits")
    columns: list[ColumnMapping] = Field(description="Column -> field pairs; only clear matches")
    constants: list[ConstantValue] = Field(
        description="Fields whose value is stated once for the whole table (title, sheet "
                    "name or header) rather than per row; empty if none")
    review_flags: list[ReviewFlag] = Field(
        description="Mappings that are ambiguous, e.g. a column that could be payer or payee")


MAPPING_SYSTEM = """You map the columns of a spreadsheet table onto a record schema for a \
private-equity due-diligence data room. You see the table's sheet name, title rows, \
header and a few sample rows, plus the candidate record types and their fields.

1. Pick the record type the rows are, from the candidates only; null if none fits.
2. Map a column to a field only when the header clearly means that field. Leave a field \
unmapped rather than guess. Use each column at most once.
3. A field stated once for the whole table (e.g. currency in '(USD)' headers, a period in \
the title) goes in constants, with the exact words that state it. Never put a value in \
constants that the title, sheet name or header does not state.
4. Flag any mapping that is ambiguous, e.g. a 'party' column that could be payer or \
payee, or an 'invoice date' column on something that is not an invoice."""


def field_kinds(schema):
    """Scalar fields a table column can fill: {name: 'number' | 'date' | 'text'}."""
    kinds = {}
    for name, info in schema.model_fields.items():
        if name in RecordBase.model_fields:
            continue
        args = typing.get_args(info.annotation) or (info.annotation,)
        if float in args:
            kinds[name] = "number"
        elif str in args:
            kinds[name] = "date" if name.endswith("_date") or name == "period" else "text"
    return kinds


def table_groups(doc):
    """The document's tables, grouped the same way database.py stores them.

    A sheet/CSV split over pages is one table; a PDF table continuing over pages with the
    same header is one table. Each gets a label and a title: the sheet's title rows, or
    for PDFs/Word the text above the table on its first page (for currency, period, ...).
    """
    groups, seen = [], {}
    pages = {p["page"]: p for p in doc["pages"]}
    for g in collect_tables(doc["doc_id"], doc["pages"]):
        if g["sheet"]:
            label = g["sheet"]
        else:
            span = f"{g['pages'][0]}" + (f"-{g['pages'][-1]}" if len(g["pages"]) > 1 else "")
            label = f"Table on page {span}"
            text = pages[g["pages"][0]]["text"]
            g["title"] = text.split("\n|", 1)[0].strip()[-800:] if "\n|" in text else ""
        seen[label] = seen.get(label, 0) + 1
        g["label"] = label if seen[label] == 1 else f"{label} ({seen[label]})"
        groups.append(g)
    return groups


def _md(rows):
    return "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows)


def map_table(client, doc, group, candidates):
    """One small LLM call per table: returns (TableMapping dict, model name)."""
    lines = [f"File: {doc['doc_id']}", f"Sheet / table: {group['label']}",
             f"Title rows:\n{group['title'] or '(none)'}", "",
             f"Table ({len(group['rows'])} rows; header and first {SAMPLE_ROWS} shown):",
             _md([group["header"]] + [r for _, r in group["rows"][:SAMPLE_ROWS]]), "",
             "Candidate record types and their fields:"]
    for rt in candidates:
        schema = SCHEMAS[rt][0]
        fields = ", ".join(f"{n} ({k})" for n, k in field_kinds(schema).items())
        lines.append(f"- {rt.value}: {fields}")
    parsed, model = llm.parse(MAPPING_SYSTEM, "\n".join(lines), TableMapping, max_tokens=8000)
    return parsed.model_dump(mode="json"), model


def mappable_groups(doc):
    """All tables of a spreadsheet/CSV; only long tables of other documents."""
    groups = table_groups(doc)
    if doc["file_type"] in TABLE_FILE_TYPES:
        return groups
    return [g for g in groups if len(g["rows"]) >= MIN_MAPPED_ROWS]


def map_document(client, doc, candidates):
    """Column mappings for every mappable table in a document."""
    out, model = [], None
    for group in mappable_groups(doc):
        mapping, model = map_table(client, doc, group, candidates)
        out.append({"label": group["label"], "mapping": mapping})
    return out, model


NUMBER_CLEAN = re.compile(r"[\s$,]")


def parse_number(cell):
    s = NUMBER_CLEAN.sub("", str(cell))
    negative = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    if not re.fullmatch(r"-?\d+(\.\d+)?", s):
        return None
    return -float(s) if negative else float(s)


def normalize_date(cell):
    s = str(cell).strip()
    if ISO_RE.match(s):
        return s
    if re.fullmatch(r"\d{8}", s):                          # SAP style YYYYMMDD
        s = f"{s[:4]}-{s[4:6]}-{s[6:]}"
    try:
        return pd.to_datetime(s).date().isoformat()
    except (ValueError, TypeError):
        return None


def convert(kind, cell):
    """Cell text -> (value, issue or None)."""
    if cell is None or str(cell).strip() == "":
        return None, None
    if kind == "number":
        value = parse_number(cell)
        return value, None if value is not None else f"'{cell}' is not a number"
    if kind == "date":
        value = normalize_date(cell)
        return (value, None) if value else (str(cell), f"'{cell}' is not a recognisable date")
    return str(cell).strip(), None


def apply_mapping(group, record_type, mapping):
    """Convert every row of a table with a validated mapping. Returns (records, notes)."""
    schema = SCHEMAS[record_type][0]
    kinds = field_kinds(schema)
    header = [normalize_text(h).lower() for h in group["header"]]
    context = normalize_text(f"{group['label']}\n{group['title']}\n{' '.join(group['header'])}").lower()
    notes, columns, constants = [], {}, {}

    for m in mapping["columns"]:
        col = normalize_text(m["column"]).lower()
        if m["field"] not in kinds:
            notes.append(f"unknown field '{m['field']}' ignored")
        elif col not in header:
            notes.append(f"column '{m['column']}' is not in the header; ignored")
        else:
            columns[m["field"]] = header.index(col)
    for c in mapping["constants"]:
        if c["field"] not in kinds or c["field"] in columns:
            continue
        if normalize_text(c["source_text"]).lower() not in context:
            notes.append(f"constant {c['field']}='{c['value']}' not stated in the title/header; ignored")
            continue
        value, issue = convert(kinds[c["field"]], c["value"])
        if issue:
            notes.append(f"constant {c['field']}: {issue}; ignored")
        else:
            constants[c["field"]] = value

    table_flags = [{**f, "raised_by": "model"} for f in mapping["review_flags"]]
    table_flags += [{"field": "mapping", "issue": n, "raised_by": "check"} for n in notes]
    list_fields = {n: [] for n, info in schema.model_fields.items()
                   if n not in RecordBase.model_fields and n not in kinds}

    records = []
    for page_no, row in group["rows"]:
        if not any(str(row[i]).strip() for i in columns.values() if i < len(row)):
            continue
        rec = {**{f: None for f in kinds}, **list_fields, **constants}
        flags = list(table_flags)
        for field, i in columns.items():
            value, issue = convert(kinds[field], row[i] if i < len(row) else None)
            rec[field] = value
            if issue:
                flags.append({"field": field, "issue": issue, "raised_by": "check"})
        if any(isinstance(v, str) and v.strip().lower().startswith("total") for v in rec.values()):
            flags.append({"field": "row", "issue": "looks like a total row", "raised_by": "check"})
        rec["source_page"], rec["review_flags"] = page_no, flags
        records.append(rec)
    return records, notes


# ================================================================ output
def build_output(doc, record_type, raw_records, counters, method="llm", categories=()):
    """Add IDs, metadata, check flags and verification status to extracted records.

    method="llm": flags from the model are tagged, and every value is checked against
    its source page. method="table": values came straight from cells, so only the
    arithmetic is checked; flags already carry raised_by.
    """
    pages = {p["page"]: p for p in doc["pages"]}
    out = []
    for raw in raw_records:
        domain = record_domain(record_type, raw, categories)
        prefix = DOMAIN_PREFIX[domain]
        counters[prefix] = counters.get(prefix, 0) + 1
        fields = {k: v for k, v in raw.items() if k not in ("source_page", "review_flags")}
        if method == "llm":
            flags = [{**f, "raised_by": "model"} for f in raw.get("review_flags", [])]
            flags += [{**f, "raised_by": "check"} for f in verify(raw, record_type, pages)]
        else:
            flags = list(raw["review_flags"])
            flags += [{**f, "raised_by": "check"} for f in check_arithmetic(raw, record_type)]
        out.append({
            "record_id": f"{prefix}-{counters[prefix]:03d}",
            "domain": domain,
            "document_id": doc["doc_id"],
            "document_type": record_type.value,
            **fields,
            "source_page": raw.get("source_page"),
            "source_url": doc["source_url"],
            "extraction_method": "llm" if method == "llm" else "table_mapping",
            "verification_status": "needs_review" if flags else "unverified",
            "review_flags": flags,
        })
    return out


# ================================================================ pipeline
def load_record_types():
    if not CLASSIFICATIONS_FILE.exists():
        sys.exit("parsed/classifications.jsonl not found - run classify.py first.")
    types = {}
    with CLASSIFICATIONS_FILE.open(encoding="utf-8") as f:
        for rec in map(json.loads, f):
            c = rec["classification"]
            if "record_types" not in c:
                sys.exit("classifications.jsonl predates record types - run classify.py --force.")
            types[rec["doc_id"]] = (rec["sha256"], [RecordType(t) for t in c["record_types"]])
            CATEGORIES[rec["doc_id"]] = c.get("categories", [])
    return types


CATEGORIES = {}        # doc_id -> categories from classify.py (filled by load_record_types)


def load_cache():
    if not CACHE_FILE.exists():
        return {}
    with CACHE_FILE.open(encoding="utf-8") as f:
        return {(c["doc_id"], c["record_type"]): c for c in map(json.loads, f)}


def extract_all_batches(client, doc, record_type):
    """Run every batch of one document for one record type; returns (records, model)."""
    batches = make_batches(doc, record_type)
    records, model = [], None
    for i, pages in enumerate(batches, start=1):
        part = f"part {i} of {len(batches)}" if len(batches) > 1 else None
        batch_records, model = call_model(client, doc, record_type, pages, part)
        records += batch_records
    return records, model


TABLE_KEY = "table_mapping"


def plan_work(docs, record_types):
    """List the work, in document order.

    Each item is (doc, key, arg): key "table_mapping" with arg = candidate record types for
    spreadsheets/CSVs, or key = record type value with arg = RecordType for LLM extraction.
    """
    plan, too_large, stale = [], [], []
    for doc in docs:
        sha, types = record_types.get(doc["doc_id"], (None, []))
        if sha != doc["sha256"]:
            stale.append(doc["doc_id"])
            continue
        types = [rt for rt in types if rt in SCHEMAS]
        row_types = [rt for rt in types if rt in TABLE_RECORD_TYPES]
        llm_types = types
        # row-type records come from column mapping when the document is a spreadsheet/CSV
        # or has long tables (bank statements, listings); the LLM handles the rest
        if row_types and mappable_groups(doc):
            plan.append((doc, TABLE_KEY, row_types))
            llm_types = [rt for rt in types if rt not in TABLE_RECORD_TYPES]
        if doc["file_type"] in TABLE_FILE_TYPES:
            llm_types = []
        size = sum(len(p["text"]) for p in doc["pages"])
        if llm_types and size > MAX_DOC_CHARS:
            too_large.append(f"{doc['doc_id']} ({size:,} chars; {', '.join(t.value for t in llm_types)})")
            continue
        plan += [(doc, rt.value, rt) for rt in llm_types]
    return plan, too_large, stale


def run_item(client, doc, key, arg):
    if key == TABLE_KEY:
        return map_document(client, doc, arg)
    return extract_all_batches(client, doc, arg)


def cache_ok(hit, doc, key, arg):
    if not hit or hit["sha256"] != doc["sha256"]:
        return False
    if key == TABLE_KEY:                       # candidates changed -> map again
        return hit.get("candidates") == [rt.value for rt in arg]
    return True


def main(force=False):
    docs = classify.load_documents()
    record_types = load_record_types()
    cache = {} if force else load_cache()
    plan, too_large, stale = plan_work(docs, record_types)

    results, failed, todo = {}, [], []        # (doc_id, key) -> cache entry
    for doc, key, arg in plan:
        hit = cache.get((doc["doc_id"], key))
        if cache_ok(hit, doc, key, arg):
            results[(doc["doc_id"], key)] = hit
        else:
            todo.append((doc, key, arg))
    n_tables = sum(1 for _, k, _ in plan if k == TABLE_KEY)
    print(f"{len(plan)} work items ({n_tables} spreadsheets/CSVs to map, "
          f"{len(plan) - n_tables} LLM extractions): {len(results)} cached, "
          f"{len(todo)} to run with {MODEL} ({WORKERS} at a time)")

    if todo:
        llm.require()
        client = None
        try:
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                futures = {pool.submit(run_item, client, doc, key, arg): (doc, key, arg)
                           for doc, key, arg in todo}
                for n, future in enumerate(as_completed(futures), start=1):
                    doc, key, arg = futures[future]
                    label = f"[{n}/{len(todo)}] {doc['doc_id']} [{key}]"
                    try:
                        result, model = future.result()
                    except Exception as e:               # API or parsing error
                        failed.append(f"{doc['doc_id']} [{key}]: {e}")
                        print(f"  {label}: FAILED - {e}")
                        continue
                    entry = {"doc_id": doc["doc_id"], "record_type": key,
                             "sha256": doc["sha256"], "model": model}
                    if key == TABLE_KEY:
                        entry.update(candidates=[rt.value for rt in arg], mappings=result)
                        kinds = [m["mapping"]["record_type"] or "none" for m in result]
                        print(f"  {label}: {len(result)} table(s) -> {', '.join(kinds)}")
                    else:
                        entry["records"] = result
                        print(f"  {label}: {len(result)} records")
                    results[(doc["doc_id"], key)] = entry
        finally:                                 # keep what was paid for, even on Ctrl-C
            with CACHE_FILE.open("w", encoding="utf-8") as f:
                for doc, key, _ in plan:
                    entry = results.get((doc["doc_id"], key))
                    if entry:
                        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    output, counters, notes = [], {}, []
    for doc, key, arg in plan:                   # fixed order, so record IDs are stable
        entry = results.get((doc["doc_id"], key))
        if not entry:
            continue
        if key != TABLE_KEY:
            output += build_output(doc, arg, entry["records"], counters,
                                   categories=CATEGORIES.get(doc["doc_id"], []))
            continue
        groups = {g["label"]: g for g in table_groups(doc)}
        for m in entry["mappings"]:
            rt_value = m["mapping"]["record_type"]
            if rt_value is None or RecordType(rt_value) not in arg or m["label"] not in groups:
                continue
            rows, table_notes = apply_mapping(groups[m["label"]], RecordType(rt_value), m["mapping"])
            notes += [f"{doc['doc_id']} / {m['label']}: {n}" for n in table_notes]
            output += build_output(doc, RecordType(rt_value), rows, counters, method="table",
                                   categories=CATEGORIES.get(doc["doc_id"], []))

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for r in output:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    review = sum(r["verification_status"] == "needs_review" for r in output)
    print(f"\n{len(output)} records ({review} need review) -> {OUTPUT_FILE.relative_to(HERE)}")
    counts = {}
    for r in output:
        k = (r["domain"], r["document_type"], r["extraction_method"])
        counts[k] = counts.get(k, 0) + 1
    for (domain, t, how), n in sorted(counts.items()):
        print(f"  {domain:<11} {t:<26} {how:<14} {n:>7,}")
    if notes:
        print("\nColumn-mapping notes:", *notes, sep="\n  ")
    if too_large:
        print(f"\nSkipped as too large for LLM extraction (> {MAX_DOC_CHARS:,} chars):",
              *too_large, sep="\n  ")
    if stale:
        print("\nClassification missing or out of date (rerun classify.py):", *stale, sep="\n  ")
    if failed:
        print("\nFailed (rerun to retry):", *failed, sep="\n  ")
    return output


if __name__ == "__main__":
    main(force="--force" in sys.argv)
