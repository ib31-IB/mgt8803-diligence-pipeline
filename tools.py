"""The agent's tools: text search over the documents, and SQL over the tables.

  search_documents(query, ...)  keyword (BM25) search over fab_chunks.jsonl: contracts,
                                minutes, emails, memos, slides and small tables
  list_tables(filter, domain)   what is in the database (from its _catalog table), optionally
                                one branch: finance, tax, legal or operations
  describe_table(name)          columns, types, source document and sample rows
  query_tables(sql)             read-only SQL: sums, filters, joins

The database is Postgres when DATABASE_URL is set, otherwise meridian.db (see database.py).
Connections are read-only either way.

Every result carries its source (document, page, GitHub link) so answers can cite it.
TOOL_SPECS describes the tools in OpenAI function-calling format; call_tool() runs one
by name, so an agent loop can use them directly.

Try it:
  python tools.py search "severance territory restructuring"
  python tools.py tables payroll
  python tools.py domain tax
  python tools.py describe payroll_summary_2025
  python tools.py sql "SELECT department, SUM(severance_usd) FROM payroll_summary_2025 GROUP BY 1"
"""

import json
import math
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

from sqlalchemy import inspect, text
from sqlalchemy.exc import SQLAlchemyError

import database

HERE = Path(__file__).resolve().parent
CHUNKS_FILE = HERE / "fab_chunks.jsonl"

MAX_SQL_ROWS = 200            # rows returned to the agent per query
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


# ================================================================ text search (BM25)
def _tokens(text):
    return [t.replace(",", "") for t in TOKEN_RE.findall(text.lower())]


class _Index:
    """Plain BM25 over the chunks; built once, in memory (no API calls, no dependencies)."""
    k1, b = 1.5, 0.75

    def __init__(self, chunks):
        self.chunks = chunks
        self.tfs = [Counter(_tokens(c["text"] + " " + c["file_name"])) for c in chunks]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lengths) / max(len(self.lengths), 1)
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def score(self, i, terms):
        tf, length, s = self.tfs[i], self.lengths[i], 0.0
        for t in terms:
            if t in tf:
                f = tf[t]
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg))
        return s


@lru_cache(maxsize=1)
def _index():
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError("fab_chunks.jsonl not found - run extract.py first.")
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        return _Index([json.loads(line) for line in f])


def search_documents(query, k=8, doc_id=None, category=None, file_type=None):
    """Top-k chunks for `query`, optionally filtered by document, category or file type."""
    index = _index()
    terms = set(_tokens(query))
    hits = []
    for i, c in enumerate(index.chunks):
        if doc_id and doc_id.lower() not in c["doc_id"].lower():
            continue
        if category and category not in c.get("categories", []):
            continue
        if file_type and c["file_type"] != file_type:
            continue
        s = index.score(i, terms)
        if s > 0:
            hits.append((s, c))
    hits.sort(key=lambda h: -h[0])
    return [{"score": round(s, 2), "doc_id": c["doc_id"], "page": c["page"],
             "page_label": c["page_label"], "source_url": c["source_url"],
             "categories": c.get("categories", []), "content_type": c["content_type"],
             "text": c["text"]} for s, c in hits[:k]]


# ================================================================ SQL
@lru_cache(maxsize=1)
def _engine():
    """Read-only engine for the configured database (Postgres via DATABASE_URL, else SQLite)."""
    return database.get_engine(read_only=True)


def query_tables(sql, max_rows=MAX_SQL_ROWS):
    """Run one read-only SELECT. Returns columns, rows and whether rows were cut off."""
    statement = re.sub(r"--[^\n]*|/\*.*?\*/", " ", sql, flags=re.S).strip().rstrip(";").strip()
    if not re.match(r"(?is)^(select|with)\b", statement):
        return {"error": "Only SELECT (or WITH ... SELECT) queries are allowed."}
    if ";" in statement:
        return {"error": "Send one statement at a time."}
    try:
        with _engine().connect() as con:
            result = con.execute(text(statement))
            columns = list(result.keys())
            rows = result.fetchmany(max_rows + 1)
    except SQLAlchemyError as e:
        return {"error": f"SQL error: {getattr(e, 'orig', e)}"}
    return {"columns": columns, "rows": [list(r) for r in rows[:max_rows]],
            "row_count": min(len(rows), max_rows), "truncated": len(rows) > max_rows}


def list_tables(filter=None, domain=None):
    """Catalog of tables, optionally filtered by a word and/or a branch (finance, tax, ...)."""
    sql = "SELECT table_name, kind, domains, doc_id, sheet, n_rows, pages FROM _catalog WHERE 1=1"
    args = {}
    if filter:
        sql += (" AND (LOWER(table_name) LIKE :f OR LOWER(doc_id) LIKE :f"
                " OR LOWER(title) LIKE :f OR LOWER(sheet) LIKE :f)")
        args["f"] = f"%{filter.lower()}%"
    if domain:
        sql += " AND LOWER(domains) LIKE :d"
        args["d"] = f"%{domain.lower()}%"
    with _engine().connect() as con:
        result = con.execute(text(sql + " ORDER BY table_name"), args)
        return [dict(r._mapping) for r in result]


def describe_table(name):
    """Columns (with original headers and SQL types), source and 3 sample rows."""
    with _engine().connect() as con:
        row = con.execute(text("SELECT * FROM _catalog WHERE table_name = :n"), {"n": name}).first()
        if row is None:
            return {"error": f"No table named {name!r}. Use list_tables()."}
        info = dict(row._mapping)
        original = json.loads(info.pop("columns"))
        schema = database.PG_SCHEMA if database.is_postgres() else None
        columns = inspect(con).get_columns(name, schema=schema)
        sample = [dict(r._mapping) for r in con.execute(text(f'SELECT * FROM "{name}" LIMIT 3'))]
    info["columns"] = [{"column": c["name"], "type": str(c["type"]),
                        "original_header": original.get(c["name"], c["name"])} for c in columns]
    info["sample_rows"] = sample
    return info


# ================================================================ for an LLM agent
TOOL_SPECS = [
    {"type": "function", "name": "search_documents",
     "description": "Keyword search over the data room's narrative documents (contracts, "
                    "minutes, emails, memos, slides, small tables). Returns passages with "
                    "document, page and source link. Use for facts stated in words.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string"},
         "k": {"type": "integer", "description": "Number of passages (default 8)"},
         "doc_id": {"type": ["string", "null"], "description": "Limit to a document path"},
         "category": {"type": ["string", "null"], "description": "financial, legal, tax, "
                      "operational, communications or reconciliations"}},
         "required": ["query"]}},
    {"type": "function", "name": "list_tables",
     "description": "List tables in the SQL database (ledgers, registers, payroll, bank "
                    "lines, extracted records), optionally filtered by a word and/or a "
                    "branch. Extracted records are in <branch>__<record type> tables.",
     "parameters": {"type": "object", "properties": {
         "filter": {"type": ["string", "null"]},
         "domain": {"type": ["string", "null"], "enum": ["finance", "tax", "legal",
                                                          "operations", None]}}}},
    {"type": "function", "name": "describe_table",
     "description": "Columns, types, original headers, source document and sample rows of "
                    "one table. Call before writing SQL against it.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}},
                    "required": ["name"]}},
    {"type": "function", "name": "query_tables",
     "description": f"Run one read-only {'PostgreSQL' if database.is_postgres() else 'SQLite'} SELECT. Use for totals, filters, dates and "
                    "joins. Each table has _source_page for citations; _catalog maps "
                    "tables to source documents.",
     "parameters": {"type": "object", "properties": {"sql": {"type": "string"}},
                    "required": ["sql"]}},
]

_FUNCTIONS = {"search_documents": search_documents, "list_tables": list_tables,
              "describe_table": describe_table, "query_tables": query_tables}


def call_tool(name, arguments):
    """Run a tool by name with a dict (or JSON string) of arguments; returns JSON text."""
    if isinstance(arguments, str):
        arguments = json.loads(arguments or "{}")
    if name not in _FUNCTIONS:
        return json.dumps({"error": f"unknown tool {name}"})
    try:
        result = _FUNCTIONS[name](**{k: v for k, v in arguments.items() if v is not None})
    except Exception as e:
        result = {"error": f"{type(e).__name__}: {e}"}
    return json.dumps(result, ensure_ascii=False, default=str)


# ================================================================ command line
def _print_rows(columns, rows):
    widths = [max(len(str(c)), *(len(str(r[i])) for r in rows)) if rows else len(str(c))
              for i, c in enumerate(columns)]
    widths = [min(w, 40) for w in widths]
    print("  ".join(str(c)[:40].ljust(w) for c, w in zip(columns, widths)))
    for r in rows:
        print("  ".join(str(v)[:40].ljust(w) for v, w in zip(r, widths)))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit()
    cmd, arg = sys.argv[1], " ".join(sys.argv[2:])
    if cmd == "search":
        for h in search_documents(arg, k=5):
            print(f"\n[{h['score']}] {h['doc_id']} - {h['page_label']}\n{h['source_url']}")
            print("  " + h["text"][:400].replace("\n", "\n  "))
    elif cmd in ("tables", "domain"):
        rows = list_tables(arg or None) if cmd == "tables" else list_tables(domain=arg)
        for t in rows:
            print(f"{t['table_name']:<55} {t['n_rows']:>7,} rows  {t['doc_id'] or t['kind']}")
    elif cmd == "describe":
        print(json.dumps(describe_table(arg), indent=2, default=str))
    elif cmd == "sql":
        result = query_tables(arg)
        if "error" in result:
            print(result["error"])
        else:
            _print_rows(result["columns"], result["rows"])
            print(f"({result['row_count']} rows{', truncated' if result['truncated'] else ''})")
    else:
        print(__doc__)
