"""Loading the workshop data (no ADK imports, so this is testable on its own)."""

from __future__ import annotations

import csv
import json
import os
import re
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("CONCIERGE_DATA_DIR", REPO_ROOT / "data"))


@lru_cache(maxsize=1)
def load_event() -> dict:
    return json.loads((DATA_DIR / "workshop.json").read_text(encoding="utf-8"))["event"]


@lru_cache(maxsize=1)
def load_schedule() -> tuple[dict, ...]:
    from openpyxl import load_workbook

    ws = load_workbook(DATA_DIR / "tables" / "schedule.xlsx", read_only=True).active
    rows = list(ws.values)
    header = rows[0]
    return tuple(dict(zip(header, r)) for r in rows[1:] if r and r[0])


@lru_cache(maxsize=1)
def load_registrations() -> tuple[dict, ...]:
    with (DATA_DIR / "tables" / "registrations.csv").open(encoding="utf-8") as f:
        return tuple(csv.DictReader(f))


@lru_cache(maxsize=1)
def load_speaker_names() -> dict[str, str]:
    """speaker_id -> name, parsed from the speaker bios document."""
    md = (DATA_DIR / "documents" / "speaker_bios.md").read_text(encoding="utf-8")
    names: dict[str, str] = {}
    for block in re.split(r"^## ", md, flags=re.M)[1:]:
        name = block.splitlines()[0].strip()
        m = re.search(r"\*\*Speaker ID:\*\* (SP\d+)", block)
        if m:
            names[m.group(1)] = name
    return names


# ---------------------------------------------------------------- documents
def _pdf_chunks(path: Path) -> list[dict]:
    """One chunk per section of the PDF, plus one chunk per table."""
    import pdfplumber

    chunks: list[dict] = []
    heading_re = re.compile(r"^[A-Z][A-Za-z\- ]{1,40}$")
    with pdfplumber.open(path) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            for table in page.extract_tables():
                header, *body = table
                lines = ["; ".join(f"{h}: {(c or '').replace(chr(10), ' ')}" for h, c in zip(header, row)) for row in body]
                chunks.append({"section": "Rooms table", "page": page_no, "text": "\n".join(lines)})
            table_cells = {(c or "").replace("\n", " ") for t in page.extract_tables() for row in t for c in row}
            section, buf = None, []
            for line in (page.extract_text() or "").splitlines():
                line = line.strip()
                if not line or any(line and line in cell for cell in table_cells if len(line) > 3):
                    continue  # table text is already captured above
                if heading_re.match(line) and len(line.split()) <= 6:
                    if section and buf:
                        chunks.append({"section": section, "page": page_no, "text": " ".join(buf)})
                    section, buf = line, []
                else:
                    buf.append(line)
            if section and buf:
                chunks.append({"section": section, "page": page_no, "text": " ".join(buf)})
    return chunks


def _docx_chunks(path: Path) -> list[dict]:
    import docx

    chunks, section, buf = [], None, []
    for p in docx.Document(path).paragraphs:
        text = p.text.strip()
        if not text:
            continue
        if p.style.name.startswith(("Heading", "Title")):
            if section and buf:
                chunks.append({"section": section, "text": " ".join(buf)})
            section, buf = text, []
        else:
            buf.append(text)
    if section and buf:
        chunks.append({"section": section, "text": " ".join(buf)})
    return chunks


def _md_chunks(path: Path) -> list[dict]:
    md = path.read_text(encoding="utf-8")
    chunks = []
    for block in re.split(r"^## ", md, flags=re.M)[1:]:
        title, _, body = block.partition("\n")
        body = re.sub(r"\*\*|^- ", "", body, flags=re.M)
        chunks.append({"section": title.strip(), "text": " ".join(body.split())})
    return chunks


@lru_cache(maxsize=1)
def load_document_chunks() -> tuple[dict, ...]:
    docs_dir = DATA_DIR / "documents"
    out = []
    for path in sorted(docs_dir.iterdir()):
        loader = {".pdf": _pdf_chunks, ".docx": _docx_chunks, ".md": _md_chunks}.get(path.suffix.lower())
        if loader is None:
            continue
        for i, c in enumerate(loader(path)):
            out.append({"source": path.name, "chunk_id": f"{path.stem}#{i}", **c})
    return tuple(out)
