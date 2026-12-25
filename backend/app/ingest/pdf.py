"""Read a PDF into cleaned pages, noting which lines are typographically emphasised."""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

_BOLD = re.compile(r"bold|black|heavy|semibold|demi", re.IGNORECASE)
_LARGER = 1.15  # a line this much bigger than body text counts as emphasised
_COVERAGE = 0.8  # share of a line's characters that must be emphasised


@dataclass(frozen=True)
class Page:
    number: int  # 1-based
    text: str  # cleaned, one logical line per "\n"
    # Lines set in bold or a larger size. None when the PDF gives no usable font information.
    emphasized: frozenset[str] | None = None


def clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_metadata(text: str) -> dict[str, str]:
    """Document-level fields from a header line such as
    'Document ID: FIN-001 | Department: Finance | Version: 1.0'."""
    document_id = "N/A"
    match = re.search(r"Document ID:\s*([A-Z]+-\d+)", text)
    if match:
        document_id = match.group(1)

    if document_id.startswith("TECH-"):
        category = "Technical Documentation"
    elif document_id.startswith("FIN-"):
        category = "Finance"
    elif document_id.startswith("HR-"):
        category = "Employee Handbook"
    elif "Company Policy" in text:
        category = "Company Policy"
    else:
        category = "General"

    department = re.search(r"Department:\s*([A-Za-z ]+?)(?:\s*\||\n|$)", text)
    version = re.search(r"Version:\s*([\d.]+)", text)
    return {
        "category": category,
        "document_id": document_id,
        "department": department.group(1).strip() if department else "N/A",
        "version": version.group(1) if version else "N/A",
    }


def _read_fragments(page) -> list[tuple[str, float, bool]]:
    """(text, font size, is bold) for each text run, in reading order."""
    fragments: list[tuple[str, float, bool]] = []

    def visit(text, _cm, tm, font, font_size):
        if not text:
            return
        scale = abs(tm[3]) if tm and tm[3] else 1.0
        name = str((font or {}).get("/BaseFont", ""))
        fragments.append((text, round(float(font_size or 0) * scale, 1), bool(_BOLD.search(name))))

    page.extract_text(visitor_text=visit)
    return fragments


def _emphasized_lines(fragments: list[tuple[str, float, bool]]) -> set[str]:
    sizes = Counter()
    for text, size, _ in fragments:
        if size > 0:
            sizes[size] += len(text.strip())
    body_size = sizes.most_common(1)[0][0] if sizes else 0.0

    lines: list[list[tuple[str, bool]]] = [[]]
    for text, size, bold in fragments:
        strong = bold or (body_size > 0 and size >= body_size * _LARGER)
        parts = text.split("\n")
        for i, part in enumerate(parts):
            if i:
                lines.append([])
            if part:
                lines[-1].append((part, strong))

    emphasized = set()
    for line in lines:
        total = sum(len(part.replace(" ", "")) for part, _ in line)
        strong = sum(len(part.replace(" ", "")) for part, flag in line if flag)
        if total and strong / total >= _COVERAGE:
            cleaned = clean_text("".join(part for part, _ in line))
            if cleaned:
                emphasized.add(cleaned)
    return emphasized


def load_pages(path: Path) -> list[Page]:
    """Every page of the PDF, including pages with no text (their text is '')."""
    reader = PdfReader(str(path))
    raw: list[tuple[int, str, set[str]]] = []
    for number, page in enumerate(reader.pages, start=1):
        fragments = _read_fragments(page)
        text = clean_text("".join(fragment for fragment, _, _ in fragments))
        raw.append((number, text, _emphasized_lines(fragments)))

    # A document with no emphasised line anywhere has no usable typography:
    # heading detection then falls back to the wording of each line.
    has_typography = any(emphasized for _, _, emphasized in raw)
    return [
        Page(number=number, text=text, emphasized=frozenset(emphasized) if has_typography else None)
        for number, text, emphasized in raw
    ]
