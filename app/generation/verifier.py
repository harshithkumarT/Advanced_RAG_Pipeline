"""Check every citation against the text it cites. Nothing unverified leaves here.

A quote counts when, after ironing out PDF artefacts (line breaks, runs of
spaces, words hyphenated across lines, curly quotes, case), it appears in the
cited source.
"""

import re
import unicodedata

from app.models import Citation, Claim, Evidence, SourceRef

MIN_QUOTE_CHARS = 12  # shorter quotes match by accident and prove nothing

_HYPHEN_BREAK = re.compile(r"-[ \t]*\n[ \t]*(?=\w)")
_REPLACE = {
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
}
_DROP = {"\u00ad", "\u200b", "\u200c", "\u200d", "\ufeff"}
_QUOTE_EDGES = " \t\n\"'\u2026"


def _normalize_with_map(text: str, join_hyphens: bool) -> tuple[str, list[int]]:
    """Normalised text plus, for each of its characters, the index it came from."""
    chars: list[str] = []
    origin: list[int] = []
    i = 0
    while i < len(text):
        broken = _HYPHEN_BREAK.match(text, i)
        if broken:
            # "re-\nquest": either a word split across lines ("request") or a real
            # hyphen at a line end ("two-\nday"). The caller tries both readings.
            if not join_hyphens:
                chars.append("-")
                origin.append(i)
            i = broken.end()
            continue
        for ch in unicodedata.normalize("NFKC", text[i]):
            ch = _REPLACE.get(ch, ch)
            if ch in _DROP:
                continue
            if ch.isspace():
                if chars and chars[-1] != " ":
                    chars.append(" ")
                    origin.append(i)
            else:
                for lowered in ch.lower():
                    chars.append(lowered)
                    origin.append(i)
        i += 1
    while chars and chars[-1] == " ":
        chars.pop()
        origin.pop()
    return "".join(chars), origin


def normalize(text: str) -> str:
    return _normalize_with_map(text, join_hyphens=True)[0]


def find_quote(quote: str, source: str) -> str | None:
    """The span of `source` that the quote matches, verbatim, or None."""
    quote = quote.strip(_QUOTE_EDGES)
    while quote.startswith("...") or quote.endswith("..."):
        quote = quote.removeprefix("...").removesuffix("...").strip(_QUOTE_EDGES)

    for join_source in (True, False):
        haystack, origin = _normalize_with_map(source, join_source)
        for join_quote in (True, False):
            needle, _ = _normalize_with_map(quote, join_quote)
            if len(needle) < MIN_QUOTE_CHARS:
                return None
            at = haystack.find(needle)
            if at != -1:
                return source[origin[at] : origin[at + len(needle) - 1] + 1]
    return None


def verify(claims: list[Claim], evidence: list[Evidence]) -> tuple[list[Claim], list[SourceRef]]:
    """Keep only supported claims and the sources they actually use, renumbered by first use."""
    by_index = {e.index: e for e in evidence}
    renumber: dict[int, int] = {}
    sources: dict[int, SourceRef] = {}
    kept: list[Claim] = []

    for claim in claims:
        if not claim.text.strip():
            continue
        supported: list[tuple[int, str]] = []
        for citation in claim.citations:
            item = by_index.get(citation.source)
            span = find_quote(citation.quote, item.section.text) if item else None
            if span is not None and (citation.source, span) not in supported:
                supported.append((citation.source, span))
        if not supported:
            continue  # an unsupported sentence is not shown

        citations = []
        for original, span in supported:
            number = renumber.setdefault(original, len(renumber) + 1)
            section = by_index[original].section
            ref = sources.setdefault(
                number,
                SourceRef(
                    number=number, file_name=section.file_name, page=section.page,
                    heading=section.heading, passage=section.text,
                ),
            )
            if span not in ref.quotes:
                ref.quotes.append(span)
            citations.append(Citation(source=number, quote=span))
        kept.append(Claim(text=claim.text.strip(), citations=citations))

    return kept, [sources[n] for n in sorted(sources)]
