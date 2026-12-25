"""Find section headings on a page and split the page into sections.

When the PDF tells us which lines are bold or larger, that decides. Otherwise
the wording of the line does: short, title-cased or numbered, no sentence
punctuation, and followed by body text.
"""

import re

_NUMBERED = re.compile(r"^\d+(\.\d+)*\.?\s+\S")
_LABEL = re.compile(r":\s*\S")  # "Department: HR" is a field, not a heading
_HTTP = re.compile(r"^(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s", re.IGNORECASE)
_MINOR_WORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with"}


def _shape_ok(line: str, max_words: int) -> bool:
    if not 3 <= len(line) <= 100 or len(line.split()) > max_words:
        return False
    if line[-1] in ".,;:":
        return False
    return any(ch.isalpha() for ch in line)


def _reads_like_a_title(line: str) -> bool:
    if len(line) > 80 or _LABEL.search(line) or _HTTP.match(line):
        return False
    words = line.split()
    if any(word.startswith(("/", "-", "•", "*")) for word in words):
        return False
    numbered = bool(_NUMBERED.match(line))
    if not (numbered or line[0].isupper()):
        return False
    significant = [w for w in words if w[0].isalpha() and w.lower() not in _MINOR_WORDS]
    if not significant:
        return False
    capitalised = sum(1 for w in significant if w[0].isupper())
    return numbered or capitalised / len(significant) >= 0.6


def is_heading(line: str, next_line: str | None, emphasized: bool | None = None) -> bool:
    """`emphasized` is True/False when the PDF's typography is known, None when it is not."""
    line = line.strip()
    if not next_line or not next_line.strip():
        return False  # a heading introduces something
    if emphasized is not None:
        return emphasized and _shape_ok(line, max_words=12)
    return _shape_ok(line, max_words=10) and _reads_like_a_title(line)


def split_sections(page_text: str, emphasized: frozenset[str] | set[str] | None = None) -> list[tuple[str, str]]:
    """(heading, text) pairs in page order. Text before the first heading is 'General'.
    The heading line stays as the first line of its section's text."""
    lines = [line.strip() for line in page_text.split("\n") if line.strip()]
    sections: list[tuple[str, list[str]]] = []
    heading, body, has_body_text = "General", [], False

    for i, line in enumerate(lines):
        following = lines[i + 1] if i + 1 < len(lines) else None
        flag = None if emphasized is None else line in emphasized
        if not is_heading(line, following, flag):
            body.append(line)
            has_body_text = True
        elif heading != "General" and not has_body_text:
            # Title stacked on title: keep the lines, the last one names the section.
            heading = line
            body.append(line)
        else:
            if body:
                sections.append((heading, body))
            heading, body, has_body_text = line, [line], False

    if body:
        sections.append((heading, body))
    return [(h, "\n".join(b)) for h, b in sections]
