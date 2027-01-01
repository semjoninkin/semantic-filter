#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Lexicon filter (stage 1).

Stage 1 discovers Markdown files, counts word tokens, and matches text against
the repository's words.yaml. Word matching runs the pipeline tokenization,
stemming (NLTK Snowball, English), spaCy lemmatization (en_core_web_sm),
matching against words.yaml, and reporting. External lexicon loading and model
analysis are planned for later stages. Requires Python 3.11 or later; word
matching requires PyYAML, NLTK, and spaCy with en_core_web_sm.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import token
import tokenize as python_tokenize
from dataclasses import dataclass
from bisect import bisect_right
from pathlib import Path
from typing import Any

DEFAULT_ROBERTA_MODEL = "j-hartmann/emotion-english-distilroberta-base"
CACHE_DIR = Path("filter/.cache")
DEFAULT_WORDS_PATH = Path(__file__).resolve().parent.parent / "words.yaml"
DEFAULT_STOPLIST_PATH = DEFAULT_WORDS_PATH.parent / "stoplist.yaml"
REVIEW_NOTE = (
    "README.md describes technical senses in the keep field and assigns the "
    "distinction between technical and other senses to review, but it defines "
    "no automatic rule for that distinction. Matches for entries with a keep "
    "field are therefore marked needs_review."
)
WORD_FORMS_NOTE = (
    "Word forms are matched exactly as listed in words.yaml or through its "
    "patterns (match_type exact), through spaCy lemmas (match_type lemma), or "
    "through NLTK Snowball stems (match_type stem). Precedence is exact > lemma "
    "> stem. A match found only through a stem is always needs_review."
)
PIPELINE = (
    "tokenization",
    "stemming",
    "spacy_lemmatization",
    "matching",
    "report",
)
MATCH_TYPES = ("exact", "lemma", "stem")
STATUSES = ("flagged", "needs_review", "reviewed")
DEFAULT_REVIEWS_PATH = Path(__file__).resolve().parent / "reviews.yaml"
DEFAULT_SPACY_MODEL = "en_core_web_sm"
_STEMMER: Any = None
_NLP: Any = None
APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'"})
CONTEXTS = ("text", "code_block", "inline_code", "link", "heading", "code_file", "import")
CODE_CONTEXTS = ("code_file", "code_block", "inline_code")
CODE_SUFFIX = ".py"
FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
HEADING_PATTERN = re.compile(r"^ {0,3}#{1,6}(?:[ \t]+|$)")
SETEXT_PATTERN = re.compile(r"^ {0,3}(?:=+|-+)[ \t]*$")
LIST_PATTERN = re.compile(r"^[ \t]*(?:[-+*]|\d+[.)])[ \t]+")
QUOTE_PATTERN = re.compile(r"^ {0,3}>")
INLINE_CODE_PATTERN = re.compile(
    r"(?<!`)(?P<ticks>`+)(?!`)(.+?)(?<!`)(?P=ticks)(?!`)", re.DOTALL
)
LINK_PATTERN = re.compile(
    r"!?\[[^\]\n]*\]\((?:[^()\n]|\([^()\n]*\))*\)"
    r"|!?\[[^\]\n]+\]\[[^\]\n]*\]"
    r"|<(?:https?://|mailto:)[^>\s]+>"
    r"|(?<![\w/<])https?://[^\s<>]+"
    r"|^ {0,3}\[[^\]\n]+\]:[ \t]*\S+.*$",
    re.MULTILINE,
)


def normalize_apostrophes(text: str) -> str:
    """Replace typographic apostrophes with straight apostrophes, preserving length."""
    return text.translate(APOSTROPHES)


WORD_PATTERN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")
DERIVED_TOKEN_PATTERN = re.compile(r"[^\W\d]+(?:'[^\W\d]+)*")
I_EXCLUSION = re.compile(r" *[=+\-\u2212\u00b7\u00d7\u2297\u2295(]")


def find_markdown_files(root: Path) -> list[Path]:
    """Return sorted Markdown files under root, excluding .git and this tool.

    The directory containing this script is excluded, including its fixtures.
    When the fixtures directory itself is the root, its Markdown files are
    discovered.
    """
    root = Path(root)
    excluded = Path(__file__).resolve().parent
    found: list[Path] = []
    for current, directories, files in os.walk(root):
        directory = Path(current)
        directories[:] = [
            name
            for name in directories
            if name != ".git" and (directory / name).resolve() != excluded
        ]
        for name in files:
            path = directory / name
            if name.endswith(".md") and path.is_file():
                found.append(path)
    return sorted(found)


def find_scan_files(root: Path, include_code: bool = False) -> list[Path]:
    """Return sorted files to scan: Markdown, plus Python files when opted in.

    The exclusions are the same as for find_markdown_files.
    """
    root = Path(root)
    found = find_markdown_files(root)
    if not include_code:
        return found
    excluded = Path(__file__).resolve().parent
    for current, directories, files in os.walk(root):
        directory = Path(current)
        directories[:] = [
            name
            for name in directories
            if name != ".git" and (directory / name).resolve() != excluded
        ]
        for name in files:
            path = directory / name
            if name.endswith(CODE_SUFFIX) and path.is_file():
                found.append(path)
    return sorted(found)


def tokenize(text: str) -> list[str]:
    """Extract lowercase word tokens, preserving apostrophes within words."""
    normalized = normalize_apostrophes(text).lower()
    return WORD_PATTERN.findall(normalized)


@dataclass(frozen=True)
class WordEntry:
    """A compiled entry from words.yaml."""

    word: str
    category: str
    status: str
    keep: str | None
    patterns: tuple[re.Pattern[str], ...]
    mode: str = "word"


def load_words(path: Path) -> list[WordEntry]:
    """Load and compile word and pattern entries from a words.yaml file."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of word entries")

    entries: list[WordEntry] = []
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: entry {index} is not a mapping")
        word = item.get("word")
        category = item.get("category")
        status = item.get("status", "candidate")
        mode = item.get("mode", "word")
        keep = item.get("keep")
        if not isinstance(word, str) or not word.strip():
            raise ValueError(f"{path}: entry {index} has no valid word")
        if not isinstance(category, str) or not category:
            raise ValueError(f"{path}: entry {word!r} has no valid category")
        if status not in ("candidate", "cleared"):
            raise ValueError(f"{path}: entry {word!r} has invalid status {status!r}")
        if keep is not None and not isinstance(keep, str):
            raise ValueError(f"{path}: entry {word!r} has a non-text keep field")

        if mode == "word":
            literal = r"\s+".join(re.escape(part) for part in word.split())
            expressions = [r"(?<!\w)" + literal + r"(?!\w)"]
        elif mode == "pattern":
            expressions = item.get("patterns")
            if (
                not isinstance(expressions, list)
                or not expressions
                or not all(isinstance(p, str) and p for p in expressions)
            ):
                raise ValueError(f"{path}: entry {word!r} has no valid patterns")
        else:
            raise ValueError(f"{path}: entry {word!r} has invalid mode {mode!r}")

        entries.append(
            WordEntry(
                word=word,
                category=category,
                status=status,
                keep=keep,
                patterns=tuple(
                    re.compile(normalize_apostrophes(expression), re.IGNORECASE)
                    for expression in expressions
                ),
                mode=mode,
            )
        )
    return entries


@dataclass
class Block:
    """A sequence of document lines that can be scanned together."""

    kind: str
    lines: list[int]


def document_blocks(lines: list[str]) -> list[Block]:
    """Split Markdown into paragraphs, headings, and individual code lines."""
    blocks: list[Block] = []
    paragraph: list[int] = []
    fence_char = ""
    fence_length = 0

    def flush() -> None:
        if paragraph:
            blocks.append(Block("text", list(paragraph)))
            paragraph.clear()

    for index, line in enumerate(lines):
        fence = FENCE_PATTERN.match(line)
        if fence_char:
            blocks.append(Block("code_block", [index]))
            if (
                fence
                and fence.group(1)[0] == fence_char
                and len(fence.group(1)) >= fence_length
                and not fence.group(2).strip()
            ):
                fence_char = ""
                fence_length = 0
            continue
        if fence and not (
            fence.group(1)[0] == "`" and "`" in fence.group(2)
        ):
            flush()
            fence_char = fence.group(1)[0]
            fence_length = len(fence.group(1))
            blocks.append(Block("code_block", [index]))
            continue
        if not line.strip():
            flush()
            continue
        if HEADING_PATTERN.match(line):
            flush()
            blocks.append(Block("heading", [index]))
            continue
        if paragraph and SETEXT_PATTERN.match(line):
            blocks.append(Block("heading", list(paragraph)))
            paragraph.clear()
            continue
        if LIST_PATTERN.match(line) or QUOTE_PATTERN.match(line):
            flush()
        paragraph.append(index)
    flush()
    return blocks


@dataclass
class JoinedText:
    """Normalized scan text with a mapping back to original character offsets."""

    text: str
    starts: list[int]
    ends: list[int]


def join_lines(original: str, parts: list[tuple[int, int]]) -> JoinedText:
    """Join one or more lines, replacing soft line breaks with a single space."""
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    previous_end = 0
    for index, (start, end) in enumerate(parts):
        if index > 0:
            while start < end and original[start].isspace():
                start += 1
            chars.append(" ")
            starts.append(previous_end)
            ends.append(start)
        if index < len(parts) - 1:
            while end > start and original[end - 1].isspace():
                end -= 1
        for position in range(start, end):
            chars.append(normalize_apostrophes(original[position]))
            starts.append(position)
            ends.append(position + 1)
        previous_end = end
    return JoinedText("".join(chars), starts, ends)


def markdown_contexts(
    original: str,
    parts: list[tuple[int, int]],
    blocks: list[Block],
) -> list[str]:
    """Classify every character of a Markdown document by its context."""
    contexts = ["text"] * len(original)

    def mark(start: int, end: int, context: str) -> None:
        contexts[start:end] = [context] * (end - start)

    for block in blocks:
        if block.kind == "code_block":
            for index in block.lines:
                mark(parts[index][0], parts[index][1], "code_block")
            continue
        start = parts[block.lines[0]][0]
        end = parts[block.lines[-1]][1]
        segment = original[start:end]
        if block.kind == "heading":
            mark(start, end, "heading")
        for match in LINK_PATTERN.finditer(segment):
            mark(start + match.start(), start + match.end(), "link")
        for match in INLINE_CODE_PATTERN.finditer(segment):
            mark(start + match.start(), start + match.end(), "inline_code")
    return contexts


def get_stemmer() -> Any:
    """Return the cached NLTK Snowball stemmer for English."""
    global _STEMMER
    if _STEMMER is None:
        from nltk.stem import SnowballStemmer

        _STEMMER = SnowballStemmer("english")
    return _STEMMER


def get_nlp() -> Any:
    """Return the cached spaCy pipeline used for lemmatization."""
    global _NLP
    if _NLP is None:
        import spacy

        _NLP = spacy.load(DEFAULT_SPACY_MODEL, disable=["parser", "ner"])
    return _NLP


def stem_word(word: str) -> str:
    """Return the Snowball stem of a lowercase word."""
    return str(get_stemmer().stem(word))


def lemmatize_tokens(text: str, spans: list[tuple[int, int]]) -> list[str]:
    """Lemmatize regex word tokens with spaCy, using the surrounding text.

    Each regex token receives the lemma of the spaCy token that covers its
    start. If no spaCy token covers it, the lowercase token itself is used.
    """
    normalized = normalize_apostrophes(text)
    doc = get_nlp()(normalized)
    spacy_spans = [(token.idx, token.idx + len(token.text), token.lemma_) for token in doc]
    spacy_spans.sort(key=lambda item: item[0])
    starts = [item[0] for item in spacy_spans]
    lemmas: list[str] = []
    for start, end in spans:
        position = bisect_right(starts, start) - 1
        lemma = ""
        if position >= 0 and spacy_spans[position][1] > start:
            lemma = spacy_spans[position][2]
        if not lemma or lemma == "-PRON-":
            lemma = normalized[start:end]
        lemmas.append(normalize_apostrophes(lemma).lower())
    return lemmas


def single_word_key(word: str) -> str | None:
    """Return the lowercase form of a single-word entry, or None for phrases."""
    parts = normalize_apostrophes(word).lower().split()
    if len(parts) != 1 or not WORD_PATTERN.fullmatch(parts[0]):
        return None
    return parts[0]


def load_stoplist(path: Path) -> frozenset[str]:
    """Load Python keywords and standard library module names from YAML."""
    import yaml

    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"keywords", "stdlib_modules"}:
        raise ValueError(
            f"{path}: expected a mapping with keywords and stdlib_modules"
        )
    names: set[str] = set()
    for section in ("keywords", "stdlib_modules"):
        values = data[section]
        if not isinstance(values, list) or not all(
            isinstance(value, str) and value for value in values
        ):
            raise ValueError(f"{path}: {section} must be a list of non-empty strings")
        names.update(values)
    return frozenset(names)


@dataclass(frozen=True)
class CodeToken:
    """A Python token with offsets into the scanned document."""

    kind: int
    text: str
    start: int
    end: int


def code_tokens(text: str, start: int, end: int) -> list[CodeToken]:
    """Tokenize a code region, ignoring indentation of extracted fragments.

    Comments and the contents of string literals remain separate tokens.
    If the region ends in incomplete Python source, tokens read before the
    error are retained so that report-only scanning can continue.
    """
    chars: list[str] = []
    mapping: list[int] = []
    at_line_start = True
    position = start
    while position < end:
        char = text[position]
        if at_line_start and char in " \t\f":
            position += 1
            continue
        if char == "\r":
            if position + 1 < end and text[position + 1] == "\n":
                position += 1
                continue
            char = "\n"
        chars.append(char)
        mapping.append(position)
        at_line_start = char == "\n"
        position += 1

    source = "".join(chars)
    line_offsets = [0]
    for index, char in enumerate(source):
        if char == "\n":
            line_offsets.append(index + 1)

    def offset(location: tuple[int, int], is_end: bool = False) -> int:
        row, column = location
        if row - 1 >= len(line_offsets):
            index = len(source)
        else:
            index = min(line_offsets[row - 1] + column, len(source))
        if is_end:
            return mapping[index - 1] + 1 if index > 0 else start
        return mapping[index] if index < len(mapping) else end

    result: list[CodeToken] = []
    ignored = {
        token.COMMENT,
        token.NL,
        token.INDENT,
        token.DEDENT,
        token.ENCODING,
        token.ENDMARKER,
    }
    try:
        for item in python_tokenize.generate_tokens(io.StringIO(source).readline):
            if item.type in ignored:
                continue
            result.append(
                CodeToken(
                    item.type,
                    item.string,
                    offset(item.start),
                    offset(item.end, is_end=True),
                )
            )
    except (python_tokenize.TokenError, SyntaxError, ValueError):
        pass
    return result


def import_components(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Return spans of module-name components in Python import statements.

    Aliases and the names imported from a module are not module paths.
    Dotted module paths are returned component by component.
    """
    tokens = code_tokens(text, start, end)
    found: list[tuple[int, int]] = []

    def at(index: int, value: str) -> bool:
        if index >= len(tokens):
            return False
        item = tokens[index]
        return item.kind in (token.NAME, token.OP) and item.text == value

    def is_name(index: int) -> bool:
        return index < len(tokens) and tokens[index].kind == token.NAME

    def ended(index: int) -> bool:
        return (
            index >= len(tokens)
            or tokens[index].kind == token.NEWLINE
            or at(index, ";")
        )

    def dotted(index: int) -> tuple[list[tuple[int, int]], int]:
        components: list[tuple[int, int]] = []
        if not is_name(index):
            return components, index
        components.append((tokens[index].start, tokens[index].end))
        index += 1
        while at(index, ".") and is_name(index + 1):
            components.append((tokens[index + 1].start, tokens[index + 1].end))
            index += 2
        return components, index

    def binding(index: int) -> int | None:
        """Skip one imported name and its alias; return None for invalid syntax."""
        if not is_name(index):
            return None
        index += 1
        if at(index, "as"):
            if not is_name(index + 1):
                return None
            index += 2
        return index

    for index, item in enumerate(tokens):
        statement_start = (
            index == 0
            or tokens[index - 1].kind == token.NEWLINE
            or at(index - 1, ";")
            or at(index - 1, ":")
        )
        if not statement_start or item.kind != token.NAME:
            continue

        if item.text == "import":
            cursor = index + 1
            components_all: list[tuple[int, int]] = []
            valid = True
            while True:
                components, cursor = dotted(cursor)
                if not components:
                    valid = False
                    break
                components_all.extend(components)
                if at(cursor, "as"):
                    if not is_name(cursor + 1):
                        valid = False
                        break
                    cursor += 2
                if not at(cursor, ","):
                    break
                cursor += 1
            if valid and ended(cursor):
                found.extend(components_all)

        elif item.text == "from":
            cursor = index + 1
            relative = False
            while at(cursor, ".") or at(cursor, "..."):
                relative = True
                cursor += 1
            components, cursor = dotted(cursor)
            if (not components and not relative) or not at(cursor, "import"):
                continue
            cursor += 1
            if at(cursor, "*"):
                if ended(cursor + 1):
                    found.extend(components)
                continue
            parenthesized = at(cursor, "(")
            if parenthesized:
                cursor += 1
            valid = True
            while True:
                next_cursor = binding(cursor)
                if next_cursor is None:
                    valid = False
                    break
                cursor = next_cursor
                if not at(cursor, ","):
                    break
                cursor += 1
                if parenthesized and at(cursor, ")"):
                    break
            if not valid:
                continue
            if parenthesized:
                if not at(cursor, ")"):
                    continue
                cursor += 1
            if ended(cursor):
                found.extend(components)
    return found


def code_regions(
    text: str,
    parts: list[tuple[int, int]],
    blocks: list[Block],
    code_file: bool,
) -> list[tuple[int, int]]:
    """Return Python file, fenced code, and inline code regions for import parsing."""
    if code_file:
        return [(0, len(text))]
    regions: list[tuple[int, int]] = []
    index = 0
    while index < len(blocks):
        block = blocks[index]
        if block.kind == "code_block":
            first = block.lines[0]
            opening = FENCE_PATTERN.match(text[parts[first][0]:parts[first][1]])
            fence = opening.group(1) if opening else ""
            index += 1
            content: list[int] = []
            while index < len(blocks) and blocks[index].kind == "code_block":
                line_index = blocks[index].lines[0]
                index += 1
                closing = FENCE_PATTERN.match(
                    text[parts[line_index][0]:parts[line_index][1]]
                )
                if (
                    fence
                    and closing
                    and closing.group(1)[0] == fence[0]
                    and len(closing.group(1)) >= len(fence)
                    and not closing.group(2).strip()
                ):
                    break
                content.append(line_index)
            if content:
                regions.append((parts[content[0]][0], parts[content[-1]][1]))
            continue
        block_start = parts[block.lines[0]][0]
        block_end = parts[block.lines[-1]][1]
        for match in INLINE_CODE_PATTERN.finditer(text[block_start:block_end]):
            regions.append(
                (block_start + match.start(2), block_start + match.end(2))
            )
        index += 1
    return regions


def is_identifier_char(char: str) -> bool:
    """Return whether a character can be part of a Python identifier."""
    return char.isalnum() or char == "_"


def match_text(
    text: str,
    entries: list[WordEntry],
    file: str,
    code_file: bool = False,
    stoplist: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Match Markdown or Python source against candidate word entries.

    Pattern-mode entries are matched across soft line breaks within a paragraph.
    Word-mode entries are matched line by line. Overlapping matches of the same
    entry are merged into one span; different entries remain separate. Cleared
    entries are omitted. Each hit records the starting line and the context of
    its first character, while matched text retains the original characters.
    """
    split = text.splitlines(keepends=True)
    lines: list[str] = []
    parts: list[tuple[int, int]] = []
    line_starts: list[int] = []
    offset = 0
    for raw in split:
        content = raw.splitlines()[0] if raw else ""
        lines.append(content)
        parts.append((offset, offset + len(content)))
        line_starts.append(offset)
        offset += len(raw)

    if code_file:
        # Python source is matched line by line; every hit is code_file.
        blocks = [
            Block("code", [index])
            for index in range(len(lines))
            if lines[index].strip()
        ]
        contexts = ["code_file"] * len(text)
    else:
        blocks = document_blocks(lines)
        contexts = markdown_contexts(text, parts, blocks)
    collected: list[tuple[int, int, dict[str, Any]]] = []

    for block in blocks:
        single = [join_lines(text, [parts[index]]) for index in block.lines]
        joined = (
            single[0]
            if len(single) == 1
            else join_lines(text, [parts[index] for index in block.lines])
        )
        for entry_index, entry in enumerate(entries):
            if entry.status == "cleared":
                continue
            scans = [joined] if entry.mode == "pattern" else single
            spans: list[tuple[int, int]] = []
            for scan in scans:
                for pattern in entry.patterns:
                    for match in pattern.finditer(scan.text):
                        if match.start() == match.end():
                            raise ValueError(
                                f"Entry {entry.word!r} produced an empty match"
                            )
                        spans.append(
                            (scan.starts[match.start()], scan.ends[match.end() - 1])
                        )
            spans.sort(key=lambda span: (span[0], -span[1]))
            merged: list[tuple[int, int]] = []
            for start, end in spans:
                if merged and start < merged[-1][1]:
                    previous_start, previous_end = merged[-1]
                    merged[-1] = (previous_start, max(previous_end, end))
                else:
                    merged.append((start, end))
            for start, end in merged:
                line_number = bisect_right(line_starts, start)
                hit = {
                    "file": file,
                    "line": line_number,
                    "term": entry.word,
                    "category": entry.category,
                    "matched": text[start:end],
                    "status": "needs_review" if entry.keep else "flagged",
                    "keep": entry.keep,
                    "context": contexts[start],
                }
                hit["match_type"] = "exact"
                collected.append((start, entry_index, hit))

    collected.extend(
        derived_hits(text, entries, file, line_starts, contexts, collected)
    )
    collected.sort(key=lambda item: (item[0], item[1]))
    if stoplist is None:
        stoplist = load_stoplist(DEFAULT_STOPLIST_PATH)

    imports: set[tuple[int, int]] = set()
    for region_start, region_end in code_regions(text, parts, blocks, code_file):
        imports.update(import_components(text, region_start, region_end))

    result: list[dict[str, Any]] = []
    for start, _, hit in collected:
        end = start + len(hit["matched"])
        if hit["context"] in CODE_CONTEXTS:
            token_start, token_end = start, end
            while token_start > 0 and is_identifier_char(text[token_start - 1]):
                token_start -= 1
            while token_end < len(text) and is_identifier_char(text[token_end]):
                token_end += 1
            # The stop list takes precedence, including for module imports.
            if text[token_start:token_end] in stoplist:
                continue
            if (start, end) in imports:
                hit["context"] = "import"
                hit["suggestion"] = "suggest_rename"
        result.append(hit)
    return result


def derived_hits(
    text: str,
    entries: list[WordEntry],
    file: str,
    line_starts: list[int],
    contexts: list[str],
    exact: list[tuple[int, int, dict[str, Any]]],
) -> list[tuple[int, int, dict[str, Any]]]:
    """Find lemma and stem matches for single-word tokens.

    Tokens already covered by an exact hit of the same entry are skipped.
    A lemma match takes precedence over a stem match for the same entry and
    token. Stem-only matches are always needs_review.
    """
    spans = [
        match.span()
        for match in DERIVED_TOKEN_PATTERN.finditer(normalize_apostrophes(text))
    ]
    if not spans:
        return []
    lemmas = lemmatize_tokens(text, spans)

    by_lemma: dict[str, list[int]] = {}
    by_stem: dict[str, list[int]] = {}
    for index, entry in enumerate(entries):
        if entry.status == "cleared":
            continue
        key = single_word_key(entry.word)
        if key is None:
            continue
        by_lemma.setdefault(key, []).append(index)
        by_stem.setdefault(stem_word(key), []).append(index)

    exact_by_entry: dict[str, list[tuple[int, int]]] = {}
    for start, entry_index, hit in exact:
        exact_by_entry.setdefault(entries[entry_index].word, []).append(
            (start, start + len(hit["matched"]))
        )

    found: list[tuple[int, int, dict[str, Any]]] = []
    for (start, end), lemma in zip(spans, lemmas):
        surface = normalize_apostrophes(text[start:end]).lower()
        lemma_entries = set(by_lemma.get(lemma, []))
        stem_entries = set(by_stem.get(stem_word(surface), []))
        for entry_index in sorted(lemma_entries | stem_entries):
            entry = entries[entry_index]
            if any(
                a < end and start < b
                for a, b in exact_by_entry.get(entry.word, [])
            ):
                continue
            if entry.word == "I":
                surface_original = text[start:end]
                if surface_original.lower() == "i" and surface_original != "I":
                    continue
                if surface_original == "I" and I_EXCLUSION.match(text, end):
                    continue
            if entry_index in lemma_entries:
                match_type = "lemma"
                status = "needs_review" if entry.keep else "flagged"
            else:
                match_type = "stem"
                status = "needs_review"
            found.append(
                (
                    start,
                    entry_index,
                    {
                        "file": file,
                        "line": bisect_right(line_starts, start),
                        "term": entry.word,
                        "category": entry.category,
                        "matched": text[start:end],
                        "status": status,
                        "keep": entry.keep,
                        "context": contexts[start],
                        "match_type": match_type,
                    },
                )
            )
    return found


@dataclass(frozen=True)
class Review:
    """A recorded review decision for a needs_review hit."""

    term: str
    file: str
    matched: str
    decision: str
    note: str | None


def load_reviews(path: Path) -> list[Review]:
    """Load review decisions from a reviews.yaml file; a missing file is empty."""
    import yaml

    path = Path(path)
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return []
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of review decisions")
    reviews: list[Review] = []
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: review {index} is not a mapping")
        term, file, matched = item.get("term"), item.get("file"), item.get("matched")
        decision, note = item.get("decision"), item.get("note")
        if not all(isinstance(v, str) and v for v in (term, file, matched)):
            raise ValueError(f"{path}: review {index} needs term, file, and matched")
        if decision not in ("keep", "replace"):
            raise ValueError(f"{path}: review {index} has invalid decision {decision!r}")
        if note is not None and not isinstance(note, str):
            raise ValueError(f"{path}: review {index} has a non-text note")
        reviews.append(Review(term, file, matched, decision, note))
    return reviews


def apply_reviews(hits: list[dict[str, Any]], reviews: list[Review]) -> None:
    """Mark needs_review hits with a recorded decision as reviewed."""
    index = {(r.term, r.file, r.matched): r for r in reviews}
    for hit in hits:
        hit["decision"] = None
        hit["review_note"] = None
        review = index.get((hit["term"], hit["file"], hit["matched"]))
        if review is not None and hit["status"] == "needs_review":
            hit["status"] = "reviewed"
            hit["decision"] = review.decision
            hit["review_note"] = review.note


def build_words_report(
    root: Path,
    entries: list[WordEntry],
    reviews: list[Review] | None = None,
    include_code: bool = False,
    stoplist: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Match all discovered files and return a stage 1 report."""
    root = Path(root)
    if stoplist is None:
        stoplist = load_stoplist(DEFAULT_STOPLIST_PATH)
    reviews = reviews or []
    files = find_scan_files(root, include_code)
    hits: list[dict[str, Any]] = []
    file_counts: dict[str, int] = {}
    for path in files:
        relative = path.relative_to(root).as_posix()
        file_hits = match_text(
            path.read_text(encoding="utf-8"),
            entries,
            relative,
            code_file=path.suffix == CODE_SUFFIX,
            stoplist=stoplist,
        )
        file_counts[relative] = len(file_hits)
        hits.extend(file_hits)
    apply_reviews(hits, reviews)
    return {
        "pipeline": list(PIPELINE),
        "stage": 1,
        "mode": "words",
        "markdown_files": sum(1 for path in files if path.suffix == ".md"),
        "python_files": sum(1 for path in files if path.suffix == CODE_SUFFIX),
        "include_code": include_code,
        "files": file_counts,
        "hit_count": len(hits),
        "counts_by_status": {
            status: sum(1 for hit in hits if hit["status"] == status)
            for status in STATUSES
        },
        "counts_by_match_type": {
            match_type: sum(1 for hit in hits if hit["match_type"] == match_type)
            for match_type in MATCH_TYPES
        },
        "notes": [REVIEW_NOTE, WORD_FORMS_NOTE],
        "counts_by_context": {
            context: sum(1 for hit in hits if hit["context"] == context)
            for context in CONTEXTS
        },
        "hits": hits,
    }


def load_general_inquirer(cache_dir: Path) -> dict[str, Any]:
    """Load the Harvard General Inquirer lexicon (stage 2).

    The lexicon will be downloaded at run time into the cache directory and is
    never committed to the repository. Lexicons are not redistributed; in
    particular, the NRC VAD license forbids redistribution.
    """
    raise NotImplementedError("stage 2")


def load_nrc_vad(cache_dir: Path) -> dict[str, Any]:
    """Load the NRC VAD lexicon (stage 2).

    The lexicon will be downloaded at run time into the cache directory and is
    never committed to the repository. The NRC VAD license forbids
    redistribution.
    """
    raise NotImplementedError("stage 2")


def load_moral_foundations(cache_dir: Path) -> dict[str, Any]:
    """Load the Moral Foundations lexicon (stage 2).

    The lexicon will be downloaded at run time into the cache directory and is
    never committed to the repository. Lexicons are not redistributed; in
    particular, the NRC VAD license forbids redistribution.
    """
    raise NotImplementedError("stage 2")


def score_with_lexicons(
    tokens: list[str], lexicons: dict[str, Any]
) -> dict[str, Any]:
    """Match and score tokens against the loaded lexicons (stage 3)."""
    raise NotImplementedError("stage 3")


def score_with_roberta(text: str, model_name: str) -> dict[str, Any]:
    """Analyze text with a RoBERTa model (stage 3).

    The model is configurable through the --roberta-model option.
    """
    raise NotImplementedError("stage 3")


def build_report(
    files: list[Path],
    lexicons: dict[str, Any],
    model_name: str,
) -> dict[str, Any]:
    """Build the full analysis report for the given files (stage 3)."""
    raise NotImplementedError("stage 3")


def write_report(report: dict[str, Any], out: Path) -> None:
    """Write the full analysis report as JSON (stage 3)."""
    raise NotImplementedError("stage 3")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Scan Markdown files for lexicon and RoBERTa analysis (stage 1)."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Repository root containing the Markdown files (default: .).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("lexicon_report.json"),
        help="Output JSON report path (default: lexicon_report.json).",
    )
    parser.add_argument(
        "--roberta-model",
        default=DEFAULT_ROBERTA_MODEL,
        help=f"RoBERTa model identifier (default: {DEFAULT_ROBERTA_MODEL}).",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--dry-run",
        action="store_true",
        help="List Markdown files and count tokens without running analysis.",
    )
    modes.add_argument(
        "--match-words",
        action="store_true",
        help="Match Markdown files against the local word list.",
    )
    parser.add_argument(
        "--words",
        type=Path,
        default=DEFAULT_WORDS_PATH,
        help="Word list for --match-words (default: words.yaml of this repository).",
    )
    parser.add_argument(
        "--include-code",
        action="store_true",
        help="Also scan Python (*.py) files. By default only Markdown is scanned.",
    )
    parser.add_argument(
        "--stoplist",
        type=Path,
        default=DEFAULT_STOPLIST_PATH,
        help="Stop list for --match-words (default: stoplist.yaml next to words.yaml).",
    )
    parser.add_argument(
        "--reviews",
        type=Path,
        default=DEFAULT_REVIEWS_PATH,
        help="Review baseline for --match-words (default: filter/reviews.yaml).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run a stage 1 dry run, or report that later stages are unavailable."""
    args = parse_args(argv)
    if not args.dry_run and not args.match_words:
        print(
            "Stages 2-3 (lexicon loading, analysis, and reporting) are not implemented. "
            "Use --dry-run to list Markdown files and count tokens, or --match-words "
            "to match the local word list.",
            file=sys.stderr,
        )
        return 2

    root: Path = args.repo_root
    if not root.is_dir():
        print(f"Repository root is not a directory: {root}", file=sys.stderr)
        return 1

    if args.match_words:
        words_report = build_words_report(
            root,
            load_words(args.words),
            load_reviews(args.reviews),
            include_code=args.include_code,
            stoplist=load_stoplist(args.stoplist),
        )
        args.out.write_text(
            json.dumps(words_report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        counts = words_report["counts_by_status"]
        print(f"Markdown files: {words_report['markdown_files']}")
        if args.include_code:
            print(f"Python files: {words_report['python_files']}")
        print(
            f"Hits: {words_report['hit_count']} "
            f"(flagged: {counts['flagged']}, needs_review: {counts['needs_review']}, "
            f"reviewed: {counts['reviewed']})"
        )
        types = words_report["counts_by_match_type"]
        print(
            f"Match types: exact: {types['exact']}, lemma: {types['lemma']}, "
            f"stem: {types['stem']}"
        )
        for hit in words_report["hits"]:
            if hit["match_type"] != "exact":
                print(
                    f"{hit['match_type']}: {hit['file']}:{hit['line']} "
                    f"{hit['matched']!r} -> {hit['term']} ({hit['status']})"
                )
        for hit in words_report["hits"]:
            if hit.get("suggestion") == "suggest_rename":
                print(
                    f"suggest_rename: {hit['file']}:{hit['line']} "
                    f"{hit['matched']!r} -> {hit['term']} "
                    f"({hit['match_type']}, {hit['status']})"
                )
        for hit in words_report["hits"]:
            if hit["status"] == "reviewed":
                print(
                    f"reviewed: {hit['file']}:{hit['line']} {hit['matched']!r} "
                    f"-> {hit['term']} decision={hit['decision']}"
        )
        print(REVIEW_NOTE)
        print(WORD_FORMS_NOTE)
        return 0

    files = find_scan_files(root, args.include_code)
    total_tokens = 0
    for path in files:
        print(path.relative_to(root).as_posix())
        total_tokens += len(tokenize(path.read_text(encoding="utf-8")))

    markdown_count = sum(1 for path in files if path.suffix == ".md")
    print(f"Markdown files: {markdown_count}")
    if args.include_code:
        print(f"Python files: {len(files) - markdown_count}")
    print(f"Total tokens: {total_tokens}")

    report = {
        "stage": 1,
        "markdown_files": markdown_count,
        "tokens": total_tokens,
        "roberta_model": args.roberta_model,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
