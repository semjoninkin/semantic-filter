# SPDX-License-Identifier: CC0-1.0
"""Matching against the dictionary words.yaml, including the import rule.

Input: document text, compiled words.yaml entries, the file name, whether
the file is Python source, and the stop list.
Output: hits with exact, lemma, or stem match types. Hits in code contexts
whose identifier is in the stop list are removed; remaining hits on
module-name components of import statements get context import and
suggestion suggest_rename. Depends on tokenization, stemming,
lemmatization, and stoplist.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .lemmatization import lemmatize_tokens
from .stemming import stem_word
from .stoplist import DEFAULT_STOPLIST_PATH, is_stoplisted, load_stoplist
from .paths import PathComponent
from .tokenization import (
    CODE_CONTEXTS,
    DERIVED_TOKEN_PATTERN,
    I_EXCLUSION,
    WORD_PATTERN,
    Block,
    code_regions,
    document_blocks,
    import_components,
    join_lines,
    markdown_contexts,
    normalize_apostrophes,
)

# Text immediately left and right of each returned hit, on the same line,
# keyed by id(hit). Cleanup rules read it for their before and after checks.
# The entries are not part of the hit dictionaries, so reports stay unchanged.
HIT_SURROUNDINGS: dict[int, tuple[str, str]] = {}


def same_line_surroundings(text: str, start: int, end: int) -> tuple[str, str]:
    """Return the text left of start and right of end on the same line."""
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", max(end - 1, start))
    if line_end == -1:
        line_end = len(text)
    return text[line_start:start], text[end:max(line_end, end)]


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


def single_word_key(word: str) -> str | None:
    """Return the lowercase form of a single-word entry, or None for phrases."""
    parts = normalize_apostrophes(word).lower().split()
    if len(parts) != 1 or not WORD_PATTERN.fullmatch(parts[0]):
        return None
    return parts[0]


def match_text(
    text: str,
    entries: list[WordEntry],
    file: str,
    code_file: bool = False,
    stoplist: frozenset[str] | None = None,
    path_names: bool = False,
    config_file: bool = False,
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

    if path_names:
        # Each line is one word from a file or directory name.
        blocks = [
            Block("path", [index])
            for index in range(len(lines))
            if lines[index].strip()
        ]
        contexts = ["path"] * len(text)
    elif config_file:
        # Configuration and script files are matched line by line as written.
        blocks = [
            Block("config_file", [index])
            for index in range(len(lines))
            if lines[index].strip()
        ]
        contexts = ["config_file"] * len(text)
    elif code_file:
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
    for start, _, hit in collected:
        HIT_SURROUNDINGS[id(hit)] = same_line_surroundings(
            text, start, start + len(hit["matched"])
        )
    if path_names or config_file:
        # The stop list and the import rule apply only to Python and Markdown code.
        return [hit for _, _, hit in collected]
    if stoplist is None:
        stoplist = load_stoplist(DEFAULT_STOPLIST_PATH)

    imports: set[tuple[int, int]] = set()
    for region_start, region_end in code_regions(text, parts, blocks, code_file):
        imports.update(import_components(text, region_start, region_end))

    result: list[dict[str, Any]] = []
    for start, _, hit in collected:
        end = start + len(hit["matched"])
        if hit["context"] in CODE_CONTEXTS:
            # The stop list takes precedence, including for module imports.
            if is_stoplisted(text, start, end, stoplist):
                continue
            if (start, end) in imports:
                hit["context"] = "import"
                hit["suggestion"] = "suggest_rename"
        result.append(hit)
    return result


def match_path_components(
    components: list[PathComponent], entries: list[WordEntry]
) -> list[dict[str, Any]]:
    """Match words from file and directory names against the dictionary."""
    # Batch distinct-line matching; retain one line per component.
    text = chr(10).join(component.text for component in components)
    if not components:
        return []
    hits = match_text(text, entries, "", path_names=True)
    result: list[dict[str, Any]] = []
    for hit in hits:
        component = components[hit["line"] - 1]
        path_hit = dict(hit)
        if id(hit) in HIT_SURROUNDINGS:
            HIT_SURROUNDINGS[id(path_hit)] = HIT_SURROUNDINGS[id(hit)]
        path_hit["file"] = component.path
        path_hit["line"] = None
        path_hit["context"] = "path"
        path_hit["path_type"] = component.path_type
        result.append(path_hit)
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
