# SPDX-License-Identifier: CC0-1.0
"""Tokenization: word tokens, Markdown structure, and Python import parsing.

Input: document text (Markdown, or Python source scanned as text).
Output: lowercase word tokens; Markdown blocks and per-character contexts;
joined lines with offset maps; spans of module-name components in import
statements. Depends only on the standard library.
"""

from __future__ import annotations

import io
import re
import token
import tokenize as python_tokenize
from dataclasses import dataclass

APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'"})
CONTEXTS = ("text", "code_block", "inline_code", "link", "heading", "code_file", "import", "path", "config_file")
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


def tokenize(text: str) -> list[str]:
    """Extract lowercase word tokens, preserving apostrophes within words."""
    normalized = normalize_apostrophes(text).lower()
    return WORD_PATTERN.findall(normalized)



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

