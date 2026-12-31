<!-- SPDX-License-Identifier: CC0-1.0 -->

# Vocabulary Filter Script

This script is intended to analyze Markdown files for linguistic, affective, and
moral vocabulary. The target corpus is configured later. Corpus texts are
read-only input and remain unchanged.

## Analysis sources

- **Harvard General Inquirer**: general semantic and evaluative categories.
- **NRC VAD**: valence, arousal, and dominance scores.
- **Moral Foundations**: vocabulary associated with moral foundations.
- **RoBERTa**: contextual analysis with a configurable model, selected through
  `--roberta-model`. The default is
  `j-hartmann/emotion-english-distilroberta-base`.

## Stages

1. **Deterministic matching (current):** recursive discovery of Markdown files,
   excluding `.git` and the script's directory `filter/`, counting of lowercase
   word tokens, and matching against the local `words.yaml`. Stage 1 requires
   Python 3.11 or later. Discovery and dry runs need only the standard library;
   word matching also requires PyYAML.
2. **Lexicon loading (planned):** download and loading of the three lexicons at
   run time into a cache directory.
3. **Run and report (planned):** scoring of texts with the lexicons and RoBERTa,
   followed by generation of the full analysis report.

Lexicons are never committed to the repository or redistributed with it. The
NRC VAD license forbids redistribution. The planned cache directory is
`filter/.cache`.

## Command line

```bash
python filter/lexicon_filter.py --repo-root . --out lexicon_report.json --dry-run
```

A dry run lists the Markdown files, prints the file and token counts, and writes
a minimal JSON summary.

```bash
python filter/lexicon_filter.py --repo-root . --words words.yaml --out word_report.json --match-words
```

With neither option, the script reports that stages 2 and 3 are not implemented
and exits with status 2.

## Local word matching

Matching is case-insensitive. In `word` mode, an entry matches
the whole word or phrase within a line. In `pattern` mode, the
entry's regular expressions define the matches, including the case-sensitive
rules for *I*. Pattern matching joins soft-wrapped lines within a paragraph,
and each hit records the line on which it starts. Patterns do not join text
across blank lines, headings, list-item boundaries, or fenced code lines.
The typographic apostrophes ’ (U+2019) and ‘ (U+2018) are treated as straight
apostrophes during tokenization and matching; the reported match retains the
original characters.

Overlapping matches of the same entry are merged into one span;
matches from different entries are reported separately. Each hit records the
file, line, canonical term, category, matched text, status, `keep` value, and
Markdown `context`.

All Markdown contexts are scanned, including fenced code. The `context` field
is one of `text`, `code_block`, `inline_code`, `link`, or `heading`, determined
by the first character of the match. Fenced code takes precedence, followed by
inline code, links, and headings.

Only forms listed in `words.yaml`, as literal words or through its patterns,
are matched. For example, `resource` matches `resource`, but the unlisted plural
`resources` does not.

Decision on word forms: stemming is not used, because stemmers conflate distinct
words and produce false positives, in particular on mathematical terms. Word
forms are listed explicitly in `words.yaml`, either as separate entries or as
pattern variants, following the approach of prose linters such as Vale and
alex. If the lists become hard to maintain, dictionary-based lemmatization with
spaCy (see `SOURCES.md`) is the accepted fallback.

Entries with status `cleared` are omitted. Matches for candidate entries
without a `keep` field are `flagged`. The root `README.md` describes preserved
technical senses, quotations, and code identifiers, and leaves the distinction
between senses to review; its statistical safeguards concern the later
contextual embedding method. It defines no automatic rule for distinguishing
those senses. Matches for entries with a `keep` field are therefore
`needs_review`, and the report includes an explanation. The explicit exclusion
of mathematical uses of *I* in `words.yaml` still applies.

Git ignores the cache directory and generated reports named `lexicon_report.json`.

## Test fixtures

The `fixtures/` directory contains eight Markdown files:

- `positive/positive.md` and `positive/coverage.md`: together, these texts
  exercise every non-cleared entry in `words.yaml`.
- `negative/negative.md`: technical and mathematical texts with no expected
  hits, including the cleared entries.
- `false_positive/false_positive.md`: mathematical and technical senses expected
  to be marked `needs_review`.
- `markdown/markdown.md`: hits in each Markdown context.
- `line_breaks/line_breaks.md`: soft line breaks and paragraph boundaries.
- `apostrophes/apostrophes.md`: straight and typographic apostrophes.
- `word_forms/word_forms.md`: listed forms and an unlisted inflection.

`fixtures/expected.json` lists the exact expected hits per category and file.
The fixtures are excluded when scanning the root of this repository and are
discovered when the fixtures directory is scanned directly.

```bash
python -m pytest -v filter/tests
```

## Continuous integration

The **Vocabulary Filter** workflow in
`.github/workflows/validation-lexicon-filter.yml` runs on pushes to
`feat/executable-filter` that change `filter/**`, the workflow itself,
`words.yaml`, `README.md`, or `SOURCES.md`, and also supports manual starts.
With Python 3.12, it installs pinned dependencies, compiles the script and tests,
runs dry scans of the fixtures and this repository, matches this repository
against `words.yaml`, and runs the tests. It uploads the reports and JUnit test
results as workflow artifacts. Stage 1 does not download external lexicons or
run models.

## License

This script is released under CC0 1.0 Universal. External lexicons and models
remain subject to their own licenses.
