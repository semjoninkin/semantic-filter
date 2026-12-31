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

1. **Skeleton (current):** recursive discovery of Markdown files, excluding
   `.git` and the script's directory `filter/`, and counting of lowercase word
   tokens. Stage 1 requires Python 3.11 or later and only the standard library.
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
a minimal JSON summary. Without `--dry-run`, the current skeleton reports that
stages 2 and 3 are not implemented and exits with status 2.

Git ignores the cache directory and generated reports named `lexicon_report.json`.

## Test fixtures

The `fixtures/` directory contains three short sample texts with common English
words. `fixtures/expected.json` lists selected words for each sample as a
reference for future lexicon matching. These files do not contain lexicon data.
They are excluded when scanning the root of this repository and are discovered
when the fixtures directory is scanned directly.

## Continuous integration

The **Vocabulary Filter** workflow in
`.github/workflows/validation-lexicon-filter.yml` runs on pushes to
`feat/executable-filter` that change `filter/**` or the workflow itself, and
also supports manual starts. With Python 3.12, it compiles the script, scans the
fixtures, and verifies the number and names of the discovered files. It then
scans this repository, verifies that the `filter/` directory is excluded, and uploads
`lexicon_report.json` as a workflow artifact. Stage 1 verifies only interfaces
and scanning; lexicon and RoBERTa matching belong to stages 2 and 3.

## License

This script is released under CC0 1.0 Universal. External lexicons and models
remain subject to their own licenses.
