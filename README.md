# vocabulary-filter

A list of English words that can be technically correct yet carry an unintended meaning in technical and scientific prose, together with the external sources each word comes from.

## Purpose

- Words such as *use*, *tool*, *utilize* and *utility* describe something as a mere means. The list collects such words so texts can be reviewed against it.
- The list is not a ban list. Scientific terms, code identifiers, formulas, paper titles and quotations stay unchanged.

## Method

1. Start from seed words and from the notions in the sources listed in [SOURCES.md](SOURCES.md).
2. Collect the distinct words of the text under review and filter them through annotated lexicons; only flagged words are reviewed by hand.
3. Record every accepted word in [words.yaml](words.yaml) with its category and source. A word without an external source is marked `intuition`.
4. For each word, record in `keep` the technical senses that stay unchanged, so only the unintended senses are flagged.

## Technical senses

Many listed words are also established terms in mathematics, physics or computing, for example *force* in mechanics or *power* in "power series". The optional `keep` field of a word lists the senses in which it stays unchanged. A review flags only the other senses, for example "force the user".

## Files

- [words.yaml](words.yaml): the word list.
- [SOURCES.md](SOURCES.md): external sources and links. Lexicons are not copied here because they carry their own licenses.
- [LICENSE](LICENSE): CC0 1.0.

## Status

Draft. The lexicon filter has not been run yet; words marked `candidate` are still under discussion.
