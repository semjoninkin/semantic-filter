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

## Contextual embedding method (critical)

1. Pass the ~6,000 distinct words of the repository under review through embeddings from open-weight models, and compute a mean-context vector for each word.
2. For the candidate words from [words.yaml](words.yaml), measure how far their vector neighbours in the repository texts shift toward subordination and control compared with a neutral corpus.
3. Set the anomaly threshold statistically, not by eye. For example, a word is flagged when its shift exceeds two standard deviations. Everything below the threshold stays unmarked, and work continues.

Status: planned, not run yet. The models and the neutral corpus are not chosen yet.

## Technical senses

Many listed words are also established terms in mathematics, physics or computing, for example *force* in mechanics or *power* in "power series". The optional `keep` field of a word lists the senses in which it stays unchanged. A review flags only the other senses, for example "force the user".

## Files

- [words.yaml](words.yaml): the word list.
- [SOURCES.md](SOURCES.md): external sources and links. Lexicons are not copied here because they carry their own licenses.
- [LICENSE](LICENSE): CC0 1.0.

## Status

Draft. The lexicon filter has not been run yet; words marked `candidate` are still under discussion.
