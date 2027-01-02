# Dharma Filter — Design Notes

## Principle

Semantic filtering via open-weight models is an **approximation**, not a judgment.
The dharma in canonical texts is carried by distinctions that often hinge on a single word in context — exactly the nuance a statistical model smooths away.

Asking a model that itself does not know the canon to decide what aligns with the canon is a category error.

## The Gap

- Statistical models compress meaning into probability distributions.
- Dharma distinctions are **binary and contextual**: allowed / not allowed, in this sentence, under this rule.
- A probability threshold cannot express "this word is fine in a scientific paper but not here."

## Approach: Formal Verification Instead of Probabilistic Filtering

If dharma is formalizable as a set of constraints, verification becomes **deterministic**, not probabilistic:

1. **Encode rules as predicates** — each canonical constraint becomes a checkable function: `allowed(token, context, rule) -> bool`.
2. **Pass the filter through successive passes**:
   - Pass 1, lexical: word matching against `words.yaml`, which produces the candidates.
   - Pass 2, dictionary: scoring with the external dictionaries. It runs as a separate command and does not change the word report.
   - Pass 3, cleanup-before: deterministic predicate checks before the model pass.
   - Pass 4, model: semantic model as a *candidate proposer*, never as the final judge — its output is accepted only after the cleanup pass.
     - The model pass runs two sub-passes over the same text: a toxicity pass and an emotion pass.
     - The candidates of both passes are combined as a union: a word proposed by either sub-pass is checked by the cleanup pass, so no candidate is lost.
     - A word proposed by both passes is marked as higher priority. The priority only orders the review; it never decides.
     - The passes run one after another, and each pass produces candidates. Later passes requalify candidates that turn out to be false positives.
     - Only verified items change their status. Until then, the outcome of each pass is recorded in the report (report mode).
   - Pass 5, cleanup-after: the same deterministic predicate checks, after the model pass.
   - Pass 6, verification: LLM verdicts plus explicit `allow` decisions of cleanup-after remove false positives from the report into `rejected`.
3. **Separate scientific usage from repository content** — words legitimate in academic prose are not automatically legitimate inside the repo. The filter's scope is the repository, not the literature.

**Canonical rules**

- Cleanup-before and cleanup-after apply the same rules, from `rules.yaml`.
- Verification reads `verdicts.yaml`, which holds verdicts produced by an LLM review (`false_positive` | `confirmed`), never manual word-by-word labelling.
- A `deny` decision never removes a word: denied words are true positives and stay in the report.
- A `confirmed` verdict is stronger than an `allow` rule: the word stays and is marked verified.
- Removed words are never deleted silently; they move to `rejected` together with their reason.

`passes.yaml` in the repository root defines the passes and their order: lexical, dictionary, cleanup-before, model, cleanup-after, and verification. The rules validate candidates before and after the models, and the final verification pass (LLM verdicts plus explicit allow rules) removes false positives from the report into `rejected`. The order numbers in that file decide the sequence.

`models.yaml` in the repository root is the only place where the models and their passes are declared. Every selected entry that refers to the model pass runs as a separate sub-pass, in the order of that file.

[environment/README.md](environment/README.md) is the canonical description of the development environment.

## Non-goals

- Not rewriting or censoring scientific works.
- Not training or fine-tuning the semantic model on dharma texts (that would bake approximation into the judge).

## Open Questions

- Which subset of the canon is strict enough to formalize without losing the living distinction?
- How to version rule changes so the predicate set stays auditable?
