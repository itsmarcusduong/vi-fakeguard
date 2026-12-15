# Protocol M6 explanations: show why the demo gives its verdict

Merged before the run (issue #28). Amendments are appended with a date; rules below are not changed
after results are seen.

## Question
Can the demo show, next to its verdict, what in the input the verdict rests on, without inventing
reasons? The served system stays E2 (ADR-0005), file for file the published `e2-model-v1`. Nothing
is re-trained.

Rejected: an LLM-written rationale (fluent, but not tied to how the classifier decided) and
token-level attribution such as integrated gradients (noisy on a 2-sentence input and hard to check
against the annotations).

## Data
Article split of ADR-0003 (`results/m2_split.json`), dataset revision pinned in M2. Dev (726 claims,
113 articles) is used for every choice below. Test (1,448 claims, 186 articles) is scored once, at
the end of the same run, only for what the rules below decide to show. The annotated `Evidence`
column is used for measurement only, never as demo input.

## Reproduction gate (the run stops if either fails)
1. The demo path (`Verifier`, CPU, full precision) on dev agrees with the dev predictions stored
   for E2 seed 42 in `results/m4_evidence.json` under the M5 CPU-gate rule: agreement >= 0.99 and
   |macro-F1 difference| <= 0.005.
2. The new per-sentence retrieval, joined with a single space, equals `Verifier.evidence` exactly
   for every dev claim (the refactor changes nothing the model reads).

## A. Sentence occlusion (faithful to the model by construction)
For a claim with retrieved sentences s1, s2 (article order) and predicted label y:
`drop_i = p(y | claim, s1 s2) - p(y | claim, evidence without s_i)`.
The *key sentence* is the one with the larger drop (tie: the earlier sentence). Claims with a
single retrieved sentence have no occlusion and are excluded from the measures below (count
reported).

**Measure (plausibility)**: does the key sentence match the annotated evidence?
For each sentence, `r_i = token_recall(gold Evidence, s_i)` (`retrieval.token_recall`). A claim is
*informative* when |r1 - r2| >= 0.2 (smaller gaps are mostly shared function words); its
*gold-closer* sentence is the one with the larger r. Agreement = share of informative claims whose
key sentence is the gold-closer one. Interval: bootstrap over articles, 2,000 resamples, seed 42.
Reported next to it, as references and not as gates: chance (0.5) and the TF-IDF top-1 sentence
(the retriever's own first choice). The TF-IDF reference is lexically biased in its favour, because
gold-closer is also defined by word overlap.

**Decision A** (dev): occlusion is shown in every case, because it is a measurement of the model.
- If the lower end of the dev interval for (agreement - 0.5) is above 0, the demo labels the key
  sentence "the sentence the verdict relied on most" and states the dev agreement.
- Otherwise it only says "removing this sentence changes the verdict most", and the README and model
  card state that it does not match the annotated evidence better than chance.

Also reported (descriptive, no decision): how often removing the key sentence, or the other one,
flips the predicted label; agreement split by correct and wrong predictions (exploratory).

## B. Mismatch hints (rule-based, not the model)
Extracted from the claim and searched in the retrieved evidence, after `normalize_text`:
- **numbers**: tokens matching `\d+(?:[.,]\d+)*%?`, compared as strings;
- **names**: runs of two or more consecutive tokens that start with an upper-case letter, ignoring
  the claim's first token, compared as lower-cased substrings.
A claim is *flagged* for a type when at least one extracted item of that type is absent from the
evidence.

**Measure**: for each type, `share not Supported among flagged - share not Supported among
unflagged` on dev, with the article bootstrap above. Flagged count reported.

**Decision B** (dev, per type): the hint type is shown in the demo only if the lower end of its
dev interval is above 0 and at least 30 dev claims are flagged. The demo always calls it a hint
("not found in the evidence"), never a reason.

## Low-confidence warning
`m = max probability`. Grid t in {0.40, 0.45, ..., 0.90}. Chosen t: the largest t for which the dev
claims with m < t number at least 30 and have accuracy below 0.5. If no t qualifies, no warning is
shown. Reported: coverage and accuracy above and below t, on dev and then on test.

## Speed rule
Seconds per claim for verify + occlusion on the GitHub runner (2 CPU cores) are measured on dev.
If the mean exceeds 2.0 s, the demo computes occlusion only when the user presses "Explain";
otherwise it is shown with every verdict.

## Test (once, same run, after every dev decision is fixed)
For what the decisions show: agreement of the key sentence (with interval), the difference for each
shown hint type (with interval), and coverage and accuracy of the warning. Test numbers do not
change any decision.

## Output and environment
`results/m6_explanations.json` via the `eval` workflow (job `m6_explanations`, CPU, release assets
downloaded and checked against their manifest), with provenance, gate, all dev measures, decisions,
test measures and per-claim key-sentence indices. Report: `docs/reports/v1.1.0.md`.

## Ways this could mislead
- Occlusion at sentence level only says which of two sentences mattered, not which words.
- When retrieval missed the annotated evidence, the explanation points at a wrong sentence; the
  warning only partly covers this.
- The hint rules are simple patterns; they miss paraphrased numbers and lower-cased names.

## Amendment 1 (2026-12-16, before the run): clarifications from writing the code
- Speed rule: the time compared with 2.0 s is the mean of single-claim `Verifier.explain` calls on
  the first 50 dev claims, the way the demo runs; the batched time per claim is reported too.
- Hints: numbers are compared as written after `normalize_text`, so `1.500` in the claim and `1500`
  in the evidence count as a mismatch. Capitalised runs end at punctuation, so `Bộ Y tế` is read as
  `Bộ Y`. Both stay as specified above; they are measured, not tuned.
- If a hint type has no flagged or no unflagged dev claim, its difference is not computed and the
  type is not shown.
