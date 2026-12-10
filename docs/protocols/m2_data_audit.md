# Protocol M2: data audit of ViFactCheck

Merged before the first run (issue #4). Amendments are appended with a date.

## Question
Can the published train/dev/test splits be used as they are, or do claims from the same article,
or the same statements, appear in more than one split?

## Data
`tranthaihoa/vifactcheck` from Hugging Face. The first run resolves the `main` branch to a commit and
records it in `results/m2_audit.json`. The results pull request pins that commit in
`scripts/run_audit.py` and in `docs/EVALUATION.md`; later milestones use the pinned commit only.

## Checks (all splits; no model is trained)
1. Rows and label counts per split; rows without a URL.
2. Article key: normalized URL (host lowercased, `www.`, scheme, query, fragment, trailing slash
   removed); the hash of the normalized context when the URL is missing. Also, separately, the hash
   of the normalized context alone, to catch one article stored under several URLs.
3. Articles per split, claims per article, and articles shared between each pair of splits, by
   both keys.
4. Exact duplicate statements (after normalization) within and between splits.
5. Near-duplicate statements: for each dev and test statement, the highest cosine similarity to any
   train statement (TF-IDF over character 3-5-grams); rows at or above 0.80, 0.90 and 0.95.
6. Share of rows whose evidence is a substring of its context (sanity check of the gold evidence).
7. Train only: per label, mean statement length and share of statements with a negation word
   (`không`, `chưa`, `chẳng`, `chả`). Dev and test are not used for this check, so it cannot shape
   later model choices on them.

The results file holds counts and row identifiers, never dataset text.

## Decision rule
- If no article is shared between splits by either key: keep the published splits (ADR records it).
- If any article is shared: an ADR defines an article-disjoint version before any model is trained.
  Test is never modified. Rows whose article also appears in an earlier split of the order
  test, dev, train are removed from the later split (dev rows shared with test, train rows shared
  with dev or test).
- If that removes more than 20% of train or of dev, stop and decide with the repository owner
  instead of applying the rule.
- Exact or near-duplicate statements across splits from *different* articles are reported, not
  removed, unless they exceed 1% of test; then the ADR decides.

## Invalid run
Missing columns (`Statement`, `Context`, `Evidence`, `labels`, `Url`), split names other than
train/dev(validation)/test, or a revision that cannot be resolved: the script stops; nothing is
reported.

## Known limits
- A URL key misses the same article republished under different URLs with edited text.
- Near-duplicate similarity is lexical; paraphrases with different wording are not found.
- The negation list is short and fixed in advance; it is a descriptive cue, not a classifier.

## Amendment 1 (2026-12-11, after the first run)
The first run (48642653673) triggered the stop rule: the article-disjoint fix would remove 85% of
train and 74% of dev. The repository owner chose to pool the splits and split again by article
(ADR-0003). The second run repeats every check above at the pinned revision; its audit numbers must
equal the first run's, otherwise the run is invalid. It then writes the new split to
`results/m2_split.json` and repeats checks 3-5 on it. The check-5 rule (report; ADR if more than 1%
of test) applies to the new split.
