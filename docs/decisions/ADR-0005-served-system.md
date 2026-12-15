# ADR-0005: Serve E2 (claim + retrieved sentences)

Date: 2026-12-15. Status: Accepted (applies the M4 decision rule fixed before the run).

## Context
M4 (`results/m4_evidence.json`, report v0.4.0) found both evidence models useful: their test
intervals are above 0 against B1 and B3e. E1 needs gold evidence written by annotators, which a
deployed system does not have. E2 retrieves two sentences from the article itself.

## Decision
M5 serves E2: XLM-R base fine-tuned on (claim, top-2 TF-IDF sentences of the article). The input is
a claim and an article; the output is one of Supported, Refuted, Not Enough Information, with the
retrieved sentences shown as the evidence used.

## Consequences
- The demo needs the article text; it does not judge a claim on its own.
- The checkpoint (about 1 GB) is not committed; it is published as a release asset or on the
  Hugging Face Hub in M5.
- Errors concentrate between Supported and Refuted, and in NEI when retrieval misses the key
  sentence; the model card must say so.
