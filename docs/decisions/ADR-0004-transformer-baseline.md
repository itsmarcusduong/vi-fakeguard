# ADR-0004: XLM-R base instead of PhoBERT for the M3 transformer

Date: 2026-12-11. Status: Accepted (before any model run).

## Context
PLAN.md named PhoBERT for the claim-only transformer. Its model card (`vinai/phobert-base-v2`,
checked 2026-12-11) states AGPL-3.0 and requires input word-segmented with VnCoreNLP's RDRSegmenter
to match pre-training.

## Decision
M3 uses `FacebookAI/xlm-roberta-base` (MIT, no external segmenter). PhoBERT may enter M4 as its own
one-factor comparison, with the licence noted.

## Consequences
- No Java dependency in the GPU job; fine-tuned weights can be released under MIT terms.
- XLM-R is not Vietnamese-specific and may score lower than PhoBERT; M3 does not answer that.
