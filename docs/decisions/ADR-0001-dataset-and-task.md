# ADR-0001: Claim verification on ViFactCheck, text only

Date: 2026-12-11. Status: Accepted.

## Context
The goal is a Vietnamese misinformation project whose numbers can be defended. It needs labels given
by annotators, a public download, and a licence that can be stated.

## Decision
Use ViFactCheck and frame the task as claim verification. No data, code or numbers from earlier
course projects are reused.

## Alternatives
- **ReINTEL (VLSP 2020)**: social posts labelled reliable/unreliable, partly with images. Rejected
  because access requires a signed request to the organisers.
- **Crawling and labelling by source website**: rejected, a label derived from the source lets a
  model learn the website instead of the content.

## Consequences
- No image input and no open-world "is this news fake" claim.
- Several claims share an article, so splits and intervals must respect articles.
