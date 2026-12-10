# ADR-0002: Solo workflow

Date: 2026-12-11. Status: Accepted.

## Decision
- Milestone -> issue with done criteria -> branch `issue-<n>-<topic>` -> pull request -> squash merge.
- Experiment protocols are merged into `main` before the run; git history is the evidence.
- GPU jobs run on Kaggle through GitHub Actions (`kaggle/<job>` branches); `kaggle-collect` commits
  results that finish late.
- Releases are created by the `release` workflow from a `chore(release): vX.Y.Z` commit.

## Consequences
There is no second human reviewer, so each protocol or decision gets a written adversarial review
in its pull request.
