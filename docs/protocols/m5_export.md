# Protocol M5 export: re-train E2 and publish it

Merged before the run (issue #23). Amendments are appended with a date. No new evaluation: this
protocol only makes sure the published files are the model that M4 measured.

## What is exported
E2 (ADR-0005) with seed 42, its representative (median-dev) seed in M4: XLM-R base fine-tuned on
(claim, 2 retrieved article sentences), configuration exactly as in M4 (`PAIR_CFG`).

## Gates (all must pass; nothing is published otherwise)
1. **Re-train**: the re-trained model gives exactly the dev predictions stored for E2 seed 42 in
   `results/m4_evidence.json`.
2. **Reload**: the saved files, reloaded on GPU, give exactly the same dev predictions.
3. **Retrieval**: the retriever rebuilt from `retriever.json` selects exactly the dev evidence that
   M4 used.
4. **CPU path**: the demo's code path (`Verifier`, CPU, full precision, no mixed precision) agrees
   with the stored dev predictions on at least 99% of claims, and its dev macro-F1 differs by at
   most 0.005. Mixed precision on GPU versus full precision on CPU can flip a few near-ties.

Test predictions are not recomputed or rescored.

## Publishing
`results/m5_export.json` (gates, file checksums, code commit) is committed by the `kaggle`
workflow. The `publish-model` workflow then downloads the kernel output, checks every file against
that results file, and uploads the files to a GitHub pre-release (`e2-model-v1`) targeting the code
commit that produced them. The checkpoint is never committed to the repository.

## Licences
Base model `FacebookAI/xlm-roberta-base`: MIT (model card). Data: ViFactCheck card states MIT. The
fine-tuned weights are released under MIT with that attribution in the model card.
