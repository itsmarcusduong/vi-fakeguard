# Model card: vi-fakeguard E2

Vietnamese claim verification. Given a claim and a news article, E2 reads the claim together with
the two article sentences most similar to it and answers **Supported**, **Refuted** or **Not Enough
Information**, showing the sentences it read.

## Files
GitHub pre-release [`e2-model-v1`](https://github.com/itsmarcusduong/vi-fakeguard/releases/tag/e2-model-v1),
checked by `manifest.json` (SHA-256 of every file); `vi_fakeguard.predict.download_model` verifies
them on download.

| File | Bytes | SHA-256 (first 16) |
|---|---|---|
| config.json | 950 | `038350f2dee94ea9` |
| model.safetensors | 1,112,208,084 | `cb1a3e589c6b1fc5` |
| retriever.json | 7,268,062 | `470a67cbb0ed53aa` |
| tokenizer.json | 17,098,337 | `88a370f44aba55ab` |
| tokenizer_config.json | 343 | `5d84c938d902dbd6` |

## Intended use
- Checking whether a claim is supported, contradicted or not covered by a given Vietnamese article,
  for example to help a reader find the sentences that matter.
- Teaching and research on claim verification and on how much of a dataset's label is in the claim
  wording alone.

## Not intended for
- Deciding whether news is true: the model only compares a claim with the article it is given, and
  trusts that article.
- Automatic moderation or any decision about people without human review.
- Text that is not Vietnamese news-style prose; long articles where the key fact is spread over
  more than two sentences.

## Model
- Base: `FacebookAI/xlm-roberta-base` (MIT), fine-tuned for 15 epochs (epoch chosen on dev),
  learning rate 2e-5, batch 32, max length 256, seed 42 (ADR-0005; M4 protocol).
- Retriever: TF-IDF over word 1-2-grams fitted on the training articles; top 2 sentences in article
  order.

## Data
ViFactCheck (`tranthaihoa/vifactcheck`, revision `2df6236`, card licence MIT), split again so that
no article is in more than one split (ADR-0003): 742 / 113 / 186 articles for train / dev / test.
The published split shares 99% of test rows' articles with train, so numbers here are not
comparable with the dataset paper.

## Evaluation (test, 1,448 claims from 186 articles)
| System | Test macro-F1 | Test F1 Supported / Refuted / NEI |
|---|---|---|
| B1 TF-IDF, claim | 0.456 | 0.464 / 0.411 / 0.491 |
| B3e XLM-R, claim (M3.1) | 0.516 | 0.530 / 0.490 / 0.528 |
| E2 XLM-R, claim + retrieved sentences | 0.693 | 0.706 / 0.669 / 0.705 |
| E1 XLM-R, claim + gold evidence | 0.818 | 0.840 / 0.761 / 0.852 |

E2 is the system served; E1 (gold evidence written by annotators) is an upper reference, and the
claim-only systems show how much the wording alone gives away. Intervals and all runs:
[v0.4.0 report](reports/v0.4.0.md).

## The published files are the evaluated model
| Check | Result |
|---|---|
| Re-trained E2 seed 42 gives the M4 dev predictions | True |
| Saved files reloaded on GPU give the same predictions | True |
| Rebuilt retriever selects the same sentences | True |
| CPU path on Kaggle: agreement / macro-F1 difference | 1.0000 / 0.0000 |
| Published files on a clean GitHub runner: agreement / macro-F1 difference | 1.0000 / 0.0000 |
| CPU time per claim on that runner (seconds) | 0.320 |
| Streamlit app starts and answers its health check | True |

## Limits and risks
- Supported and Refuted are the most confused pair: refuted claims are small edits (numbers,
  antonyms, negation) of supported ones.
- When retrieval misses the key sentence, the model tends to answer Not Enough Information.
- Claims alone predict the label well above chance (claim-only XLM-R 0.516 macro-F1): wording
  cues can drive a prediction even when the evidence does not.
- Trained on news from a limited set of outlets and topics; behaviour on other domains is not
  measured.
- Three seeds were measured in M4; this file is one of them (the median on dev).

## Licence
Code and weights: MIT. Base model: MIT (`FacebookAI/xlm-roberta-base` card). Data: ViFactCheck card
states MIT; the articles belong to their publishers.
