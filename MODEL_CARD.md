---
language: en
license: other
license_name: opt-175b
license_link: https://huggingface.co/facebook/opt-1.3b/blob/main/LICENSE.md
base_model: facebook/opt-1.3b
tags:
- reward-model
- preference-learning
- negative-result
---

# Pairwise Outcome Reward Model (historical, results withdrawn)

> **Correction, December 2026: the reported 96.3% pairwise accuracy is withdrawn.**
> A later audit found scorer defects, a flawed data split and label shortcuts. The figure, its confidence interval and the robustness results reported with it are not valid. No replacement accuracy is claimed.

This is an uncertified historical checkpoint. It has not been shown that the released weights were trained correctly, and fixing the code does not change that. The file `orm_eval_results.json`, if present, records the withdrawn results.

## What the audit found

| Finding | Detail |
|---|---|
| **Scorer defects** | The original scorer returned batch-dependent B×B outputs instead of one score per trace, and picked the wrong token position for left-padded inputs. |
| **Reserved questions used in training** | Training positives include solutions to 88 of the 99 source questions reserved for the original test split, and to 86 validation questions. The original test pair file was not opened, so direct overlap with it is not measured. |
| **Labels are not verified correctness** | Every generated solution became a positive, whether or not it was correct. |
| **Negatives are not answers to the same question** | 38,816 of 41,656 training negatives come from fixed templates that do not depend on the question. 41,626 training pairs compare different questions. |
| **Explicit error marker** | All 2,840 training and 77 validation GPT-generated negative rows contain `INTENTIONAL_ARITH_ERROR`. |
| **A word list solves the task** | Preferring the trace with fewer of six cue words (`error`, `incorrect`, `mistake`, `wrong`, `intentionally`, `unrelated`) gets all 41,656 training and all 1,144 validation pairs right, with no model and no math. The test file was not examined. |

A high score on this data therefore cannot show that a model checks mathematical correctness.

## Do not use it for

- Judging mathematical correctness or reasoning steps.
- Best-of-N selection, reranking or reinforcement learning rewards.
- Probabilities of correctness, or any production or safety-critical use.

## Design

A frozen `facebook/opt-1.3b` backbone and a trainable linear reward head, trained with a pairwise logistic loss.

## License

The checkpoint is derived from OPT-1.3B, which is licensed for non-commercial research.

OPT-175B is licensed under the OPT-175B license, Copyright (c) Meta Platforms, Inc. All Rights Reserved.

## Code and audit summary

https://github.com/Coder-12/stable-outcome-reward-modeling

Aklesh Mishra
