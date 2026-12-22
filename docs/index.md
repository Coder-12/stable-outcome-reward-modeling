# Stable-ORM: Outcome Reward Modeling for Mathematical Reasoning

A study of whether pairwise (Bradley-Terry) preference learning can rank math solutions by outcome quality, and of why its first headline result did not hold.

> **Correction, December 2026: the reported 96.3% pairwise accuracy is withdrawn.**
> A later audit found scorer defects, a flawed data split and label shortcuts. The figure, its confidence interval and the robustness results reported with it are not valid. No replacement accuracy is claimed.

**Report:** [High Accuracy Without Verification](https://github.com/Coder-12/stable-outcome-reward-modeling/blob/main/paper/High_Accuracy_Without_Verification.pdf) (December 2026, not peer reviewed) covers the audit and a small exploratory re-test. The re-test data is not public, so those numbers cannot be reproduced from this repository. [LaTeX sources](https://github.com/Coder-12/stable-outcome-reward-modeling/tree/main/paper/report_source).

## Summary

- **Built:** a scalar reward head on a frozen OPT-1.3B backbone and 41,656 preference pairs from GSM8K-based traces.
- **Originally reported:** 96.3% pairwise accuracy. **Withdrawn.**
- **Audited:** found two scorer defects and data shortcuts that solve the training and validation pairs without any model.
- **Fixed:** the scorer and loss, with 19 offline contract tests.
- **Hardened:** model loading, checkpoints, training-update accounting and evaluation evidence, bringing the offline suite to 411 tests.
- **Decided:** follow-up exploratory work did not justify scaling this approach, so the direction is closed. This does not show that reward models cannot work.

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

## What is in this repository

| Path | Content |
|---|---|
| `src/models/orm_scorer.py` | Corrected scorer: exactly one score per input, padding-aware pooling |
| `src/losses/pairwise_loss.py` | Loss that rejects misaligned score shapes |
| `tests/test_scorer_contract.py` | Contract tests for the scorer, loss and integration |
| `src/utils/artifact_loader.py`, `revision_pin.py` | Local fixture artifact checks and immutable model revision checks |
| `src/utils/checkpoint.py`, `training_utils.py` | Head-only checkpoint contracts, optimizer-update accounting and resume |
| `src/eval/` | Per-pair evidence and verification, with real scoring disabled |
| `src/training/` | Trainer with update accounting and resume. It cannot run on the real model while loading is disabled. |
| `tools/` | Historical data-preparation and audit scripts. Not maintained. Some need local data or a module that is not included. |

Run the offline tests in a clean environment:

```bash
python -m pip install -r requirements.txt
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" python -m pytest -q tests
```

The fixes do not validate the released checkpoint or the old evaluation. Data and checkpoints are not included here.

The tests use synthetic inputs and small local fixtures. Real OPT loading is deliberately disabled, and the new loader does not accept the historical full-state checkpoint. Training stops after eight consecutive skipped optimizer updates by default. The test suite, including atomic no-replace publishing, passes on CPU on macOS (Python 3.14) and Linux x86_64 (Python 3.13).

## Historical artifacts

- [Model card](https://github.com/Coder-12/stable-outcome-reward-modeling/blob/main/MODEL_CARD.md): describes the historical checkpoint, which is no longer public.
- [Dataset card](https://huggingface.co/datasets/LossFunctionLover/orm-pairwise-preference-pairs)
- [Paper preprint](https://github.com/Coder-12/stable-outcome-reward-modeling/blob/main/paper/Stable_Outcome_Reward_Modeling_Pairwise_ORM.pdf): reports the withdrawn results. Read the [correction](https://github.com/Coder-12/stable-outcome-reward-modeling/blob/main/paper/CORRECTION.md) first and do not cite it.

## Lessons

1. Assert that the scorer returns exactly one value per input.
2. Compare correct and incorrect answers to the same question.
3. Derive labels from a checker, not from how an example was generated.
4. Split by source question before building pairs.
5. Run word-list, length and TF-IDF baselines before reporting a model score.

## License

Source code: [MIT](https://github.com/Coder-12/stable-outcome-reward-modeling/blob/main/LICENSE). Model weights, data and third-party material carry their own terms.

## Author

Aklesh Mishra, Independent Researcher
