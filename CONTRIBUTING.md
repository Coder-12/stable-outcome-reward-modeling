# Contributing

This research direction is closed (see the [README](README.md)). The repository is kept as an audited record, so new features and research extensions are not planned.

Bug reports and corrections are welcome. Open an issue with the steps to reproduce, the expected and actual behavior, and your Python, PyTorch and OS versions.

## Check a change

```bash
python -m pip install -r requirements.txt
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" python -m pytest -q tests
```

Do not add datasets, model weights or checkpoints to a pull request.

## Contact

akleshmishra7@gmail.com or [@iminevitable10](https://x.com/iminevitable10)
