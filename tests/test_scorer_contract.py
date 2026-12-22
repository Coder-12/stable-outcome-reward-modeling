"""Offline, deterministic integrity tests for the intended scalar ORM contract.

Does NOT load pretrained models or touch research data/checkpoints.
Run from repository root: python -m pytest -q tests/test_scorer_contract.py
"""
import types
from unittest.mock import patch

import pytest
import torch
from torch import nn

from src.models.orm_scorer import ORMScorer
from src.losses.pairwise_loss import pairwise_logistic_loss


class FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=1)
        self.dummy = nn.Parameter(torch.tensor(0.1))
        self.drop = nn.Dropout(0.5)

    def forward(self, input_ids, attention_mask):
        return types.SimpleNamespace(
            last_hidden_state=input_ids.float().unsqueeze(-1) + 0 * self.dummy
        )


@pytest.fixture
def scorer():
    with patch("src.models.orm_scorer.AutoModel.from_pretrained", return_value=FakeEncoder()):
        model = ORMScorer("offline-test")
    with torch.no_grad():
        model.score.weight.fill_(1.0)
        model.score.bias.zero_()
    return model.eval()


def test_left_padded_mixed_lengths(scorer):
    ids = torch.tensor([[0, 0, 10, 12, 14, 16],
                        [0, 0, 0, 0, 22, 24],
                        [0, 0, 0, 33, 35, 37]])
    scores = scorer(ids, ids.ne(0).long())
    assert scores.shape == (3,)
    torch.testing.assert_close(scores, torch.tensor([16., 24., 37.]))


def test_right_padded_mixed_lengths(scorer):
    ids = torch.tensor([[10, 12, 14, 16, 0, 0],
                        [22, 24, 0, 0, 0, 0],
                        [33, 35, 37, 0, 0, 0]])
    scores = scorer(ids, ids.ne(0).long())
    assert scores.shape == (3,)
    torch.testing.assert_close(scores, torch.tensor([16., 24., 37.]))


def test_batch_of_one(scorer):
    ids = torch.tensor([[0, 0, 0, 17, 19]])
    scores = scorer(ids, ids.ne(0).long())
    assert scores.shape == (1,)
    torch.testing.assert_close(scores, torch.tensor([19.]))


def test_full_length_and_one_valid_token(scorer):
    ids = torch.tensor([[1, 2, 3, 4, 5], [0, 0, 0, 0, 15]])
    torch.testing.assert_close(scorer(ids, ids.ne(0).long()),
                               torch.tensor([5., 15.]))


def test_mask_internal_gaps_uses_rightmost_valid(scorer):
    ids = torch.tensor([[1, 50, 7, 99], [8, 10, 12, 14]])
    mask = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]])
    torch.testing.assert_close(scorer(ids, mask), torch.tensor([7., 14.]))


def test_batch_composition_and_partition_invariance(scorer):
    ids = torch.tensor([[0, 0, 10, 12, 14, 16],
                        [0, 0, 0, 0, 22, 24],
                        [0, 0, 0, 33, 35, 37]])
    mask = ids.ne(0).long()
    single = torch.cat([scorer(ids[i:i+1], mask[i:i+1]) for i in range(3)])
    joint = scorer(ids, mask)
    torch.testing.assert_close(single, joint)


def test_invalid_shapes_rejected(scorer):
    with pytest.raises(ValueError, match="identical"):
        scorer(torch.ones(2, 3, dtype=torch.long), torch.ones(2, 2, dtype=torch.long))
    with pytest.raises(ValueError, match="identical"):
        scorer(torch.ones(3, dtype=torch.long), torch.ones(3, dtype=torch.long))


def test_empty_batch_rejected(scorer):
    with pytest.raises(ValueError, match="empty"):
        scorer(torch.empty(0, 5, dtype=torch.long), torch.empty(0, 5, dtype=torch.long))


def test_all_padding_row_rejected(scorer):
    ids = torch.tensor([[0, 0, 0], [1, 2, 3]])
    with pytest.raises(ValueError, match="non-padding"):
        scorer(ids, ids.ne(0).long())


def test_nonbinary_mask_rejected(scorer):
    with pytest.raises(ValueError, match="binary"):
        scorer(torch.tensor([[1, 2]]), torch.tensor([[1, 2]]))


def test_loss_rejects_matrix_broadcast(scorer):
    with pytest.raises(ValueError, match="one-dimensional"):
        pairwise_logistic_loss(torch.ones(3, 3), torch.zeros(3, 3))


def test_loss_rejects_mismatch_empty_and_scalar(scorer):
    for pos, neg in [(torch.ones(2), torch.ones(3)),
                     (torch.empty(0), torch.empty(0)),
                     (torch.ones(()), torch.zeros(()))]:
        with pytest.raises(ValueError, match="one-dimensional"):
            pairwise_logistic_loss(pos, neg)


def test_loss_large_margins_stays_finite():
    pos = torch.tensor([1000., -1000.], requires_grad=True)
    loss = pairwise_logistic_loss(pos, torch.zeros_like(pos))
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(pos.grad).all()


def test_backward_head_only_when_encoder_frozen(scorer):
    for p in scorer.encoder.parameters():
        p.requires_grad_(False)
    ids = torch.tensor([[0, 0, 3, 5], [0, 0, 2, 7]])
    mask = ids.ne(0).long()
    pos = scorer(ids, mask)
    neg = scorer(torch.tensor([[0, 0, 3, 4], [0, 0, 2, 3]]), mask)
    loss = pairwise_logistic_loss(pos, neg)
    loss.backward()
    assert torch.isfinite(loss)
    assert scorer.score.weight.grad is not None
    assert torch.isfinite(scorer.score.weight.grad).all()
    assert scorer.encoder.dummy.grad is None


def test_freeze_parameters_does_not_implicitly_disable_dropout(scorer):
    for p in scorer.encoder.parameters():
        p.requires_grad_(False)
    scorer.train()
    assert scorer.encoder.training
    scorer.encoder.eval()
    assert not scorer.encoder.training
    assert scorer.score.training


def test_head_state_dict_shape_compatibility(scorer):
    with patch("src.models.orm_scorer.AutoModel.from_pretrained", return_value=FakeEncoder()):
        other = ORMScorer("offline-test")
    assert {k: v.shape for k, v in scorer.state_dict().items()} == {
        k: v.shape for k, v in other.state_dict().items()
    }
    other.load_state_dict(scorer.state_dict(), strict=True)


def test_aligned_margin_count_and_accuracy(scorer):
    positive = torch.tensor([[0, 0, 3, 5], [0, 0, 2, 7], [0, 1, 3, 4]])
    negative = torch.tensor([[0, 0, 3, 4], [0, 0, 2, 3], [0, 1, 3, 8]])
    pos = scorer(positive, positive.ne(0).long())
    neg = scorer(negative, negative.ne(0).long())
    diff = pos - neg
    assert diff.shape == (3,)
    assert (diff > 0).sum().item() == 2
    assert (diff > 0).float().mean().item() == pytest.approx(2 / 3)


def test_tiny_real_opt_architecture_offline():
    from transformers import OPTConfig, OPTModel
    cfg = OPTConfig(vocab_size=128, hidden_size=32, word_embed_proj_dim=32,
                    num_hidden_layers=1, num_attention_heads=4, ffn_dim=64,
                    max_position_embeddings=64, pad_token_id=1, bos_token_id=2,
                    eos_token_id=2, dropout=0.0, attention_dropout=0.0)
    encoder = OPTModel(cfg).eval()
    with patch("src.models.orm_scorer.AutoModel.from_pretrained", return_value=encoder):
        model = ORMScorer("tiny-random-opt").eval()
    ids = torch.tensor([[1, 1, 7, 8, 9, 10],
                        [1, 1, 1, 11, 12, 13]])
    mask = ids.ne(1).long()
    with torch.no_grad():
        scores = model(ids, mask)
    assert scores.shape == (2,)
    assert torch.isfinite(scores).all()


def test_real_tokenizer_dataloader_evaluator_and_backward(tmp_path):
    """Tiny, random OPT: exercise real tokenizer, repo dataloader and evaluator.

    Data is synthetic and created under pytest temp; does not read published test.
    Batch size 2 with 3 pairs forces final B=1.
    """
    import json

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, OPTConfig, OPTModel
    from torch.utils.data import DataLoader
    from src.data.dataloader_pairwise_orm import PairwiseORMDataset
    from src.eval.eval_pairwise_orm import compute_all_margins, compute_metrics_from_margins

    vocabulary = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2,
                  "one": 3, "two": 4, "three": 5, "four": 6, "five": 7, "six": 8}
    tokenizer_object = Tokenizer(WordLevel(vocab=vocabulary, unk_token="[UNK]"))
    tokenizer_object.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_object, unk_token="[UNK]",
        pad_token="[PAD]", eos_token="[EOS]"
    )
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    rows = [
        {"chosen": "one two three", "rejected": "one two"},
        {"chosen": "four five", "rejected": "one"},
        {"chosen": "six", "rejected": "two three four five"},
    ]
    path = tmp_path / "synthetic_pairs.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))
    ds = PairwiseORMDataset(path, tokenizer, max_length=12)
    assert len(ds) == 3
    assert ds[0]["chosen_attention_mask"].tolist()[-3:] == [1, 1, 1]

    cfg = OPTConfig(vocab_size=32, hidden_size=32, word_embed_proj_dim=32,
                    num_hidden_layers=1, num_attention_heads=4, ffn_dim=64,
                    max_position_embeddings=64, pad_token_id=1,
                    bos_token_id=2, eos_token_id=2,
                    dropout=0.0, attention_dropout=0.0)
    encoder = OPTModel(cfg)
    with patch("src.models.orm_scorer.AutoModel.from_pretrained", return_value=encoder):
        model = ORMScorer("tiny-random-opt").eval()

    # Same rows, different batching: B=2 plus residual B=1 versus all B=3.
    loader2 = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
    loader3 = DataLoader(ds, batch_size=3, shuffle=False, num_workers=0)
    margins2 = compute_all_margins(model, loader2, "cpu")
    margins3 = compute_all_margins(model, loader3, "cpu")
    assert margins2.shape == margins3.shape == (3,)
    torch.testing.assert_close(margins2, margins3, atol=1e-5, rtol=1e-5)
    metrics = compute_metrics_from_margins(margins2)
    assert metrics["num_pairs"] == 3
    assert metrics["pairwise_acc"] == pytest.approx(
        int((margins2 > 0).sum().item()) / 3
    )

    # Use real encoder/head graph for finite gradients and aligned scalar loss.
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    model.train()
    model.encoder.eval()
    batch = next(iter(loader2))
    pos = model(batch["chosen_input_ids"], batch["chosen_attention_mask"])
    neg = model(batch["rejected_input_ids"], batch["rejected_attention_mask"])
    assert pos.shape == neg.shape == (2,)
    loss = pairwise_logistic_loss(pos, neg)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.score.weight.grad is not None
    assert torch.isfinite(model.score.weight.grad).all()
    assert all(p.grad is None for p in model.encoder.parameters())
