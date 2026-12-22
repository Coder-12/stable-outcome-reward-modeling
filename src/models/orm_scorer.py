import torch
import torch.nn as nn
from src.utils.artifact_loader import AutoModel
from src.utils.revision_pin import hf_kwargs

class ORMScorer(nn.Module):
    def __init__(self, base_model_name, *, revision=None):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model_name, **hf_kwargs(base_model_name, revision))
        self.score = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("Expected input_ids and attention_mask with identical (B, T) shapes")
        if input_ids.numel() == 0:
            raise ValueError("Cannot score an empty batch or zero-length sequence")
        if input_ids.device != attention_mask.device:
            raise ValueError("input_ids and attention_mask must be on the same device")
        if not torch.all((attention_mask == 0) | (attention_mask == 1)):
            raise ValueError("attention_mask must be binary")

        valid = attention_mask.to(dtype=torch.bool)
        if not torch.all(valid.any(dim=1)):
            raise ValueError("Every sequence must have at least one non-padding token")

        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        if hidden.ndim != 3 or hidden.shape[:2] != input_ids.shape:
            raise RuntimeError("Encoder must return last_hidden_state of shape (B, T, H)")

        positions = torch.arange(input_ids.size(1), device=valid.device)
        last_idx = positions.unsqueeze(0).expand_as(valid).masked_fill(~valid, -1).max(dim=1).values
        batch_idx = torch.arange(input_ids.size(0), device=hidden.device)
        final_hidden = hidden[batch_idx, last_idx]
        scores = self.score(final_hidden).squeeze(-1)
        if scores.shape != (input_ids.size(0),):
            raise RuntimeError("Scorer must produce exactly one scalar per input trace")
        return scores