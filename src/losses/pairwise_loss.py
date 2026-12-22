import torch
import torch.nn.functional as F

def pairwise_logistic_loss(s_pos, s_neg):
    """Mean Bradley--Terry logistic loss over exactly B aligned (chosen, rejected) pairs."""
    if s_pos.ndim != 1 or s_neg.ndim != 1 or s_pos.shape != s_neg.shape or s_pos.numel() == 0:
        raise ValueError("Expected nonempty, matching one-dimensional score tensors (B,)")
    return -F.logsigmoid(s_pos - s_neg).mean()