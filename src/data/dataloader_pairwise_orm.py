import json
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

class PairwiseORMDataset(Dataset):
    def __init__(self, path, tokenizer, max_length=512):
        self.data = []
        with open(path) as f:
            for line in f:
                self.data.append(json.loads(line))

        self.tokenizer = tokenizer
        self.max_length = max_length

    def encode(self, text):
        return self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ex = self.data[idx]

        c = self.encode(ex["chosen"])
        r = self.encode(ex["rejected"])

        return {
            "chosen_input_ids": c["input_ids"].squeeze(0),
            "chosen_attention_mask": c["attention_mask"].squeeze(0),
            "rejected_input_ids": r["input_ids"].squeeze(0),
            "rejected_attention_mask": r["attention_mask"].squeeze(0),
        }