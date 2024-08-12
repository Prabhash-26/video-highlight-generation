"""
BERT Query Encoder
Author: Prabhash S

Encodes natural language queries into 768-dim embeddings
using BERT CLS token representation.
"""

import torch
from transformers import BertModel, BertTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class BERTQueryEncoder:
    def __init__(self, model_name="bert-base-uncased", max_len=64):
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model     = BertModel.from_pretrained(model_name).to(DEVICE)
        self.model.eval()
        self.max_len   = max_len
        print(f"BERTQueryEncoder: {model_name} | Device: {DEVICE}")

    def encode(self, query: str) -> torch.Tensor:
        enc = self.tokenizer(query, return_tensors="pt", truncation=True,
                             max_length=self.max_len, padding="max_length")
        with torch.no_grad():
            out = self.model(input_ids=enc["input_ids"].to(DEVICE),
                             attention_mask=enc["attention_mask"].to(DEVICE))
        return out.last_hidden_state[:, 0, :].squeeze()

    def encode_batch(self, queries: list) -> torch.Tensor:
        enc = self.tokenizer(queries, return_tensors="pt", truncation=True,
                             max_length=self.max_len, padding=True)
        with torch.no_grad():
            out = self.model(input_ids=enc["input_ids"].to(DEVICE),
                             attention_mask=enc["attention_mask"].to(DEVICE))
        return out.last_hidden_state[:, 0, :]


if __name__ == "__main__":
    encoder = BERTQueryEncoder()
    queries = ["player scores a goal",
               "goalkeeper saves penalty",
               "yellow card foul tackle"]
    for q in queries:
        emb = encoder.encode(q)
        print(f"'{q}' → shape: {emb.shape} | norm: {emb.norm().item():.4f}")
