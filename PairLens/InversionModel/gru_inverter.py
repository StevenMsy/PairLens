"""Single-layer GRU for same-position token reconstruction."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class GRUInverter(nn.Module):
    def __init__(self, vocab_size, input_dim, hidden_size=4096, dropout=0.1):
        super().__init__()
        self.target_n_embed = input_dim
        self.gru_hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.gru = nn.GRU(input_dim, hidden_size, batch_first=True)
        self.mlp = nn.Linear(hidden_size, vocab_size)
        self.dropout_rt = dropout

    def encode(self, hidden):
        output, _ = self.gru(hidden)
        return F.dropout(output, self.dropout_rt, self.training)

    def forward(self, hidden):
        return self.mlp(self.encode(hidden))

    def chunk_loss(self, hidden, labels):
        return F.cross_entropy(self.mlp(hidden), labels, reduction="sum")

    def token_loss(self, hidden, ids, mask, chunk_size, return_predictions=False):
        valid = mask.bool()
        rows = self.encode(hidden)[valid]
        targets = ids[valid]
        loss_sum = rows.new_zeros(())
        predictions = []
        for values, labels in zip(rows.split(chunk_size), targets.split(chunk_size)):
            if return_predictions:
                logits = self.mlp(values)
                loss_sum = loss_sum + F.cross_entropy(logits, labels, reduction="sum")
                predictions.append(logits.argmax(-1))
            else:
                loss_sum = loss_sum + checkpoint(self.chunk_loss, values, labels,
                                                  use_reentrant=False, preserve_rng_state=False)
        prediction_ids = None
        if return_predictions:
            prediction_ids = torch.zeros_like(ids)
            prediction_ids[valid] = torch.cat(predictions)
        return loss_sum / targets.numel(), prediction_ids
