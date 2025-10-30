import torch
import torch.nn as nn
from .model import TCRDecoderOnlyModel, MODEL_CONFIG

class Actor(TCRDecoderOnlyModel):
    """
    PPO Actor — directly inherits the TCRDecoderOnlyModel, used for sequence/logits generation.
    """
    def __init__(self, cfg: dict = MODEL_CONFIG):
        super().__init__(
            vocab_size=cfg["vocab_size"],
            d_model=cfg["d_model"],
            n_layers=cfg["n_layers"],
            max_len=cfg["max_len"],
            dropout=cfg["dropout"],
            d_ff=cfg["d_ff"],
        )
    # forward inherited from base

class Critic(nn.Module):
    """
    PPO Critic — uses TCRDecoderOnlyModel as feature extractor and a value head for regression.
    """
    def __init__(self, cfg: dict = MODEL_CONFIG):
        super().__init__()
        self.tcr = TCRDecoderOnlyModel(
            vocab_size=cfg["vocab_size"],
            d_model=cfg["d_model"],
            n_layers=cfg["n_layers"],
            max_len=cfg["max_len"],
            dropout=cfg["dropout"],
            d_ff=cfg["d_ff"],
        )
        self.value_head = nn.Sequential(
            nn.Linear(cfg["d_model"], cfg["d_model"]),
            nn.ReLU(),
            nn.Linear(cfg["d_model"], 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass to estimate value for each sample (reward prediction).
        Uses final hidden state from self.tcr, runs through value_head.
        """
        x = self.tcr.embedding(input_ids)
        x = self.tcr.pos_encoder(x)
        seq_len = x.size(1)
        device_ = x.device
        causal = self.tcr._generate_causal_mask(seq_len, device_)
        if attention_mask is not None:
            pad = attention_mask.unsqueeze(1).to(torch.bool)
            attn_mask = pad & causal
        else:
            attn_mask = causal.unsqueeze(0).expand(x.size(0), -1, -1)
        for layer in self.tcr.layers:
            x = layer(x, attn_mask=attn_mask)
        if attention_mask is not None:
            lengths = attention_mask.sum(dim=1)
            last_idx = torch.clamp(lengths - 1, min=0)
            batch_idx = torch.arange(x.size(0), device=x.device)
            last_hidden = x[batch_idx, last_idx, :]
        else:
            last_hidden = x[:, -1, :]
        value = self.value_head(last_hidden).squeeze(-1)
        return value
