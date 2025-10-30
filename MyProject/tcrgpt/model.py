import math
import torch
import torch.nn as nn

# Model hyperparameters (global constants)
MODEL_CONFIG = {
    "vocab_size": 23,  # Including PAD(0), START(1), END(22)
    "d_model": 32,
    "n_layers": 6,
    "max_len": 30,
    "dropout": 0.3,
    "d_ff": 512,
}

class PositionalEncoding(nn.Module):
    """
    Implements positional encoding for sequence modeling.
    """
    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)

class MultiHeadAttention(nn.Module):
    """
    Implements a single-head self-attention. Can be expanded to multi-head.
    """
    def __init__(self, d_model: int = 32, dropout: float = 0.1):
        super().__init__()
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=True)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        Q = self.w_q(x)
        K = self.w_k(x)
        V = self.w_v(x)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(Q.size(-1))
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, V)
        out = self.w_o(context)
        return out

class TCRDecoderLayer(nn.Module):
    """
    Decoder layer for a Transformer-style auto-regressive sequence model.
    """
    def __init__(self, d_model: int = 32, d_ff: int = 512, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model=d_model, dropout=dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=True),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(d_ff, d_model, bias=True),
            nn.Dropout(p=dropout),
        )
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5, elementwise_affine=True)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-5, elementwise_affine=True)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        attn_out = self.self_attn(x, attn_mask)
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x

class TCRDecoderOnlyModel(nn.Module):
    """
    Decoder-only transformer model for TCR sequence generation/classification.
    """
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, max_len: int, dropout: float, d_ff: int = 512):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=max_len, dropout=dropout)
        self.layers = nn.ModuleList([TCRDecoderLayer(d_model=d_model, d_ff=d_ff, dropout=dropout) for _ in range(n_layers)])
        self.fc_out = nn.Linear(d_model, vocab_size, bias=True)
        self.log_softmax = nn.LogSoftmax(dim=-1)

    @staticmethod
    def _generate_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool))
        return mask

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None):
        x = self.embedding(input_ids)
        x = self.pos_encoder(x)
        seq_len = x.size(1)
        device = x.device
        causal = self._generate_causal_mask(seq_len, device)
        if attention_mask is not None:
            pad = attention_mask.unsqueeze(1).to(torch.bool)
            attn_mask = pad & causal
        else:
            attn_mask = causal.unsqueeze(0).expand(x.size(0), -1, -1)
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask)
        logits = self.fc_out(x)
        log_probs = self.log_softmax(logits)
        return log_probs

def build_model() -> TCRDecoderOnlyModel:
    """
    Build a model instance using the fixed global MODEL_CONFIG.
    Returns:
        TCRDecoderOnlyModel: The constructed neural network model instance.
    """
    cfg = MODEL_CONFIG
    model = TCRDecoderOnlyModel(
        vocab_size=cfg["vocab_size"],
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        max_len=cfg["max_len"],
        dropout=cfg["dropout"],
        d_ff=cfg["d_ff"],
    )
    return model

__all__ = [
    "MODEL_CONFIG",
    "PositionalEncoding",
    "MultiHeadAttention",
    "TCRDecoderLayer",
    "TCRDecoderOnlyModel",
    "build_model",
]
