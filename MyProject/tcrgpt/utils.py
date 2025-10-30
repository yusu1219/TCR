import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .model import MODEL_CONFIG, build_model
from .data import AA2IDX, IDX2AA

# Global training config
TRAINING_CONFIG = {
    "max_length": MODEL_CONFIG["max_len"],
    "batch_size": 512,
    "num_workers": 2,
    "lr": 0.01,
    "epochs": 3,
    "val_ratio": 0.02,
}

def create_optimizer_and_scheduler(model: nn.Module, steps_per_epoch: int, epochs: int, base_lr: float):
    """
    Create optimizer and learning rate scheduler for training.
    Returns optimizer, scheduler, total_steps, warmup_steps.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.05 * total_steps))
    def _lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    return optimizer, scheduler, total_steps, warmup_steps

def generate(
    model: nn.Module,
    input_seq: str,
    temperature: float = 1.0,
    top_k: int = None,
    top_p: float = None,
    max_length: int = MODEL_CONFIG["max_len"],
    return_probs=False,
    is_train=False
):
    """
    Sequence generation with sampling.
    Args:
        model: pre-initialized model for generation
        input_seq: prefix string
        temperature, top_k, top_p: sampling params
        max_length: total sequence length
        return_probs: if True, returns tokens and log_probs
        is_train: model.eval() unless True
    """
    if is_train:
        model.train()
    else:
        model.eval()
    device = next(model.parameters()).device
    start_id, end_id = 1, 22
    prefix_ids = [AA2IDX.get(aa, 0) + 1 for aa in input_seq] if input_seq else []
    input_ids = torch.tensor([[start_id] + prefix_ids], dtype=torch.long, device=device)
    all_log_probs = []
    sampled_tokens = []
    while input_ids.size(1) < max_length:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        current_logits = logits[:, -1, :]
        log_probs = torch.log_softmax(current_logits, dim=-1)
        all_log_probs.append(log_probs)
        with torch.no_grad():
            probs = log_probs.exp()
            probs[..., 0] = 0.0  # mask PAD
            probs[..., 1] = 0.0  # mask START
            if temperature != 1.0:
                probs = probs.pow(1.0 / temperature)
            if top_k is not None and top_k > 0:
                k = min(top_k, probs.size(-1))
                topk_probs, topk_idx = torch.topk(probs, k, dim=-1)
                probs = torch.zeros_like(probs).scatter_(-1, topk_idx, topk_probs)
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
                cumsum = torch.cumsum(sorted_probs, dim=-1)
                mask = cumsum <= top_p
                mask[..., 1:] = mask[..., :-1].clone()
                mask[..., 0] = True
                sorted_probs = sorted_probs * mask
                probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
            probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-12)
            next_token = torch.multinomial(probs, num_samples=1)
            sampled_tokens.append(next_token.item())
            if next_token.item() == end_id:
                break
            input_ids = torch.cat([input_ids, next_token], dim=1)
    decoded = [IDX2AA.get(tid-1, 'X') for tid in sampled_tokens if tid not in (0, 1, 22)]
    if return_probs:
        stacked_log_probs = torch.stack(all_log_probs).squeeze(1)
        return ''.join(decoded), {
            "tokens": sampled_tokens,
            "log_probs": stacked_log_probs,
            "selected_log_probs": stacked_log_probs.gather(1, torch.tensor(sampled_tokens).unsqueeze(1).to(device))
        }
    else:
        return ''.join(decoded), sampled_tokens

def run_epoch(model: nn.Module, dataloader, device: torch.device, optimizer=None, scheduler=None):
    """
    Runs train/validation epoch. If optimizer is None, validation is run.
    Returns (mean_loss, ppl).
    """
    train = optimizer is not None
    loss_fn = nn.NLLLoss(ignore_index=0)
    if train:
        model.train()
    else:
        model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch_idx, batch in enumerate(dataloader, start=1):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.set_grad_enabled(train):
            log_probs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = loss_fn(log_probs.view(-1, log_probs.size(-1)), labels.view(-1))
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
        num_tokens = (labels != 0).sum().item()
        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens
        if (batch_idx % 500 == 0) or (batch_idx == len(dataloader)):
            running_mean = total_loss / max(1, total_tokens)
            current_lr = optimizer.param_groups[0]["lr"] if train else 0.0
            print(f"  step {batch_idx}/{len(dataloader)} | lr={current_lr:.6g} | batch_loss={loss.item():.4f} | running_loss={running_mean:.4f}", flush=True)
    mean_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(20, mean_loss))
    return mean_loss, ppl

__all__ = [
    "MODEL_CONFIG",
    "TRAINING_CONFIG",
    "build_model",
    "create_optimizer_and_scheduler",
    "generate",
    "run_epoch",
]
