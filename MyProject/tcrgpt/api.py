import torch
from .model import build_model, MODEL_CONFIG
from .utils import generate
from .data import encode_seq

from typing import Optional, List, Dict, Any, Tuple

def load_model(model_path: Optional[str] = None, device: str = 'cpu') -> torch.nn.Module:
    """
    Load a TCRGPT model. If model_path is not specified, initializes a new model.
    """
    model = build_model().to(device)
    if model_path:
        state = torch.load(model_path, map_location=device)
        model.load_state_dict(state)
    return model

def generate_sequence(
    model: torch.nn.Module,
    input_seq: str = '',
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    max_length: int = MODEL_CONFIG["max_len"],
    device: Optional[str] = None
) -> Tuple[str, List[int]]:
    """
    Generate a sequence using the model, returns sequence string and tokens.
    """
    if device is not None:
        model = model.to(device)
    return generate(model, input_seq, temperature, top_k, top_p, max_length, return_probs=False)

# Placeholder for fine-tuning interface (PPO or supervised)
def finetune_with_ppo(*args, **kwargs):
    """
    Placeholder for PPO fine-tuning API.
    This functionality is implemented as a runnable script.
    Please see `scripts/ppo_finetune.py` for a full example.
    """
    print(
        "PPO fine-tuning is implemented as a script. "
        "Please run `scripts/ppo_finetune.py` from your terminal."
    )
    raise NotImplementedError(
        "Refer to scripts/ppo_finetune.py for usage."
    )
