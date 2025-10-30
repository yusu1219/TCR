# MyProject: TCRGPT Standard Large Language Model Project

## Overview
MyProject (TCRGPT) is a template for a biological sequence decoder-only large language model (LLM), providing modularized code, clear English comments, and standard APIs for both sequence generation and reinforcement learning (PPO) fine-tuning.

## Project Structure
```
MyProject/
 ├── tcrgpt/
 │    ├── __init__.py
 │    ├── model.py      # Model definition and config
 │    ├── data.py       # Dataset and sequence encoding utilities
 │    ├── utils.py      # Training utilities, sampling/generation
 │    └── api.py        # Model loading, generation & fine-tuning interface
 │
 ├── scripts/           # (Optional) Entry scripts for training, evaluation, PPO, etc.
 ├── checkpoints/       # Model weight saving & loading path
 ├── requirements.txt   # Required Python packages
 └── README.md
```

## Key Interfaces

### Model Loading
```python
from tcrgpt.api import load_model
model = load_model(model_path="checkpoints/your_model.pth", device="cuda")
```

### Sequence Generation
```python
from tcrgpt.api import generate_sequence
seq, tokens = generate_sequence(model, input_seq="CASSL", temperature=1.0)
print("Generated sequence:", seq)
```

### Sequence Data Encoding
```python
from tcrgpt.data import encode_seq
input_ids, target_ids = encode_seq("CASSLGTDTQYF", max_length=30)
```

### PPO Fine-tuning (Coming Soon)
`finetune_with_ppo(...)` is stubbed in `tcrgpt/api.py` and will be added for reinforcement learning/PEPTIDE reward-based fine-tuning.

## Installation
- Python 3.8+
- Install all dependencies:
```bash
pip install -r requirements.txt
```

## Usage
Clone or copy the MyProject repo, then use the APIs and main model as above. See `tcrgpt/__init__.py` for exported interfaces.

## Notes
- Model/weights loading and evaluation can be customized per application.
- PPO example code and evaluation tools can be found in the `scripts/` directory (can be added if needed).

## Contact
For issues and further development, open an issue or contribute to the repository.
