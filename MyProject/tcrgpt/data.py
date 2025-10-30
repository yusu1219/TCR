import glob
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

# Amino acid vocabulary: s=START, e=END; 0 means PAD
AAs = "sACDEFGHIKLMNPQRSTVWYe"
AA2IDX = {AAs[i]: i for i in range(len(AAs))}  # s->0, ..., e->21
IDX2AA = {v: k for k, v in AA2IDX.items()}

def encode_seq(seq: str, max_length: int = 30):
    """
    Encode an amino acid sequence into input_ids and target_ids for decoder-only modeling.
    Conventions:
      - PAD=0
      - START token id = 1 (add explicitly at input front)
      - END token id = 22 (add explicitly at target end)
    Args:
        seq (str): Amino acid sequence
        max_length (int): Sequence max length with padding
    Returns:
        tuple: (input_ids: List[int], target_ids: List[int])
    """
    idx_seq = [AA2IDX.get(aa, 0) + 1 for aa in seq]
    input_ids = [1] + idx_seq  # Add START
    target_ids = idx_seq + [22]  # Add END
    input_ids = (input_ids + [0] * (max_length - len(input_ids)))[:max_length]
    target_ids = (target_ids + [0] * (max_length - len(target_ids)))[:max_length]
    return input_ids, target_ids

class TCRFeatherDataset(Dataset):
    """
    Dataset for loading TCR sequences from feather files and encoding to (input_ids, labels, attention_mask)
    Args:
        file_pattern (str): Glob pattern for feather files
        seq_column (str): Column name for sequence
        max_length (int): Sequence length (including START/END)
        take_files (int): Use only first N files (None for all)
        sequences (list): Pass in direct sequence list to skip file loading
        verbose (bool): Print dataset information
    Output:
        __getitem__ returns dict with keys 'input_ids', 'labels', 'attention_mask'
    """
    def __init__(
        self,
        file_pattern: str = "../data/Seq_00*.feather",
        seq_column: str = "Seq",
        max_length: int = 30,
        take_files: int = None,
        sequences: list = None,
        verbose: bool = True,
    ):
        super().__init__()
        self.max_length = max_length
        if sequences is None:
            files = sorted(glob.glob(file_pattern))
            if take_files is not None:
                files = files[:take_files]
            all_seqs = []
            for fp in files:
                df = pd.read_feather(fp)
                if seq_column not in df.columns:
                    raise KeyError(f"Column {seq_column} does not exist in {fp}")
                col = df[seq_column].tolist()
                all_seqs.extend([s for s in col if isinstance(s, str) and len(s) > 0])
            self.raw_sequences = all_seqs
        else:
            # Use provided sequence list directly
            self.raw_sequences = [s for s in sequences if isinstance(s, str) and len(s) > 0]
        # Encode to fixed-length matrices
        inputs, targets = [], []
        for s in self.raw_sequences:
            inp, tgt = encode_seq(s, max_length=self.max_length)
            inputs.append(inp)
            targets.append(tgt)
        self.inputs = torch.tensor(np.array(inputs), dtype=torch.long)
        self.targets = torch.tensor(np.array(targets), dtype=torch.long)
        # attention_mask: 1 for non-PAD, 0 for PAD
        self.attention_mask = (self.inputs != 0).long()
        # labels: PAD remains 0, use ignore_index=0 during training
        self.labels = self.targets.clone()
        if verbose:
            print(f"Loaded sequence count: {len(self.raw_sequences)}")
            print(f"inputs shape: {tuple(self.inputs.shape)}, targets shape: {tuple(self.targets.shape)}")
    def __len__(self):
        return self.inputs.shape[0]
    def __getitem__(self, idx: int):
        return {
            "input_ids": self.inputs[idx],
            "labels": self.labels[idx],
            "attention_mask": self.attention_mask[idx],
        }
