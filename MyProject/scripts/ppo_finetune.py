import os
import time
import uuid
import subprocess
import argparse
from typing import List
from collections import defaultdict
import torch
import torch.nn.functional as F
import pandas as pd

from tcrgpt.utils import generate
from tcrgpt.data import AA2IDX
from tcrgpt.ppo_models import Actor, Critic

# --- Reward Function (External Scorer) ---
def get_panpep_reward(
    cdr3_list: List[str],
    peptide: str,
    panpep_script_path: str,
    work_dir: str = "./tmp",
    learning_setting: str = "zero-shot",
    device: str = "cpu",
) -> torch.Tensor:
    """
    Calls an external PanPep script to calculate a reward score for generated sequences.
    NOTE: This function has an external dependency on the PanPep project.
    """
    peptide_list = [peptide] * len(cdr3_list)
    data_dir = os.path.join(work_dir, "Data")
    out_dir = os.path.join(work_dir, "Output")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    tag = f"ppo_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    in_csv = os.path.join(data_dir, f"{tag}.csv")
    out_csv = os.path.join(out_dir, f"{tag}_out.csv")

    pd.DataFrame({"Peptide": peptide_list, "CDR3": cdr3_list}).to_csv(in_csv, index=False)

    cmd = [
        "python", panpep_script_path,
        "--learning_setting", learning_setting,
        "--input", in_csv,
        "--output", out_csv,
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)

    if not os.path.exists(out_csv):
        raise RuntimeError(f"PanPep script did not produce output file: {out_csv}")

    out_df = pd.read_csv(out_csv)
    if "Score" not in out_df.columns:
        raise RuntimeError("PanPep output CSV does not contain 'Score' column.")

    scores = torch.tensor(out_df["Score"].values, dtype=torch.float32, device=device)
    return scores

# --- PPO Core Logic ---
def sequences_to_batch_ids(seqs: List[str], device: str):
    """Converts a list of sequence strings to a batch of padded token IDs and an attention mask."""
    start_id, pad_id = 1, 0
    ids = [[start_id] + [AA2IDX.get(ch, 0) + 1 for ch in s] for s in seqs]
    max_len = 30
    input_ids = [x + [pad_id] * (max_len - len(x)) for x in ids]
    attn_mask = [[1] * len(x) + [0] * (max_len - len(x)) for x in ids]
    return (
        torch.tensor(input_ids, dtype=torch.long, device=device),
        torch.tensor(attn_mask, dtype=torch.long, device=device),
    )

def compute_seq_logp(model: torch.nn.Module, token_id_lists: List[List[int]], device: str):
    """Computes the log probability of a batch of token ID lists given a model."""
    pad_id, start_id, end_id = 0, 1, 22
    input_ids_list, attention_mask_list, target_tokens_list = [], [], []
    max_len = 30

    for toks in token_id_lists:
        padded_toks = (toks + [pad_id] * (max_len - len(toks)))[:max_len]
        input_ids_list.append(padded_toks)
        attn_mask = [1 if t != pad_id else 0 for t in padded_toks]
        attention_mask_list.append(attn_mask)
        target_seq = padded_toks[1:] + [pad_id]
        target_tokens_list.append(target_seq)

    input_ids = torch.tensor(input_ids_list, dtype=torch.long, device=device)
    attention_mask = torch.tensor(attention_mask_list, dtype=torch.long, device=device)
    target_tokens = torch.tensor(target_tokens_list, dtype=torch.long, device=device)

    log_probs = model(input_ids=input_ids, attention_mask=attention_mask)
    step_logp = log_probs.gather(dim=-1, index=target_tokens.unsqueeze(-1)).squeeze(-1)
    seq_logp_mask = attention_mask.clone()
    seq_logp = (step_logp * seq_logp_mask).sum(dim=1)
    return seq_logp

def ppo_step(
    actor, critic, actor_opt, critic_opt,
    seqs, old_logp, rewards, clip_coef, device
):
    """Performs a single update step for both the actor and critic networks."""
    input_ids, attn_mask = sequences_to_batch_ids(seqs, device)
    values = critic(input_ids=input_ids, attention_mask=attn_mask)
    token_lists = [[AA2IDX.get(c, 0) + 1 for c in seq] for seq in seqs]
    token_lists = [[1] + t + [22] for t in token_lists]
    curr_logp = compute_seq_logp(actor, token_lists, device)
    advantages = rewards - values.detach()
    ratio = torch.exp(curr_logp - old_logp.detach())
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * advantages
    actor_loss = -(torch.min(surr1, surr2).mean())
    actor_opt.zero_grad()
    actor_loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
    actor_opt.step()
    pred_values = critic(input_ids=input_ids, attention_mask=attn_mask)
    critic_loss = F.mse_loss(pred_values, rewards)
    critic_opt.zero_grad()
    critic_loss.backward()
    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
    critic_opt.step()
    return {
        "actor_loss": actor_loss.item(),
        "critic_loss": critic_loss.item(),
        "reward_mean": rewards.mean().item(),
        "value_mean": values.mean().item(),
    }

def main():
    parser = argparse.ArgumentParser(description="Fine-tune TCRGPT with PPO.")
    parser.add_argument("--base_model_path", type=str, required=True, help="Path to the pre-trained model checkpoint to start from.")
    parser.add_argument("--panpep_script_path", type=str, required=True, help="Path to the PanPep.py script for reward calculation.")
    parser.add_argument("--peptide", type=str, default="FVYVFTTHL", help="The target peptide for the reward function.")
    parser.add_argument("--num_iterations", type=int, default=100, help="Number of PPO iterations.")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for PPO.")
    parser.add_argument("--actor_lr", type=float, default=2e-5, help="Learning rate for the actor.")
    parser.add_argument("--critic_lr", type=float, default=1e-4, help="Learning rate for the critic.")
    parser.add_argument("--clip_coef", type=float, default=0.2, help="PPO clipping coefficient.")
    parser.add_argument("--save_path", type=str, default="./checkpoints", help="Directory to save the fine-tuned models.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device for training.")
    args = parser.parse_args()

    device = args.device
    os.makedirs(args.save_path, exist_ok=True)

    # Load models
    actor = Actor().to(device)
    critic = Critic().to(device)
    state_dict = torch.load(args.base_model_path, map_location=device)
    actor.load_state_dict(state_dict)
    critic.tcr.load_state_dict(state_dict)
    actor_opt = torch.optim.AdamW(actor.parameters(), lr=args.actor_lr)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr)

    print("Starting PPO fine-tuning...")
    for it in range(1, args.num_iterations + 1):
        actor.eval()
        seqs, token_lists, logp_list = [], [], []
        with torch.no_grad():
            for _ in range(args.batch_size):
                s, info = generate(actor, "", temperature=1.0, return_probs=True)
                seqs.append(s)
                token_lists.append(info["tokens"])
                sel_logp = info["selected_log_probs"].sum()
                logp_list.append(sel_logp)
        old_logp = torch.stack(logp_list).to(device)
        rewards = get_panpep_reward(
            seqs,
            peptide=args.peptide,
            panpep_script_path=args.panpep_script_path,
            device=device,
        )
        actor.train()
        critic.train()
        stats = ppo_step(
            actor, critic, actor_opt, critic_opt,
            seqs, old_logp, rewards, args.clip_coef, device
        )
        print(
            f"Iter {it}/{args.num_iterations} | "
            f"Actor Loss: {stats['actor_loss']:.4f} | "
            f"Critic Loss: {stats['critic_loss']:.4f} | "
            f"Mean Reward: {stats['reward_mean']:.4f}"
        )
        if it % 20 == 0:
            torch.save(actor.state_dict(), os.path.join(args.save_path, f"actor_ppo_iter_{it}.pth"))
            torch.save(critic.tcr.state_dict(), os.path.join(args.save_path, f"critic_ppo_iter_{it}.pth"))
    print("PPO fine-tuning finished.")
    torch.save(actor.state_dict(), os.path.join(args.save_path, "actor_ppo_final.pth"))
    torch.save(critic.tcr.state_dict(), os.path.join(args.save_path, "critic_ppo_final.pth"))

if __name__ == "__main__":
    main()
