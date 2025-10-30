import argparse
import torch
from tcrgpt.api import load_model, generate_sequence

def main():
    """
    Example script to demonstrate sequence generation using the TCRGPT API.
    """
    parser = argparse.ArgumentParser(description="Generate sequences with TCRGPT model.")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the pre-trained model checkpoint.",
    )
    parser.add_argument(
        "--input_seq",
        type=str,
        default="",
        help="An optional prefix sequence to start generation from (e.g., 'CASS').",
    )
    parser.add_argument(
        "--num_sequences",
        type=int,
        default=5,
        help="Number of sequences to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature. Higher values make the output more random.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=None,
        help="Top-k sampling parameter.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run the model on (e.g., 'cuda', 'cpu').",
    )
    args = parser.parse_args()

    print(f"Loading model from: {args.model_path}")
    model = load_model(model_path=args.model_path, device=args.device)
    model.eval()

    print(f"\nGenerating {args.num_sequences} sequences with prefix '{args.input_seq}'...")
    for i in range(args.num_sequences):
        generated_seq, _ = generate_sequence(
            model,
            input_seq=args.input_seq,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(f"  {i+1}: {generated_seq}")

if __name__ == "__main__":
    main()
