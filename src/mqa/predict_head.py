from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .io import load_embedding, read_manifest
from .models import ResidueQualityHead
from .registry import get_feature_spec
from .train_utils import resolve_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict residue-level lDDT from candidate-model embeddings.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--feature", help="Required for a legacy state-dict-only checkpoint")
    parser.add_argument("--head", choices=("mlp", "linear"), default="mlp")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument(
        "--trim-terminal-tokens",
        action="store_true",
        help="Remove first and last tokens from legacy embeddings that include them",
    )
    return parser


def load_head(args: argparse.Namespace, device: torch.device) -> tuple[ResidueQualityHead, int]:
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "model_state_dict" in checkpoint and "feature" in checkpoint:
        state = checkpoint["model_state_dict"]
        feature_dim = checkpoint["feature_dim"]
        hidden_dims = checkpoint["hidden_dims"]
        dropout = checkpoint["dropout"]
    elif "model_state_dict" in checkpoint or "state_dict" in checkpoint:
        if not args.feature:
            raise ValueError("Specify --feature for this legacy checkpoint")
        spec = get_feature_spec(args.feature)
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
        feature_dim = int(checkpoint.get("input_dim", spec.dimension))
        hidden_dims = checkpoint.get("hidden_dims", () if args.head == "linear" else spec.head_hidden_dims)
        dropout = float(checkpoint.get("dropout", args.dropout))
    else:
        if not args.feature:
            raise ValueError("Specify --feature for a legacy state-dict-only checkpoint")
        spec = get_feature_spec(args.feature)
        state = checkpoint
        feature_dim = spec.dimension
        hidden_dims = () if args.head == "linear" else spec.head_hidden_dims
        dropout = args.dropout
    model = ResidueQualityHead(feature_dim, hidden_dims, dropout)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, feature_dim


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    rows = read_manifest(args.manifest, ("target", "decoy", "embedding"))
    device = resolve_device(args.device)
    model, feature_dim = load_head(args, device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    with (
        (output / "predictions.csv").open("w", newline="") as predictions_handle,
        (output / "residue_scores.csv").open("w", newline="") as residues_handle,
        torch.inference_mode(),
    ):
        predictions = csv.DictWriter(predictions_handle, fieldnames=(
            "target", "decoy", "n_residues", "predicted_global_lddt", "prediction_file",
        ))
        residues = csv.DictWriter(residues_handle, fieldnames=(
            "target", "decoy", "residue_index", "predicted_local_lddt",
        ))
        predictions.writeheader()
        residues.writeheader()
        for row in rows:
            target, decoy = row["target"], row["decoy"]
            embedding = load_embedding(row["embedding"], feature_dim)
            if args.trim_terminal_tokens:
                embedding = embedding[1:-1]
            if not len(embedding):
                raise ValueError(f"No residues in {row['embedding']}")
            scores = model(embedding.to(device)).clamp(0.0, 1.0).cpu().numpy()
            mean_score = float(scores.mean())
            destination = output / target / f"{decoy}.npz"
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(destination, local_lddt=scores, global_lddt=mean_score)
            predictions.writerow({
                "target": target,
                "decoy": decoy,
                "n_residues": len(scores),
                "predicted_global_lddt": mean_score,
                "prediction_file": str(destination.relative_to(output)),
            })
            for index, score in enumerate(scores.tolist(), start=1):
                residues.writerow({
                    "target": target,
                    "decoy": decoy,
                    "residue_index": index,
                    "predicted_local_lddt": score,
                })


if __name__ == "__main__":
    main()
