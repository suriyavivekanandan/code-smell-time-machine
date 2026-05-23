"""
predict.py
==========
Run the trained model on any public GitHub repo and get a ranked list
of files most likely to become buggy.

Usage:
  python scripts/predict.py --repo https://github.com/pallets/flask
  python scripts/predict.py --repo https://github.com/django/django --top 20
"""

import sys
import json
import click
import torch
import tempfile
import pandas as pd
from pathlib import Path
from loguru import logger

# Make sure src is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extraction.mine_repo import mine_repository
from src.features.file_features import build_file_features, normalize_features
from src.features.graph_builder import build_cochange_graph, graph_to_pytorch_geometric
from src.models.gnn_model import build_model


def predict_buggy_files(
    repo_url: str,
    checkpoint_path: str = "outputs/best_model.pt",
    edge_threshold: int = 2,
    top_n: int = 10,
) -> pd.DataFrame:
    """
    End-to-end prediction for a GitHub repo.

    Returns a DataFrame with columns:
      - file_path  : file name
      - bug_prob   : probability of becoming buggy (0.0 → 1.0)
      - risk_level : High / Medium / Low
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Step 1: Mine the repo ──────────────────────────────────────────
    logger.info(f"Mining repository: {repo_url}")
    commits = mine_repository(repo_url)
    if not commits:
        logger.error("No commits found! Check the repo URL.")
        return pd.DataFrame()

    # ── Step 2: Build features ─────────────────────────────────────────
    logger.info("Building file features...")
    features_df = build_file_features(commits)
    features_df = normalize_features(features_df)

    # ── Step 3: Build graph ────────────────────────────────────────────
    logger.info("Building co-change graph...")
    G = build_cochange_graph(commits, edge_threshold=edge_threshold)
    pyg_data = graph_to_pytorch_geometric(G, features_df)

    # ── Step 4: Load trained model ─────────────────────────────────────
    logger.info(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]

    model = build_model(
        config["model"]["type"],
        in_channels=pyg_data.num_node_features,
        config=config["model"]
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])

    # ── Step 5: Predict ────────────────────────────────────────────────
    logger.info("Running predictions...")
    bug_probs = model.predict_proba(
        pyg_data.x.to(device),
        pyg_data.edge_index.to(device)
    ).cpu().numpy()

    node_names = getattr(pyg_data, "node_names", [f"node_{i}" for i in range(pyg_data.num_nodes)])

    results = pd.DataFrame({
        "file_path": node_names,
        "bug_probability": bug_probs,
    })

    # Use relative thresholds — top 25% = HIGH, bottom 25% = LOW
    p75 = float(pd.Series(bug_probs).quantile(0.75))
    p25 = float(pd.Series(bug_probs).quantile(0.25))
    results["risk_level"] = results["bug_probability"].apply(
        lambda p: "🔴 HIGH" if p >= p75 else ("🟢 LOW" if p <= p25 else "🟡 MEDIUM")
    )

    results = results.sort_values("bug_probability", ascending=False).head(top_n)
    results["bug_probability"] = results["bug_probability"].round(4)

    return results


@click.command()
@click.option("--repo", required=True, help="GitHub URL of the repo to analyze")
@click.option("--checkpoint", default="outputs/best_model.pt", help="Path to trained model")
@click.option("--top", "top_n", default=10, type=int, help="Show top N riskiest files")
@click.option("--output", default=None, help="Save results to CSV (optional)")
def main(repo: str, checkpoint: str, top_n: int, output: str | None):
    """Predict which files in a GitHub repo are most likely to become buggy."""

    results = predict_buggy_files(repo, checkpoint, top_n=top_n)

    if results.empty:
        logger.error("No predictions generated.")
        return

    print(f"\n{'='*60}")
    print(f"  🕰️  CODE SMELL TIME MACHINE — Bug Risk Predictions")
    print(f"  Repo: {repo}")
    print(f"{'='*60}\n")
    print(results.to_string(index=False))
    print(f"\n{'='*60}\n")

    if output:
        results.to_csv(output, index=False)
        logger.success(f"Results saved → {output}")


if __name__ == "__main__":
    main()
