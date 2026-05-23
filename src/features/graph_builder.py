"""
graph_builder.py
================
Step 3: Build a graph from co-change patterns.

CONCEPT:
  - Each FILE is a NODE in the graph
  - Two files get an EDGE if they were changed in the same commit
    (more co-changes = stronger connection)
  - Node features = the file metrics we computed in file_features.py
  - Node labels  = is_buggy (what the GNN will predict)

This produces a PyTorch Geometric Data object — the input to our GNN.

Usage:
  python src/features/graph_builder.py \
    --commits data/raw/commits.json \
    --features data/processed/file_features.csv \
    --output data/graphs/
"""

import json
import click
import torch
import pandas as pd
import numpy as np
import networkx as nx
import pickle
from pathlib import Path
from collections import defaultdict
from itertools import combinations
from loguru import logger

try:
    from torch_geometric.data import Data
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False
    logger.warning("torch-geometric not installed. Will save NetworkX graph only.")


def build_cochange_graph(commits: list[dict], edge_threshold: int = 2) -> nx.Graph:
    """
    Build a co-change graph from commits.

    For every commit, all files changed together get edges between them.
    If two files appear together >= edge_threshold times, keep the edge.

    Example:
      Commit A changes [login.py, auth.py, db.py]
      → edges: login↔auth, login↔db, auth↔db (all get weight +1)
    """
    logger.info("Building co-change graph...")

    # Count how many times each pair of files changed together
    cochange_counts = defaultdict(int)

    for commit in commits:
        file_paths = [
            f["path"] for f in commit["files"]
            if f.get("path")
        ]
        # Get all pairs of files in this commit
        for file_a, file_b in combinations(sorted(set(file_paths)), 2):
            cochange_counts[(file_a, file_b)] += 1

    # Build graph — only keep edges above threshold
    G = nx.Graph()
    edges_added = 0
    for (file_a, file_b), count in cochange_counts.items():
        if count >= edge_threshold:
            G.add_edge(file_a, file_b, weight=count, cochange_count=count)
            edges_added += 1

    logger.success(f"Graph: {G.number_of_nodes()} nodes, {edges_added} edges "
                   f"(threshold={edge_threshold})")
    return G


def graph_to_pytorch_geometric(
    G: nx.Graph,
    features_df: pd.DataFrame,
) -> "Data":
    """
    Convert NetworkX graph + features DataFrame → PyTorch Geometric Data object.

    The Data object contains:
      - x      : node feature matrix [num_nodes × num_features]
      - edge_index : edge list [2 × num_edges] in COO format
      - edge_attr  : edge weights [num_edges]
      - y      : node labels [num_nodes] (0=clean, 1=buggy)
    """
    if not TORCH_GEOMETRIC_AVAILABLE:
        raise RuntimeError("torch-geometric is required. Run: pip install torch-geometric")

    # Build a consistent node ordering
    all_nodes = list(G.nodes())

    # Merge graph nodes with feature table
    features_df = features_df.set_index("file_path")

    # Normalized feature columns
    feature_cols = [c for c in features_df.columns if c.endswith("_norm")]
    if not feature_cols:
        # Fallback: use raw numeric features
        feature_cols = [
            "commit_count", "unique_authors", "churn",
            "avg_complexity", "bug_fix_ratio"
        ]

    node_features = []
    node_labels = []
    valid_nodes = []

    for node in all_nodes:
        if node in features_df.index:
            row = features_df.loc[node]
            feat = [float(row.get(col, 0.0)) for col in feature_cols]
            label = int(row.get("is_buggy", 0))
        else:
            # Node exists in graph but no feature data — use zeros
            feat = [0.0] * len(feature_cols)
            label = 0

        node_features.append(feat)
        node_labels.append(label)
        valid_nodes.append(node)

    # Map node names to integer indices
    node_to_idx = {node: i for i, node in enumerate(valid_nodes)}

    # Build edge_index tensor
    edge_index = []
    edge_weights = []
    for u, v, data in G.edges(data=True):
        if u in node_to_idx and v in node_to_idx:
            i, j = node_to_idx[u], node_to_idx[v]
            # Add both directions (undirected graph)
            edge_index.append([i, j])
            edge_index.append([j, i])
            w = data.get("weight", 1.0)
            edge_weights.extend([w, w])

    x = torch.tensor(node_features, dtype=torch.float)
    y = torch.tensor(node_labels, dtype=torch.long)
    edge_index_tensor = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_weights, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index_tensor, edge_attr=edge_attr, y=y)
    data.node_names = valid_nodes  # Store names for interpretability
    data.feature_names = feature_cols

    logger.success(
        f"PyG graph: {data.num_nodes} nodes, {data.num_edges} edges, "
        f"{data.num_node_features} features | "
        f"Buggy: {y.sum().item()} / {len(y)}"
    )
    return data


@click.command()
@click.option("--commits", "commits_path", required=True)
@click.option("--features", "features_path", required=True)
@click.option("--output", "output_path", default="data/graphs/")
@click.option("--edge-threshold", default=2, type=int,
              help="Min co-changes to create an edge")
def main(commits_path: str, features_path: str, output_path: str, edge_threshold: int):
    """Build co-change graph and convert to PyTorch Geometric format."""
    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)

    with open(commits_path) as f:
        commits = json.load(f)

    features_df = pd.read_csv(features_path)

    # Build NetworkX graph
    G = build_cochange_graph(commits, edge_threshold=edge_threshold)

    # Save NetworkX graph (useful for visualization)
    nx_path = out / "cochange_graph.gpickle"
    with open(nx_path, "wb") as f:
        pickle.dump(G, f)
    logger.info(f"Saved NetworkX graph → {nx_path}")

    # Convert to PyTorch Geometric
    if TORCH_GEOMETRIC_AVAILABLE:
        pyg_data = graph_to_pytorch_geometric(G, features_df)
        pyg_path = out / "graph_data.pt"
        torch.save(pyg_data, pyg_path)
        logger.success(f"Saved PyG graph → {pyg_path}")
    else:
        logger.warning("Skipping PyG conversion (torch-geometric not installed).")


if __name__ == "__main__":
    main()
