"""
trainer.py
==========
Step 5: Train the GNN model.

This script:
  1. Loads the graph from data/graphs/graph_data.pt
  2. Splits nodes into train/val/test sets
  3. Trains the GNN using NLL loss
  4. Monitors validation F1 score for early stopping
  5. Saves the best model checkpoint

Usage:
  python src/training/trainer.py --config configs/default.yaml
"""

import torch
import torch.nn.functional as F
import yaml
import click
import json
import numpy as np
from pathlib import Path
from loguru import logger
from sklearn.metrics import f1_score, classification_report
from sklearn.utils.class_weight import compute_class_weight

from src.models.gnn_model import build_model


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def split_nodes(num_nodes: int, labels: torch.Tensor, config: dict):
    """
    Split nodes into train/val/test masks.

    We use stratified splitting to ensure both classes (buggy/clean)
    are represented in each split.
    """
    train_ratio = config["training"]["train_split"]
    val_ratio = config["training"]["val_split"]
    seed = config["training"]["seed"]

    torch.manual_seed(seed)
    np.random.seed(seed)

    indices = torch.arange(num_nodes)
    buggy_idx = indices[labels == 1]
    clean_idx = indices[labels == 0]

    def split_indices(idx, train_r, val_r):
        n = len(idx)
        perm = idx[torch.randperm(n)]
        train_end = int(n * train_r)
        val_end = int(n * (train_r + val_r))
        return perm[:train_end], perm[train_end:val_end], perm[val_end:]

    bug_train, bug_val, bug_test = split_indices(buggy_idx, train_ratio, val_ratio)
    cln_train, cln_val, cln_test = split_indices(clean_idx, train_ratio, val_ratio)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    for idx in [bug_train, cln_train]:
        train_mask[idx] = True
    for idx in [bug_val, cln_val]:
        val_mask[idx] = True
    for idx in [bug_test, cln_test]:
        test_mask[idx] = True

    logger.info(f"Train: {train_mask.sum()} | Val: {val_mask.sum()} | Test: {test_mask.sum()}")
    return train_mask, val_mask, test_mask


def train_epoch(model, data, optimizer, train_mask, class_weights, device):
    """One training step."""
    model.train()
    optimizer.zero_grad()

    out = model(data.x.to(device), data.edge_index.to(device))
    loss = F.nll_loss(out[train_mask], data.y[train_mask].to(device),
                      weight=class_weights.to(device))
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, data, mask, device):
    """Evaluate model on a subset of nodes."""
    model.eval()
    out = model(data.x.to(device), data.edge_index.to(device))
    preds = out[mask].argmax(dim=1).cpu()
    labels = data.y[mask].cpu()

    f1 = f1_score(labels, preds, average="binary", zero_division=0)
    accuracy = (preds == labels).float().mean().item()
    return {"f1": f1, "accuracy": accuracy, "preds": preds, "labels": labels}


@click.command()
@click.option("--config", "config_path", default="configs/default.yaml")
@click.option("--graph", "graph_path", default="data/graphs/graph_data.pt")
def main(config_path: str, graph_path: str):
    """Train the GNN bug prediction model."""
    config = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load graph
    data = torch.load(graph_path, weights_only=False)
    logger.info(f"Graph loaded: {data.num_nodes} nodes, {data.num_edges} edges, "
                f"{data.num_node_features} features")

    # Split nodes
    train_mask, val_mask, test_mask = split_nodes(data.num_nodes, data.y, config)

    # Handle class imbalance — extra boost for clean class so model
    # doesn't just predict "buggy" for everything
    labels_np = data.y[train_mask].numpy()
    classes = np.array([0, 1])
    weights = compute_class_weight("balanced", classes=classes, y=labels_np)
    weights[0] *= 2.0  # Double the clean class weight
    class_weights = torch.tensor(weights, dtype=torch.float)
    logger.info(f"Class weights: clean={weights[0]:.2f}, buggy={weights[1]:.2f}")

    # Build model
    model_config = config["model"]
    model = build_model(
        model_config["type"],
        in_channels=data.num_node_features,
        config=model_config
    ).to(device)
    logger.info(f"Model: {model_config['type']} | "
                f"Params: {sum(p.numel() for p in model.parameters()):,}")

    # Optimizer
    train_config = config["training"]
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_config["learning_rate"],
        weight_decay=train_config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5
    )

    # Training loop
    best_val_f1 = 0.0
    patience_counter = 0
    patience = train_config["early_stopping_patience"]
    checkpoint_path = Path(config["training"]["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    history = {"train_loss": [], "val_f1": [], "val_acc": []}

    logger.info("Starting training...")
    for epoch in range(1, train_config["epochs"] + 1):
        loss = train_epoch(model, data, optimizer, train_mask, class_weights, device)
        val_metrics = evaluate(model, data, val_mask, device)

        history["train_loss"].append(loss)
        history["val_f1"].append(val_metrics["f1"])
        history["val_acc"].append(val_metrics["accuracy"])

        scheduler.step(val_metrics["f1"])

        if epoch % 10 == 0:
            logger.info(
                f"Epoch {epoch:03d} | Loss: {loss:.4f} | "
                f"Val F1: {val_metrics['f1']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}"
            )

        # Save best model
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            patience_counter = 0
            torch.save({
                "model_state": model.state_dict(),
                "config": config,
                "epoch": epoch,
                "val_f1": best_val_f1,
                "node_names": getattr(data, "node_names", []),
                "feature_names": getattr(data, "feature_names", []),
            }, checkpoint_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    # Final test evaluation
    logger.info("Loading best model for test evaluation...")
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])

    test_metrics = evaluate(model, data, test_mask, device)
    logger.success(f"\n{'='*50}")
    logger.success(f"TEST RESULTS")
    logger.success(f"  F1 Score : {test_metrics['f1']:.4f}")
    logger.success(f"  Accuracy : {test_metrics['accuracy']:.4f}")
    logger.success(f"{'='*50}")
    print(classification_report(test_metrics["labels"], test_metrics["preds"],
                                target_names=["Clean", "Buggy"]))

    # Save training history
    history_path = Path("outputs/training_history.json")
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Training history saved → {history_path}")


if __name__ == "__main__":
    main()
