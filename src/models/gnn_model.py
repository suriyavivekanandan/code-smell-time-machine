"""
gnn_model.py
============
Step 4: The Graph Neural Network that predicts buggy files.

We use GraphSAGE — a popular GNN that works well even on large graphs
and on nodes that weren't in the training set (inductive learning).

HOW GRAPHSAGE WORKS (beginner explanation):
  1. Each node starts with its own features (churn, complexity, etc.)
  2. The node "asks" its neighbors: "what do you look like?"
  3. It aggregates (averages) the neighbor info
  4. After several rounds (layers), each node has a rich representation
     that encodes not just itself, but its whole neighborhood
  5. A final classifier predicts: buggy (1) or clean (0)

Think of it like: a file is suspicious if it hangs out with buggy files.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    # torch-geometric works without torch-scatter on Python 3.14
    # Some advanced samplers need it but basic GNN layers do not
    from torch_geometric.nn import SAGEConv, GCNConv, BatchNorm
    from torch_geometric.nn import global_mean_pool
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError as e:
    TORCH_GEOMETRIC_AVAILABLE = False
    print(f"[warn] torch-geometric not fully available: {e}")


class GraphSAGEBugPredictor(nn.Module):
    """
    GraphSAGE-based bug prediction model.

    Architecture:
      Input features → SAGEConv → SAGEConv → SAGEConv → Linear → Sigmoid

    Args:
      in_channels    : number of input features per node
      hidden_channels: size of hidden representation (default: 64)
      num_layers     : number of SAGEConv layers (default: 3)
      dropout        : dropout rate for regularization (default: 0.3)
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_layers: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()  # Batch normalization layers

        # First layer: in_channels → hidden
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        self.bns.append(BatchNorm(hidden_channels))

        # Middle layers: hidden → hidden
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
            self.bns.append(BatchNorm(hidden_channels))

        # Last GNN layer: hidden → hidden/2
        self.convs.append(SAGEConv(hidden_channels, hidden_channels // 2))
        self.bns.append(BatchNorm(hidden_channels // 2))

        # Final classifier: hidden/2 → 2 classes (clean vs buggy)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels // 2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2)  # 2 outputs: [P(clean), P(buggy)]
        )

    def forward(self, x, edge_index, edge_attr=None):
        """
        Forward pass through the GNN.

        Args:
          x          : node feature matrix [num_nodes × in_channels]
          edge_index : graph connectivity [2 × num_edges]
          edge_attr  : edge weights (optional)

        Returns:
          log_probs  : log-probabilities [num_nodes × 2]
        """
        # Pass through each GraphSAGE layer
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)  # Aggregate neighborhood info
            x = bn(x)                # Normalize for stable training
            x = F.relu(x)            # Non-linear activation
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Final classification
        out = self.classifier(x)
        return F.log_softmax(out, dim=1)

    def predict_proba(self, x, edge_index, edge_attr=None):
        """
        Returns probability of being buggy for each node.
        Useful for ranking files by risk.
        """
        self.eval()
        with torch.no_grad():
            log_probs = self.forward(x, edge_index, edge_attr)
            probs = torch.exp(log_probs)
            return probs[:, 1]  # Return P(buggy) for each node


class GCNBugPredictor(nn.Module):
    """
    Simpler GCN (Graph Convolutional Network) baseline.
    Use this to compare against GraphSAGE.
    """

    def __init__(self, in_channels: int, hidden_channels: int = 64, dropout: float = 0.3):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels // 2)
        self.classifier = nn.Linear(hidden_channels // 2, 2)

    def forward(self, x, edge_index, edge_attr=None):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = self.classifier(x)
        return F.log_softmax(x, dim=1)


def build_model(model_type: str, in_channels: int, config: dict) -> nn.Module:
    """
    Factory function — builds the right model from config.

    Args:
      model_type  : "GraphSAGE" or "GCN"
      in_channels : number of input features
      config      : dict from configs/default.yaml
    """
    hidden = config.get("hidden_channels", 64)
    layers = config.get("num_layers", 3)
    dropout = config.get("dropout", 0.3)

    if model_type == "GraphSAGE":
        return GraphSAGEBugPredictor(in_channels, hidden, layers, dropout)
    elif model_type == "GCN":
        return GCNBugPredictor(in_channels, hidden, dropout)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Choose GraphSAGE or GCN.")
