# 🕰️ Code Smell Time Machine

> Predict which files will become buggy **before** they break — using git history + Graph Neural Networks.

---

## What It Does

Code Smell Time Machine mines a git repository's full commit history and learns patterns in how code **evolves over time**. It then predicts which files are likely to become buggy in the future.

### Core Idea
- Files that change together frequently often share bugs
- Files with rapid churn, many authors, and growing complexity tend to break
- A GNN can model these relationships as a **graph** where nodes = files, edges = co-change patterns

---

## Project Structure

```
code-smell-time-machine/
├── configs/                  # YAML config files
│   └── default.yaml
├── data/
│   ├── raw/                  # Raw PyDriller output (commits, diffs)
│   ├── processed/            # Feature matrices, labels
│   └── graphs/               # PyTorch Geometric graph objects
├── src/
│   ├── extraction/           # Step 1: Mine git history with PyDriller
│   │   ├── mine_repo.py
│   │   └── commit_parser.py
│   ├── features/             # Step 2: Build features from raw data
│   │   ├── file_features.py
│   │   └── graph_builder.py
│   ├── models/               # Step 3: GNN model definition
│   │   └── gnn_model.py
│   ├── training/             # Step 4: Train + save model
│   │   └── trainer.py
│   ├── evaluation/           # Step 5: Evaluate predictions
│   │   └── evaluator.py
│   └── utils/                # Shared helpers
│       ├── logger.py
│       └── config.py
├── notebooks/
│   └── 01_exploration.ipynb  # EDA notebook
├── scripts/
│   ├── run_pipeline.sh       # End-to-end pipeline runner
│   └── predict.py            # Run predictions on a new repo
├── tests/
│   └── test_extraction.py
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Mine a repository
```bash
python src/extraction/mine_repo.py \
  --repo https://github.com/pallets/flask \
  --output data/raw/flask_commits.json
```

### 3. Build features & graph
```bash
python src/features/file_features.py --input data/raw/flask_commits.json --output data/processed/
python src/features/graph_builder.py --input data/processed/ --output data/graphs/
```

### 4. Train the GNN
```bash
python src/training/trainer.py --config configs/default.yaml
```

### 5. Predict buggy files
```bash
python scripts/predict.py --repo https://github.com/your/repo
```

Or run the whole pipeline at once:
```bash
bash scripts/run_pipeline.sh https://github.com/pallets/flask
```

---

## How the GNN Works (Beginner Explanation)

Think of your codebase as a **social network**:
- Each **file** is a person (a node)
- Two files are **friends** (connected by an edge) if they were changed together in the same commit
- Files with many mutual friends in buggy commits are likely to be buggy themselves

A **Graph Neural Network** learns these friendship patterns and says: *"Based on how this file connects to historically buggy files, it has a 78% chance of becoming buggy."*

---

## Key Concepts

| Term | What It Means |
|------|--------------|
| **PyDriller** | Python library that reads git history (commits, diffs, authors) |
| **Code Churn** | How often a file changes — high churn = higher risk |
| **Co-change** | Two files changed in the same commit — used to build graph edges |
| **GNN** | Neural network that works on graph-structured data |
| **Bug-inducing commit** | A commit that later needed a bug-fix (detected via SZZ algorithm) |

---

## Tech Stack

- `PyDriller` — git mining
- `PyTorch Geometric` — GNN framework
- `NetworkX` — graph construction & analysis
- `scikit-learn` — baselines & evaluation
- `pandas / numpy` — data wrangling
- `matplotlib / seaborn` — visualization

---

## Roadmap

- [x] Project scaffold
- [ ] PyDriller extraction pipeline
- [ ] Feature engineering
- [ ] Graph construction
- [ ] GNN model (GraphSAGE)
- [ ] Training loop
- [ ] Evaluation dashboard
- [ ] CLI tool for any public repo
