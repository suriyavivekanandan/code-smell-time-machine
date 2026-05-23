#!/bin/bash
# ============================================================
#  Code Smell Time Machine — Full Pipeline Runner
#  Usage: bash scripts/run_pipeline.sh https://github.com/pallets/flask
# ============================================================

set -e  # Exit on any error

REPO_URL=${1:-"https://github.com/pallets/flask"}
CONFIG="configs/default.yaml"

echo ""
echo "🕰️  CODE SMELL TIME MACHINE"
echo "   Analyzing: $REPO_URL"
echo "============================================"

echo ""
echo "📦 Step 1/5: Mining git history..."
python src/extraction/mine_repo.py \
  --repo "$REPO_URL" \
  --output data/raw/commits.json

echo ""
echo "🔧 Step 2/5: Building file features..."
python src/features/file_features.py \
  --input data/raw/commits.json \
  --output data/processed/

echo ""
echo "🕸️  Step 3/5: Building co-change graph..."
python src/features/graph_builder.py \
  --commits data/raw/commits.json \
  --features data/processed/file_features.csv \
  --output data/graphs/

echo ""
echo "🧠 Step 4/5: Training GNN model..."
python src/training/trainer.py --config "$CONFIG"

echo ""
echo "🔮 Step 5/5: Predicting buggy files..."
python scripts/predict.py \
  --repo "$REPO_URL" \
  --top 15 \
  --output outputs/predictions.csv

echo ""
echo "✅ Pipeline complete!"
echo "   Results saved to: outputs/predictions.csv"
echo "   Model saved to:   outputs/best_model.pt"
