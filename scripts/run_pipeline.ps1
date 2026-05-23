# run_pipeline.ps1 — Windows equivalent of run_pipeline.sh
# Usage: .\scripts\run_pipeline.ps1 -RepoUrl https://github.com/pallets/flask

param(
    [string]$RepoUrl = "https://github.com/pallets/flask"
)

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "🕰️  CODE SMELL TIME MACHINE" -ForegroundColor Cyan
Write-Host "   Analyzing: $RepoUrl" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan

Write-Host ""
Write-Host "📦 Step 1/5: Mining git history..." -ForegroundColor Yellow
python src/extraction/mine_repo.py --repo $RepoUrl --output data/raw/commits.json

Write-Host ""
Write-Host "🔧 Step 2/5: Building file features..." -ForegroundColor Yellow
python src/features/file_features.py --input data/raw/commits.json --output data/processed/

Write-Host ""
Write-Host "🕸️  Step 3/5: Building co-change graph..." -ForegroundColor Yellow
python src/features/graph_builder.py `
    --commits data/raw/commits.json `
    --features data/processed/file_features.csv `
    --output data/graphs/

Write-Host ""
Write-Host "🧠 Step 4/5: Training GNN model..." -ForegroundColor Yellow
python src/training/trainer.py --config configs/default.yaml

Write-Host ""
Write-Host "🔮 Step 5/5: Predicting buggy files..." -ForegroundColor Yellow
python scripts/predict.py --repo $RepoUrl --top 15 --output outputs/predictions.csv

Write-Host ""
Write-Host "✅ Pipeline complete!" -ForegroundColor Green
Write-Host "   Results: outputs/predictions.csv"
Write-Host "   Model:   outputs/best_model.pt"
