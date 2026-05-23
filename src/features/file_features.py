"""
file_features.py
================
Step 2: Build per-file features from raw commit data.

For each file in the repository, we compute:
  - how often it changes (churn)
  - how many unique authors touched it
  - average complexity over time
  - whether it was in a bug-fix commit (this is our LABEL)
  - age of the file
  - lines of code trend

These features become the NODE FEATURES in our graph.

Usage:
  python src/features/file_features.py \
    --input data/raw/commits.json \
    --output data/processed/
"""

import json
import click
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
from loguru import logger


def build_file_features(commits: list[dict], bug_lookahead_days: int = 90) -> pd.DataFrame:
    """
    Builds a feature table where each row is a file.

    Columns:
      - file_path         : unique identifier for the file
      - commit_count      : total number of commits touching this file
      - unique_authors    : how many different devs worked on it
      - total_added       : total lines added across all commits
      - total_deleted     : total lines deleted across all commits
      - churn             : total_added + total_deleted (raw activity)
      - avg_complexity    : average cyclomatic complexity over time
      - max_complexity    : peak complexity ever recorded
      - avg_nloc          : average lines of code
      - bug_fix_count     : how many bug-fix commits touched this file
      - bug_fix_ratio     : bug_fix_count / commit_count
      - is_buggy          : LABEL — 1 if file was in ANY bug-fix commit
    """
    logger.info("Building file-level features...")

    # Group all info per file
    file_data = defaultdict(lambda: {
        "commits": [],
        "authors": set(),
        "added": [],
        "deleted": [],
        "complexity": [],
        "nloc": [],
        "bug_fix_commits": 0,
        "dates": [],
    })

    for commit in commits:
        for file in commit["files"]:
            path = file.get("path")
            if not path:
                continue

            fd = file_data[path]
            fd["commits"].append(commit["hash"])
            fd["authors"].add(commit["author"])
            fd["added"].append(file.get("added_lines", 0) or 0)
            fd["deleted"].append(file.get("deleted_lines", 0) or 0)
            fd["dates"].append(commit["date"])

            if file.get("complexity") is not None:
                fd["complexity"].append(file["complexity"])
            if file.get("nloc") is not None:
                fd["nloc"].append(file["nloc"])

            if commit.get("is_bug_fix"):
                fd["bug_fix_commits"] += 1

    # Convert to flat feature rows
    rows = []
    for file_path, fd in file_data.items():
        commit_count = len(fd["commits"])
        if commit_count == 0:
            continue

        bug_fix_count = fd["bug_fix_commits"]
        churn = sum(fd["added"]) + sum(fd["deleted"])

        rows.append({
            "file_path": file_path,
            "commit_count": commit_count,
            "unique_authors": len(fd["authors"]),
            "total_added": sum(fd["added"]),
            "total_deleted": sum(fd["deleted"]),
            "churn": churn,
            "avg_complexity": np.mean(fd["complexity"]) if fd["complexity"] else 0.0,
            "max_complexity": max(fd["complexity"]) if fd["complexity"] else 0.0,
            "avg_nloc": np.mean(fd["nloc"]) if fd["nloc"] else 0.0,
            "bug_fix_count": bug_fix_count,
            "bug_fix_ratio": bug_fix_count / commit_count,
            # LABEL: 1 = this file has been involved in bug fixes → "buggy"
            "is_buggy": int(bug_fix_count > 0),
        })

    df = pd.DataFrame(rows)
    logger.success(f"Built features for {len(df)} files.")
    logger.info(f"Buggy files: {df['is_buggy'].sum()} / {len(df)} "
                f"({df['is_buggy'].mean():.1%})")
    return df


def normalize_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize numerical features to 0-1 range.
    This helps the GNN learn faster and more stably.
    """
    feature_cols = [
        "commit_count", "unique_authors", "total_added", "total_deleted",
        "churn", "avg_complexity", "max_complexity", "avg_nloc",
        "bug_fix_count", "bug_fix_ratio"
    ]

    for col in feature_cols:
        col_max = df[col].max()
        if col_max > 0:
            df[f"{col}_norm"] = df[col] / col_max
        else:
            df[f"{col}_norm"] = 0.0

    logger.info("Features normalized.")
    return df


@click.command()
@click.option("--input", "input_path", required=True, help="Path to commits.json")
@click.option("--output", "output_path", default="data/processed/", help="Output directory")
def main(input_path: str, output_path: str):
    """Build per-file feature table from mined commit data."""
    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)

    with open(input_path) as f:
        commits = json.load(f)

    logger.info(f"Loaded {len(commits)} commits from {input_path}")

    df = build_file_features(commits)
    df = normalize_features(df)

    features_path = out / "file_features.csv"
    df.to_csv(features_path, index=False)
    logger.success(f"Saved features → {features_path}")


if __name__ == "__main__":
    main()
