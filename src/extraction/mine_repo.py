"""
mine_repo.py
============
Step 1: Mine a git repository's full history using PyDriller.

What this does:
  - Clones (or uses a local) git repo
  - Iterates over every commit
  - For each commit, extracts: files changed, lines added/removed, author, date,
    whether it looks like a bug-fix commit
  - Saves everything to a JSON file for the next pipeline step

Usage:
  python src/extraction/mine_repo.py \
    --repo https://github.com/pallets/flask \
    --output data/raw/commits.json
"""

import json
import re
import click
from pathlib import Path
from datetime import datetime

from pydriller import Repository
from tqdm import tqdm
from loguru import logger


# Keywords that suggest a commit is fixing a bug
BUG_FIX_KEYWORDS = [
    "fix", "bug", "error", "issue", "crash", "defect",
    "patch", "resolve", "hotfix", "workaround", "revert"
]


def is_bug_fix_commit(message: str, keywords: list[str]) -> bool:
    """
    Returns True if the commit message suggests this is a bug fix.
    
    Example:
      "fix: null pointer in login flow" → True
      "feat: add dark mode" → False
    """
    message_lower = message.lower()
    return any(kw in message_lower for kw in keywords)


def mine_repository(repo_url: str, since: str | None = None) -> list[dict]:
    """
    Mines a git repository and returns a list of commit records.

    Each record looks like:
    {
        "hash": "abc123",
        "message": "fix: null pointer in login",
        "author": "Alice",
        "date": "2023-06-15T10:23:00",
        "is_bug_fix": true,
        "files": [
            {
                "path": "src/auth/login.py",
                "added_lines": 5,
                "deleted_lines": 2,
                "complexity": 12,
                "nloc": 80
            }
        ]
    }
    """
    logger.info(f"Starting to mine: {repo_url}")

    commits = []
    kwargs = {"path_to_repo": repo_url, "only_no_merge": True}
    if since:
        kwargs["since"] = datetime.fromisoformat(since)

    repo = Repository(**kwargs)

    # We use tqdm to show a nice progress bar
    for commit in tqdm(repo.traverse_commits(), desc="Mining commits"):
        try:
            files_changed = []
            for modified_file in commit.modified_files:
                # Skip non-code files (images, configs, etc.)
                if modified_file.filename.endswith(
                    (".png", ".jpg", ".svg", ".ico", ".lock", ".txt", ".md")
                ):
                    continue

                files_changed.append({
                    "path": modified_file.new_path or modified_file.old_path,
                    "filename": modified_file.filename,
                    "change_type": str(modified_file.change_type),
                    "added_lines": modified_file.added_lines,
                    "deleted_lines": modified_file.deleted_lines,
                    # Cyclomatic complexity — measures code complexity (higher = harder to maintain)
                    "complexity": modified_file.complexity,
                    # Non-comment lines of code
                    "nloc": modified_file.nloc,
                })

            if not files_changed:
                continue

            commit_record = {
                "hash": commit.hash,
                "message": commit.msg.strip(),
                "author": commit.author.name,
                "author_email": commit.author.email,
                "date": commit.author_date.isoformat(),
                "is_bug_fix": is_bug_fix_commit(commit.msg, BUG_FIX_KEYWORDS),
                "files": files_changed,
            }
            commits.append(commit_record)

        except Exception as e:
            # Some commits may fail to parse — log and skip
            logger.warning(f"Skipping commit {commit.hash[:8]}: {e}")
            continue

    logger.success(f"Mined {len(commits)} commits with file changes.")
    return commits


@click.command()
@click.option("--repo", required=True, help="GitHub URL or local path to the repo")
@click.option("--output", default="data/raw/commits.json", help="Where to save mined data")
@click.option("--since", default=None, help="Only mine commits after this date (YYYY-MM-DD)")
def main(repo: str, output: str, since: str | None):
    """Mine a git repository's full history into a JSON file."""
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    commits = mine_repository(repo, since)

    with open(output_path, "w") as f:
        json.dump(commits, f, indent=2, default=str)

    logger.success(f"Saved {len(commits)} commits → {output_path}")
    logger.info(f"Bug-fix commits: {sum(1 for c in commits if c['is_bug_fix'])}")


if __name__ == "__main__":
    main()
