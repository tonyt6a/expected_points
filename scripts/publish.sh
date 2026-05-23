#!/usr/bin/env bash
set -euo pipefail

repo_name="${1:-expected-points}"

if ! command -v gh >/dev/null 2>&1; then
  echo "GitHub CLI is required. Install it, then run: gh auth login" >&2
  exit 1
fi

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "Run this from inside the expected-points repository." >&2
  exit 1
fi

if git remote get-url origin >/dev/null 2>&1; then
  echo "origin already exists: $(git remote get-url origin)" >&2
  echo "Push manually with: git push -u origin main" >&2
  exit 1
fi

gh repo create "$repo_name" --public --source . --remote origin --push
