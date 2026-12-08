#!/usr/bin/env bash
set -u

REPO_DIR="/home/tempadmin2/Desktop/ganglion_project"
INTERVAL="${1:-900}"   # default: har 15 min (900 sec) baad sync

cd "$REPO_DIR" || exit 1

sync_once() {
  # Sirf code, docs, tables, visuals, aur lightweight JSON/CSV reports stage karein
  git add -A \
    README.md CHANGES.md .gitignore requirements.txt sync_results.sh \
    ganglion/ "*.py" "*.ipynb" \
    "outputs/tables/*" \
    "outputs/visuals/*" \
    "outputs/*/report_*.json" \
    "outputs/*/history_*.json" \
    "outputs/*/run_config_*.json" \
    "outputs/*/spatial_*.json" \
    "outputs/*/curves_*.png" \
    "outputs/*/ablation_*.csv" 2>/dev/null || true

  # Bari files ya per_sample dumps agar ghalti se stage hon to unstage karein
  git reset -- "outputs/**/per_sample_*.csv" "outputs/**/preds/" "*.pth" "*.pt" 2>/dev/null || true

  if git diff --cached --quiet; then
    echo "[$(date '+%F %T')] No new summary changes to push."
    return 0
  fi

  git commit -m "Auto-sync results & pipeline state ($(date '+%F %T'))" || return 0
  git push origin main || echo "[$(date '+%F %T')] Warning: git push failed (check network/auth)."
}

if [ "${2:-}" = "--once" ]; then
  sync_once
  exit 0
fi

echo "Auto-sync started (interval=${INTERVAL}s). Press Ctrl+C to stop."
while true; do
  sync_once
  sleep "$INTERVAL"
done
