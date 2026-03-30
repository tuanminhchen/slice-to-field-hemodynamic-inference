#!/usr/bin/env bash
# 从 AITrain/logs 与 AITrain/outputs 同步到 plot/data/
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AITRAIN="$(cd "${HERE}/.." && pwd)"
DEST="${HERE}/data"
LOGS="${AITRAIN}/logs"
OUTS="${AITRAIN}/outputs"
mkdir -p "${DEST}"
shopt -s nullglob
for f in "${LOGS}"/mlp_train_loss_seed*.csv \
         "${LOGS}"/graph_train_loss_seed*.csv \
         "${LOGS}"/mlp_train_loss_history_seed*.json \
         "${LOGS}"/graph_train_loss_history_seed*.json \
         "${LOGS}"/mlp_metrics_seed*.json \
         "${LOGS}"/graph_metrics_seed*.json \
         "${LOGS}"/multiseed_summary.csv \
         "${LOGS}"/multiseed_stats.csv \
         "${LOGS}"/multiseed_summary.json; do
  [[ -f "$f" ]] && cp -f "$f" "${DEST}/" && echo "cp $(basename "$f")"
done
if [[ -d "${OUTS}" ]]; then
  for f in "${OUTS}"/*.npz; do
    cp -f "$f" "${DEST}/" && echo "cp $(basename "$f")"
  done
fi
echo "完成 -> ${DEST}"
