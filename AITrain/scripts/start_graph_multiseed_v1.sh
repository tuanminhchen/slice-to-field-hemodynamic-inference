#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${SCRIPT_DIR}/../logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/multiseed_v1_${STAMP}.log"
cd "${SCRIPT_DIR}"
echo "日志: ${LOG_FILE}"
exec python3 -u run_graph_multiseed_v1.py "$@" 2>&1 | tee "${LOG_FILE}"
