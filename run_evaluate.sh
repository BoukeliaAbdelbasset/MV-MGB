#!/usr/bin/env bash
# ==============================================================================
# MV-MGB: Multi-View Meta-Gradient Boosting for Non-Coding RNA Classification
# Step 3: Held-Out Benchmark Evaluation Script
# ==============================================================================
set -euo pipefail

BOLD="\033[1m"
GREEN="\033[0;32m"
BLUE="\033[0;34m"
YELLOW="\033[1;33m"
RED="\033[0;31m"
CYAN="\033[0;36m"
NC="\033[0m"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

print_banner() {
    echo -e "${BLUE}==============================================================================${NC}"
    echo -e "${BOLD}${CYAN}   MV-MGB: Benchmark Evaluation & Diagnostics Script                          ${NC}"
    echo -e "${BLUE}==============================================================================${NC}"
}

print_help() {
    echo -e "Usage: ./run_evaluate.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -d, --dataset <name>      Benchmark dataset (dataset1, dataset1-nd, dataset2, 41, 177, nrc)"
    echo "  -m, --model <path>        Path to serialized model (.joblib)"
    echo "  -n, --max-test <int>      Subsample max test sequences for fast checks"
    echo "  -o, --output <path>       Save evaluation predictions & triage to CSV"
    echo "  --tau-accept <float>      Chow accept threshold tau_accept = 1 - C_review/C_FP (default: 0.90)"
    echo "  --tau-review <float>      Deprecated alias for --tau-accept"
    echo "  --tau-reject <float>      Optional novelty threshold override (default: none)"
    echo "  -h, --help                Display help and exit"
}

DATASET="dataset1"
MODEL_PATH=""
MAX_TEST=""
OUTPUT_CSV=""
TAU_ACCEPT="0.90"
TAU_REJECT=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -d|--dataset) DATASET="$2"; shift 2 ;;
        -m|--model) MODEL_PATH="$2"; shift 2 ;;
        -n|--max-test) MAX_TEST="$2"; shift 2 ;;
        -o|--output) OUTPUT_CSV="$2"; shift 2 ;;
        --tau-accept|--tau-review) TAU_ACCEPT="$2"; shift 2 ;;
        --tau-reject) TAU_REJECT="$2"; shift 2 ;;
        -h|--help) print_banner; print_help; exit 0 ;;
        *) echo -e "${RED}[ERROR] Unknown argument: $1${NC}"; print_help; exit 1 ;;
    esac
done

print_banner

if [[ -z "${MODEL_PATH}" ]]; then
    if [[ -f "models/mvmgb_${DATASET}.joblib" ]]; then
        MODEL_PATH="models/mvmgb_${DATASET}.joblib"
    elif [[ -f "models/mvmgb_dataset1.joblib" ]]; then
        MODEL_PATH="models/mvmgb_dataset1.joblib"
    else
        FIRST_MODEL="$(find models/ -name "*.joblib" 2>/dev/null | head -n 1 || true)"
        MODEL_PATH="${FIRST_MODEL:-models/mvmgb_dataset1.joblib}"
    fi
fi

if [[ ! -f "${MODEL_PATH}" ]]; then
    echo -e "${RED}[ERROR] Serialized model not found at: ${MODEL_PATH}${NC}"
    echo -e "Train first with ./run_training.sh --dataset ${DATASET}"
    exit 1
fi

CMD=(python3 scripts/evaluate_benchmark.py --dataset "${DATASET}" --model "${MODEL_PATH}" --tau-accept "${TAU_ACCEPT}")
[[ -n "${TAU_REJECT}" ]] && CMD+=(--tau-reject "${TAU_REJECT}")
[[ -n "${MAX_TEST}" ]] && CMD+=(--max-test "${MAX_TEST}")
if [[ -n "${OUTPUT_CSV}" ]]; then
    mkdir -p "$(dirname "${OUTPUT_CSV}")"
    CMD+=(--output "${OUTPUT_CSV}")
fi

echo -e "${CYAN}Executing: ${CMD[*]}${NC}\n"
"${CMD[@]}"
echo -e "\n${GREEN}[SUCCESS] Benchmark evaluation successfully completed!${NC}"
