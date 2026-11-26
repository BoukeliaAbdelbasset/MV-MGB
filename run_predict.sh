#!/usr/bin/env bash
# ==============================================================================
# MV-MGB: Multi-View Meta-Gradient Boosting for Non-Coding RNA Classification
# Step 2: Inference & Bayesian Chow Diagnostic Triage Script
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
    echo -e "${BOLD}${CYAN}   MV-MGB: High-Throughput Inference & Chow Diagnostic Triage                ${NC}"
    echo -e "${BLUE}==============================================================================${NC}"
}

print_help() {
    echo -e "Usage: ./run_predict.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -f, --fasta <path>        Predict on FASTA file"
    echo "  -s, --sequence <str>      Predict on single RNA sequence string"
    echo "  -c, --csv <path>          Predict on CSV file containing sequences"
    echo "  -d, --demo                Run inference on bundled demo transcripts (default)"
    echo "  -m, --model <path>        Path to serialized model (.joblib) [default: models/mvmgb_dataset1.joblib]"
    echo "  -o, --output <path>       Save predictions and triage decisions to CSV"
    echo "  --tau-accept <float>      Chow accept threshold tau_accept = 1 - C_review/C_FP (default: 0.90)"
    echo "  --tau-review <float>      Deprecated alias for --tau-accept"
    echo "  --tau-reject <float>      Optional novelty threshold override (default: none; uses split-conformal k-NN)"
    echo "  -h, --help                Display help and exit"
}

INPUT_FASTA=""
INPUT_SEQ=""
INPUT_CSV=""
RUN_DEMO=false
MODEL_PATH=""
OUTPUT_CSV=""
TAU_ACCEPT="0.90"
TAU_REJECT=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -f|--fasta) INPUT_FASTA="$2"; shift 2 ;;
        -s|--sequence) INPUT_SEQ="$2"; shift 2 ;;
        -c|--csv) INPUT_CSV="$2"; shift 2 ;;
        -d|--demo) RUN_DEMO=true; shift ;;
        -m|--model) MODEL_PATH="$2"; shift 2 ;;
        -o|--output) OUTPUT_CSV="$2"; shift 2 ;;
        --tau-accept|--tau-review) TAU_ACCEPT="$2"; shift 2 ;;
        --tau-reject) TAU_REJECT="$2"; shift 2 ;;
        -h|--help) print_banner; print_help; exit 0 ;;
        *) echo -e "${RED}[ERROR] Unknown argument: $1${NC}"; print_help; exit 1 ;;
    esac
done

print_banner

if [[ -z "${MODEL_PATH}" ]]; then
    if [[ -f "models/mvmgb_dataset1.joblib" ]]; then
        MODEL_PATH="models/mvmgb_dataset1.joblib"
    else
        FIRST_MODEL="$(find models/ -name "*.joblib" 2>/dev/null | head -n 1 || true)"
        MODEL_PATH="${FIRST_MODEL:-models/mvmgb_dataset1.joblib}"
    fi
fi

if [[ ! -f "${MODEL_PATH}" ]]; then
    echo -e "${YELLOW}[WARNING] Model file not found at: ${MODEL_PATH}${NC}"
    echo -e "Run ${BOLD}./run_training.sh --dataset dataset1${NC} first to generate it."
    exit 1
fi

if [[ -z "${INPUT_FASTA}" && -z "${INPUT_SEQ}" && -z "${INPUT_CSV}" && "${RUN_DEMO}" = false ]]; then
    RUN_DEMO=true
fi

CMD=(python3 scripts/predict_cli.py --model "${MODEL_PATH}" --tau-accept "${TAU_ACCEPT}")
[[ -n "${TAU_REJECT}" ]] && CMD+=(--tau-reject "${TAU_REJECT}")
if [[ -n "${INPUT_SEQ}" ]]; then
    CMD+=(--sequence "${INPUT_SEQ}")
elif [[ "${RUN_DEMO}" = true ]]; then
    CMD+=(--demo)
elif [[ -n "${INPUT_CSV}" ]]; then
    [[ ! -f "${INPUT_CSV}" ]] && { echo -e "${RED}[ERROR] CSV not found: ${INPUT_CSV}${NC}"; exit 1; }
    CMD+=(--csv "${INPUT_CSV}")
elif [[ -n "${INPUT_FASTA}" ]]; then
    [[ ! -f "${INPUT_FASTA}" ]] && { echo -e "${RED}[ERROR] FASTA not found: ${INPUT_FASTA}${NC}"; exit 1; }
    CMD+=(--fasta "${INPUT_FASTA}")
fi

if [[ -n "${OUTPUT_CSV}" ]]; then
    mkdir -p "$(dirname "${OUTPUT_CSV}")"
    CMD+=(--output "${OUTPUT_CSV}")
fi

echo -e "${CYAN}Executing: ${CMD[*]}${NC}\n"
"${CMD[@]}"
echo -e "\n${GREEN}[SUCCESS] MV-MGB inference and Bayesian triage completed!${NC}"
