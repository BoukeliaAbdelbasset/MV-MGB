#!/usr/bin/env bash
# ==============================================================================
# MV-MGB: Multi-View Meta-Gradient Boosting for Non-Coding RNA Classification
# Step 1: Model Training Pipeline Script (R1)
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
    echo -e "${BOLD}${CYAN}   MV-MGB: Training Pipeline Script (KNOSYS-D-26-26414 R1)                   ${NC}"
    echo -e "${BLUE}==============================================================================${NC}"
}

print_help() {
    echo -e "Usage: ./run_training.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -d, --dataset <name>      Benchmark dataset (dataset1, dataset1-nd, dataset2, 41, 177, nrc)"
    echo "                            Default: dataset1"
    echo "  -t, --train <path>        Custom training file (.fasta or .csv)"
    echo "  -e, --test <path>         Custom test evaluation file (.fasta or .csv)"
    echo "  -o, --output <path>       Output path for serialized .joblib model"
    echo "                            Default: models/mvmgb_<dataset>.joblib"
    echo "  -f, --folds <int>         Number of Tier-1 cross-validation folds (default: 5)"
    echo "  -m, --max-train <int>     Maximum number of training sequences"
    echo "  -n, --max-test <int>      Maximum number of test sequences"
    echo "  -s, --seed <int>          Random seed for deterministic initialization (default: 42)"
    echo "      --no-calibrate        Disable out-of-fold temperature scaling"
    echo "  -h, --help                Display this help message and exit"
}

DATASET="dataset1"
TRAIN_FILE=""
TEST_FILE=""
OUTPUT_MODEL=""
FOLDS=5
MAX_TRAIN=""
MAX_TEST=""
SEED=42
NO_CALIBRATE=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        -d|--dataset) DATASET="$2"; shift 2 ;;
        -t|--train) TRAIN_FILE="$2"; shift 2 ;;
        -e|--test) TEST_FILE="$2"; shift 2 ;;
        -o|--output) OUTPUT_MODEL="$2"; shift 2 ;;
        -f|--folds) FOLDS="$2"; shift 2 ;;
        -m|--max-train) MAX_TRAIN="$2"; shift 2 ;;
        -n|--max-test) MAX_TEST="$2"; shift 2 ;;
        -s|--seed) SEED="$2"; shift 2 ;;
        --no-calibrate) NO_CALIBRATE=true; shift ;;
        -h|--help) print_banner; print_help; exit 0 ;;
        *) echo -e "${RED}[ERROR] Unknown argument: $1${NC}"; print_help; exit 1 ;;
    esac
done

print_banner

if [[ -z "${OUTPUT_MODEL}" ]]; then
    if [[ -n "${TRAIN_FILE}" ]]; then
        OUTPUT_MODEL="models/mvmgb_custom.joblib"
    else
        OUTPUT_MODEL="models/mvmgb_${DATASET}.joblib"
    fi
fi

mkdir -p "$(dirname "${OUTPUT_MODEL}")"

CMD=(python3 scripts/train_mvmgb.py --output "${OUTPUT_MODEL}" --folds "${FOLDS}" --seed "${SEED}")
if [[ -n "${TRAIN_FILE}" ]]; then
    [[ ! -f "${TRAIN_FILE}" ]] && { echo -e "${RED}[ERROR] Training file not found: ${TRAIN_FILE}${NC}"; exit 1; }
    CMD+=(--train "${TRAIN_FILE}")
    [[ -n "${TEST_FILE}" ]] && CMD+=(--test "${TEST_FILE}")
else
    CMD+=(--dataset "${DATASET}")
fi
[[ -n "${MAX_TRAIN}" ]] && CMD+=(--max-train "${MAX_TRAIN}")
[[ -n "${MAX_TEST}" ]] && CMD+=(--max-test "${MAX_TEST}")
[[ "${NO_CALIBRATE}" = true ]] && CMD+=(--no-calibrate)

echo -e "${CYAN}Executing: ${CMD[*]}${NC}\n"
"${CMD[@]}"

echo -e "\n${GREEN}[SUCCESS] Model artifact saved at: ${BOLD}${OUTPUT_MODEL}${NC}"
