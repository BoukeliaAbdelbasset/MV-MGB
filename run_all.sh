#!/usr/bin/env bash
# ==============================================================================
# MV-MGB: Master End-to-End Pipeline Script
# Executes: Environment Check -> Unit & Leakage Tests -> Model Verification/Training
#           -> Benchmark Evaluation -> Demo Prediction & Chow Triage -> CSV Export
# ==============================================================================
set -euo pipefail

BOLD="\033[1m"
GREEN="\033[0;32m"
BLUE="\033[0;34m"
YELLOW="\033[1;33m"
RED="\033[0;31m"
CYAN="\033[0;36m"
MAGENTA="\033[0;35m"
NC="\033[0m"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

print_banner() {
    echo -e "${BLUE}==============================================================================${NC}"
    echo -e "${BOLD}${MAGENTA}   MV-MGB: Master End-to-End Pipeline Execution                              ${NC}"
    echo -e "${BOLD}${CYAN}   Multi-View Meta-Gradient Boosting for Non-Coding RNA Classification        ${NC}"
    echo -e "${BLUE}==============================================================================${NC}"
}

print_help() {
    echo -e "Usage: ./run_all.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --quick                   Fast demonstration run (subsampled quick verification)"
    echo "  --full                    Full production run on complete dataset"
    echo "  -d, --dataset <name>      Target benchmark dataset (dataset1, dataset1-nd, dataset2, 41, 177, nrc)"
    echo "  --retrain                 Force model retraining even if serialized model exists"
    echo "  --skip-tests              Skip running pytest verification"
    echo "  -o, --output-dir <path>   Directory to save pipeline outputs (default: results/)"
    echo "  -h, --help                Display help and exit"
}

MODE="standard"
DATASET="dataset1"
FORCE_RETRAIN=false
SKIP_TESTS=false
OUTPUT_DIR="results"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --quick) MODE="quick"; shift ;;
        --full) MODE="full"; shift ;;
        -d|--dataset) DATASET="$2"; shift 2 ;;
        --retrain) FORCE_RETRAIN=true; shift ;;
        --skip-tests) SKIP_TESTS=true; shift ;;
        -o|--output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        -h|--help) print_banner; print_help; exit 0 ;;
        *) echo -e "${RED}[ERROR] Unknown option: $1${NC}"; print_help; exit 1 ;;
    esac
done

print_banner
mkdir -p "${OUTPUT_DIR}" models

MODEL_FILE="models/mvmgb_${DATASET}.joblib"
EVAL_RESULTS_CSV="${OUTPUT_DIR}/eval_${DATASET}.csv"
PRED_RESULTS_CSV="${OUTPUT_DIR}/predictions_demo.csv"

echo -e "${CYAN}[STEP 1/5] Checking Python Environment & Core Dependencies...${NC}"
python3 -c "
import sys, numpy, scipy, pandas, sklearn, Bio, joblib, yaml, lightgbm
print(f'  Python={sys.version.split()[0]}, numpy={numpy.__version__}, sklearn={sklearn.__version__}, lightgbm={lightgbm.__version__}')
"

if [[ "${SKIP_TESTS}" = false ]]; then
    echo -e "\n${CYAN}[STEP 2/5] Running Verification Tests...${NC}"
    ./run_tests.sh
fi

echo -e "\n${CYAN}[STEP 3/5] Verifying/Training MV-MGB Model (${MODEL_FILE})...${NC}"
if [[ -f "${MODEL_FILE}" && "${FORCE_RETRAIN}" = false ]]; then
    echo -e "${GREEN}[INFO] Pre-trained model found at ${MODEL_FILE}. Skipping redundant training.${NC}"
else
    TRAIN_ARGS=(--dataset "${DATASET}" --output "${MODEL_FILE}")
    [[ "${MODE}" = "quick" ]] && TRAIN_ARGS+=(--max-train 300 --max-test 100)
    ./run_training.sh "${TRAIN_ARGS[@]}"
fi

echo -e "\n${CYAN}[STEP 4/5] Evaluating Held-Out Benchmark Test Set...${NC}"
EVAL_ARGS=(--dataset "${DATASET}" --model "${MODEL_FILE}" --output "${EVAL_RESULTS_CSV}")
[[ "${MODE}" = "quick" ]] && EVAL_ARGS+=(--max-test 100)
./run_evaluate.sh "${EVAL_ARGS[@]}"

echo -e "\n${CYAN}[STEP 5/5] Running Demo Inference & Exporting Benchmark Tables...${NC}"
./run_predict.sh --demo --model "${MODEL_FILE}" --output "${PRED_RESULTS_CSV}"
python3 scripts/export_benchmark_tables.py

echo -e "\n${GREEN}${BOLD}[SUCCESS] All MV-MGB pipeline stages completed! Results saved under ${OUTPUT_DIR}/${NC}"
