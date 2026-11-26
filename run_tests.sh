#!/usr/bin/env bash
# ==============================================================================
# MV-MGB Verification Suite Runner
# Runs unit/leakage/architecture/inference tests and SSOT invariant audit.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

INCLUDE_INVARIANTS=true
STRICT_HARDWARE=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --unit-only) INCLUDE_INVARIANTS=false; shift ;;
        --strict-hw) STRICT_HARDWARE=true; shift ;;
        -h|--help)
            echo "Usage: ./run_tests.sh [--unit-only] [--strict-hw]"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "=== Running MV-MGB Unit, Leakage & Architecture Tests ==="
PYTHONPATH=. pytest -v tests/test_views.py tests/test_leakage.py tests/test_phase1_upgrades.py tests/test_inference.py

if [[ "${INCLUDE_INVARIANTS}" = true ]]; then
    echo ""
    echo "=== Running SSOT Invariant Audit (tests/audit_invariants.py) ==="
    if [[ "${STRICT_HARDWARE}" = true ]]; then
        PYTHONPATH=. pytest -v tests/audit_invariants.py
    else
        echo "[INFO] Note: test_5_hardware checks Intel RAPL wattage; on hosts with mode 0400 root:root"
        echo "       powercap permissions (see BLOCKERS.md), running core invariants first (-k 'not test_5_hardware')."
        PYTHONPATH=. pytest -v tests/audit_invariants.py -k "not test_5_hardware"
    fi
fi

echo ""
echo "[SUCCESS] MV-MGB verification checks completed."
