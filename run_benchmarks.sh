#!/usr/bin/env bash
# ==============================================================================
# MV-MGB Full Scientific Benchmarking & Reproducibility Runner (KNOSYS R1)
# Usage:
#   ./run_benchmarks.sh --verify            # Verify SSOT, export CSV/MD results, regenerate tables & 600 DPI figures
#   ./run_benchmarks.sh --visuals           # Regenerate tables, macros, CSV summaries, and 600 DPI visualizations only
#   ./run_benchmarks.sh --stage1            # Rebuild deterministic splits, CD-HIT/MMseqs2/clan splits & Edlib identity audit
#   ./run_benchmarks.sh --stage2-cpu        # Run MV-MGB 10-seed + tabular/ablation/confounder/XAI/triage benchmarks (CPU)
#   ./run_benchmarks.sh --stage2-gpu        # Run deep learning & foundation baselines (requires CUDA GPUs)
#   ./run_benchmarks.sh --all-from-scratch  # Execute full Stage 1 -> Stage 2 -> SSOT compile -> Tables -> Visualizations
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

MODE="verify"
case "${1:-verify}" in
    --verify|verify) MODE="verify" ;;
    --visuals|visuals) MODE="visuals" ;;
    --stage1) MODE="stage1" ;;
    --stage2-cpu) MODE="stage2_cpu" ;;
    --stage2-gpu) MODE="stage2_gpu" ;;
    --all-from-scratch) MODE="all_scratch" ;;
    -h|--help)
        grep '^#   \./run_benchmarks.sh' "$0" | sed 's/^#   //'
        exit 0
        ;;
    *) echo "Unknown option: $1"; exit 1 ;;
esac

export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

run_visuals_and_exports() {
    echo "=== [1/3] Exporting CSV & Markdown Benchmark Summaries -> results/ ==="
    python3 scripts/export_benchmark_tables.py
    echo "=== [2/3] Generating SSOT LaTeX Macros & Tables -> generated/ ==="
    python3 scripts/generate_tables_and_macros.py
    echo "=== [3/3] Rendering 600 DPI Visualizations -> visualizations/ ==="
    python3 scripts/generate_figures.py
}

if [[ "${MODE}" = "visuals" ]]; then
    run_visuals_and_exports
elif [[ "${MODE}" = "verify" ]]; then
    ./run_tests.sh
    run_visuals_and_exports
    if [[ -f "../Manuscripts/Revision_R2/latex_source/manuscript_R2.tex" ]]; then
        echo "=== Verifying R2 Submission TeX, BibTeX & Rebuttal Integrity ==="
        python3 scripts/verify_tex_and_rebuttal.py
    elif [[ -f "../Manuscripts/Revision_R1/latex_source/manuscript_R1.tex" ]]; then
        echo "=== Verifying R1 Submission TeX, BibTeX & Rebuttal Integrity ==="
        python3 scripts/verify_tex_and_rebuttal.py
    fi
elif [[ "${MODE}" = "stage1" ]]; then
    python3 scripts/phase1_build_splits_and_audits.py
elif [[ "${MODE}" = "stage2_cpu" ]]; then
    python3 scripts/phase2/run_mvmgb_and_tabular_benchmarks.py --scope all
    python3 scripts/phase2/run_ablations_confounders_stats.py --step all
    python3 scripts/phase2/run_calibration_openset_triage_hw_xai.py --step all
    python3 scripts/phase2/collect_table4_timings.py
    python3 scripts/compile_master_registry.py
    python3 scripts/phase3_prepare_raw_plot_data.py
    run_visuals_and_exports
elif [[ "${MODE}" = "stage2_gpu" ]]; then
    python3 scripts/phase2/run_deep_baselines_gpu.py --all
    python3 scripts/phase2/run_foundation_models_gpu.py --all
    python3 scripts/compile_master_registry.py
elif [[ "${MODE}" = "all_scratch" ]]; then
    python3 scripts/phase1_build_splits_and_audits.py
    python3 scripts/phase2/run_mvmgb_and_tabular_benchmarks.py --scope all
    python3 scripts/phase2/run_deep_baselines_gpu.py --all
    python3 scripts/phase2/run_foundation_models_gpu.py --all
    python3 scripts/phase2/run_cmscan_and_blastn.py
    python3 scripts/phase2/run_ablations_confounders_stats.py --step all
    python3 scripts/phase2/run_calibration_openset_triage_hw_xai.py --step all
    python3 scripts/phase2/collect_table4_timings.py
    python3 scripts/compile_master_registry.py
    python3 scripts/phase3_prepare_raw_plot_data.py
    run_visuals_and_exports
    ./run_tests.sh
fi

echo ""
echo "[SUCCESS] run_benchmarks.sh (${MODE}) completed."
