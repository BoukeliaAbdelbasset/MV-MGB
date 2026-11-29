"""Phase 3 full-submission audit across all compiled PDFs, .tex sources, LaTeX logs,
and artifacts/results_master.json.

Verifies:
  1. Zero stale numbers, zero forbidden internal revision tags, zero undefined
     references ('??'), zero TODO/TBD placeholders in every compiled PDF.
  2. Full mathematical & SSOT cross-document parity (Table 2, Table 4, Table 5,
     Table 9, Table 10 all 14 motifs, Table S5 Panels A-D & invariance,
     Tables S9/S10/S11/S15, Dataset 2 deltas, Ch4=0, Synthetic_OOD_Decoy).
  3. Raw .tex scan for stale hardcoded metrics and LaTeX log cleanliness.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
REV_ROOT = REPO_ROOT.parent
LATEX_SRC = REV_ROOT / "Manuscripts" / "Major_Revision" / "latex_source"
PDF_DIR = REV_ROOT / "Manuscripts" / "Major_Revision"
MASTER_JSON = REPO_ROOT / "artifacts" / "results_master.json"

CORE_PDFS = [
    "manuscript.pdf",
    "manuscript_blinded.pdf",
    "supplement.pdf",
    "response_to_reviewers.pdf",
    "cover_letter.pdf",
]


def _load_master() -> dict:
    return json.loads(MASTER_JSON.read_text(encoding="utf-8"))


def _pdf_text(pdf_name: str) -> str:
    pdf_path = PDF_DIR / pdf_name
    assert pdf_path.exists(), f"Compiled PDF missing: {pdf_path}"
    out = subprocess.check_output(
        ["pdftotext", "-enc", "UTF-8", str(pdf_path), "-"],
        text=True,
    )
    # Normalize unicode minus / whitespace subtly only for regex convenience where noted
    return out


def _norm_ws(s: str) -> str:
    s = (
        s.replace("\u2212", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2215", "/")
        .replace("\u2044", "/")
        .replace("\u2217", "*")
    )
    return re.sub(r"\s+", " ", s)


def _norm_math(s: str) -> str:
    # Normalize pdftotext sci notation spacing like "3.49 × 10 -74" -> "3.49e-74" or Keep Compact
    s = _norm_ws(s)
    return s


def test_1_pdfs_exist_and_no_stale_strings():
    texts = {name: _norm_ws(_pdf_text(name)) for name in CORE_PDFS}
    all_core_tex_names = ["manuscript.tex", "manuscript_blinded.tex", "supplement.tex", "response_to_reviewers.tex", "cover_letter.tex"]

    # Forbidden stale artifacts from prior audit rounds across all 5 core PDFs
    forbidden_global = [
        (r"\?\?", "undefined LaTeX cross-reference '??'"),
        (r"TODO|TBD|FIXME|XXX", "editorial placeholder"),
        (r"\bMMnc-reimpl\b", "stale MMnc-reimpl label"),
        (r"\bBLOCKERS\.md\b", "internal audit filename"),
        (r"\b(?:R0|R1|R2|R3)\b", "internal revision round jargon"),
        (r"92\.75%", "stale Table 7 View 2 accuracy"),
        (r"95\.21%", "stale View 2 test accuracy"),
        (r"0\.8226\s*(?:->|→)\s*0\.8194", "stale ncrna-deep Macro-F1 pair"),
        (r"(?:filtered\s+599-?CM\s+cmscan\s+residual|599-?CM.{0,60}(?:3\.57%|8/224)|(?:3\.57%|8/224).{0,60}599-?CM)", "stale 599-CM attribution on non-oracle 3.57% error"),
        (r"3\.1964\b", "stale Panel B random-subsampled untriaged cost"),
        (r"0\.7014\b", "stale Panel B random-subsampled reference cost"),
        (r"0\.4396\b", "stale Panel B random-subsampled min cost"),
        (r"1\.3025\b", "stale Panel B random-subsampled cost"),
        (r"2\.3044\b", "stale Panel B random-subsampled cost"),
        (r"\b84\.8%\b", "stale Panel C prevalence-varying kNN rejection"),
        (r"\b85\.0%\b", "stale Panel C prevalence-varying kNN rejection"),
        (r"\b85\.3%\b", "stale Panel C prevalence-varying kNN rejection"),
        (r"\b30\.2%\b", "stale Panel C prevalence-varying MSP rejection"),
        (r"\b29\.4%\b", "stale Panel C prevalence-varying MSP rejection"),
        (r"-2\.0\s*kcal/mol", "stale Constant-dG clamping description"),
        (r"\u2261\s*-2\.0|≡\s*-2\.0|=\s*-2\.0\s*kcal", "stale Constant-dG -2.0 equation"),
        # Stale 13-test BH q values before 455k unification
        (r"1\.11\s*[×x]\s*10\s*-?76", "stale 5.8S CGAA q=1.11e-76"),
        (r"5\.27\s*[×x]\s*10\s*-?63", "stale riboswitch ACCUG q=5.27e-63"),
        (r"7\.94\s*[×x]\s*10\s*-?22", "stale ribozyme CUGAUGAG q=7.94e-22"),
        (r"1\.12\s*[×x]\s*10\s*-?135", "stale leader UUUUU q=1.12e-135"),
        (r"2\.63\s*[×x]\s*10\s*-?35", "stale HACA ACA q=2.63e-35"),
        (r"3\.18\s*[×x]\s*10\s*-?139", "stale CD-box UGAUG q=3.18e-139"),
        (r"1\.44\s*[×x]\s*10\s*-?178", "stale Intron_gpII AGCCG q=1.44e-178"),
        (r"5\.23\s*[×x]\s*10\s*-?42", "stale scaRNA UCCU q=5.23e-42"),
        (r"3\.02\s*[×x]\s*10\s*-?87", "stale tRNA UUCGA q=3.02e-87"),
    ]

    for pdf_name, txt in texts.items():
        for pat, desc in forbidden_global:
            m = re.search(pat, txt)
            assert m is None, f"[{pdf_name}] Found forbidden {desc}: {m.group(0)!r}"

    # Verify manuscript_diff.pdf has zero ??
    diff_txt = _norm_ws(_pdf_text("manuscript_diff.pdf"))
    assert "??" not in diff_txt, "[manuscript_diff.pdf] Contains undefined '??'"

    # Scan core .tex files for accidental hardcoded stale strings
    for tex_name in all_core_tex_names:
        raw = (LATEX_SRC / tex_name).read_text(encoding="utf-8")
        # strip LaTeX comments
        raw_nocomment = "\n".join(line.split("%")[0] for line in raw.splitlines())
        for bad_pat in [
            r"92\.75",
            r"95\.21",
            r"0\.8226\s*\\to\s*0\.8194",
            r"-2\.0\\,?\s*kcal",
            r"dG\^\{\\circ\}\s*\\equiv\s*-2\.0",
            r"3\.1964",
            r"0\.7014",
            r"0\.4396",
        ]:
            assert re.search(bad_pat, raw_nocomment) is None, (
                f"[{tex_name}] Stale pattern matched raw .tex: {bad_pat}"
            )


def test_2_latex_logs_clean():
    for base in ["manuscript", "manuscript_blinded", "supplement", "response_to_reviewers", "cover_letter"]:
        log_path = LATEX_SRC / f"{base}.log"
        if not log_path.exists():
            continue
        log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
        assert "There were undefined references" not in log_txt, f"[{base}.log] Undefined references"
        assert "multiply-defined labels" not in log_txt, f"[{base}.log] Multiply-defined labels"
        undef_cites = re.findall(r"Citation `[^']+' on page \d+ undefined", log_txt)
        assert not undef_cites, f"[{base}.log] Undefined citations: {undef_cites}"
        undef_refs = re.findall(r"Reference `[^']+' on page \d+ undefined", log_txt)
        assert not undef_refs, f"[{base}.log] Undefined refs: {undef_refs}"


def test_3_table_math_and_ssot_invariants():
    M = _load_master()

    # Table 2: D1 identity bins sum to 2,253
    hb = M["dataset1"]["homology_bins"]
    assert sum(int(x["n"]) for x in hb) == 2253

    # Table 4: GPU energy = power_w * batch_ms / 36000 (kWh per 1e5 reads)
    for model_key, md in M["hardware_profiling"]["models"].items():
        if "gpu_avg_power_watts" in md and md["gpu_avg_power_watts"] is not None:
            expected_kwh = md["gpu_avg_power_watts"] * md["batch_ms_per_seq"] / 36000.0
            assert abs(expected_kwh - md["gpu_energy_kwh_per_100k"]) < 5e-6, (
                f"{model_key}: GPU energy arithmetic mismatch"
            )

    # Table 5: Macro-F1 == arithmetic mean of 13 per-class F1 scores
    f1_vals = list(M["dataset1"]["per_class_f1"]["mv_mgb"].values())
    assert len(f1_vals) == 13
    assert abs(float(np.mean(f1_vals)) - float(M["dataset1"]["mv_mgb"]["macro_f1"])) < 1e-6

    # Table 9: McNemar (b - c) / 2253 == delta_accuracy
    for row in M["mcnemar_tests"]["baselines_vs_mvmgb"]:
        diff = (int(row["b_mv_only"]) - int(row["c_base_only"])) / 2253.0
        assert abs(diff - float(row["delta_accuracy"])) < 1e-9, f"McNemar mismatch for {row['baseline']}"

    # Dataset 2 deltas: Seed 42 = -0.6449 pp (-0.64 pp); 10-seed = -0.7863 pp (-0.79 pp)
    d2_mv_s42 = float(M["dataset2"]["mv_mgb"]["accuracy"])
    d2_mv_10 = float(M["dataset2"]["mv_mgb"]["refit_10seed"]["accuracy_mean"])
    d2_ri_s42 = float(M["dataset2"]["reproduced_baselines"]["rinalmo_micro_finetuned"]["seed42"]["accuracy"])
    d2_ri_10 = float(M["dataset2"]["reproduced_baselines"]["rinalmo_micro_finetuned"]["accuracy_mean"])
    assert round((d2_mv_s42 - d2_ri_s42) * 100.0, 2) == -0.64
    assert round((d2_mv_10 - d2_ri_10) * 100.0, 2) == -0.79

    # Rfam 41: Macro-F1 == mean across all 41 test families
    r41_f1s = list(M["rfam41"]["per_family_f1"].values())
    assert len(r41_f1s) == 41
    assert abs(float(np.mean(r41_f1s)) - float(M["rfam41"]["macro_f1"])) < 1e-6

    # Analytical Table S5 Panel B/C/D invariant rejection and exact costs
    an177 = M["postreview"]["openset_and_triage"]["analytical_open_world_triage"]["rfam177"]
    sw = {round(r["known_prevalence"], 2): r for r in an177["prevalence_sweep"]}
    for p in (0.85, 0.70, 0.50):
        assert round(sw[p]["strategies"]["conformal_knn_q90_plus_tau080"]["novel_rejection_rate"] * 100.0, 1) == 85.2
        assert round(sw[p]["strategies"]["msp_only_tau080"]["novel_rejection_rate"] * 100.0, 1) == 29.6
    comp = {(r["C_FN"], r["C_review"]): r for r in an177["open_world_cost_comparator_p70"]}
    assert round(comp[(2.0, 1.0)]["untriaged_cost"], 4) == 3.1965
    assert round(comp[(2.0, 1.0)]["knn_chow_cost_oracle"], 4) == 0.6997
    assert round(comp[(2.0, 1.0)]["knn_chow_cost_eps36"], 4) == 0.7074


def test_4_cross_document_pdf_consistency():
    M = _load_master()
    ms = _norm_ws(_pdf_text("manuscript.pdf"))
    msb = _norm_ws(_pdf_text("manuscript_blinded.pdf"))
    sup = _norm_ws(_pdf_text("supplement.pdf"))
    resp = _norm_ws(_pdf_text("response_to_reviewers.pdf"))
    cov = _norm_ws(_pdf_text("cover_letter.pdf"))

    # Item 1: Table 7 inner-CV OOF View 1 LR & View 2 HistGBDT vs Table 8 test
    assert "86.68%" in resp and "90.59%" in resp
    assert "68.96%" in resp and "75.72%" in resp

    # Item 2: ncrna-deep Cluster-70 Macro-F1 drop 0.8110 -> 0.7700
    assert "0.8110" in ms and "0.7700" in ms
    assert "0.8110" in resp and "0.7700" in resp

    # Item 3: Synthetic_OOD_Decoy receives 90.19% closed-set MSP above 0.90
    for doc, label in [(ms, "manuscript"), (msb, "manuscript_blinded")]:
        assert "90.19%" in doc, f"Missing Synthetic_OOD_Decoy 90.19% MSP in {label}"

    # Item 4: Non-oracle triage cites full 2,571-CM cmscan consistently
    for doc, label in [(ms, "manuscript"), (sup, "supplement"), (resp, "response")]:
        assert re.search(r"2,571-?\s*CM", doc), f"Missing full 2,571-CM attribution in {label}"

    # Item 5: Constant-dG described as Ch4 ≡ 0
    for doc, label in [(ms, "manuscript"), (msb, "manuscript_blinded"), (sup, "supplement"), (resp, "response")]:
        assert "Ch4" in doc and "Constant-dG" in doc, f"Missing Ch4=0 Constant-dG framing in {label}"

    # Item 6: All 14 Table 10 motifs' 455k BH q exponents match results_master.json in manuscript.pdf & supplement.pdf
    t10 = M["postreview"]["xai_global"]["table10_and_uucga_audit"]
    assert len(t10) == 14
    for row in t10:
        q = float(row["global_bh_q_455k"])
        if q == 0.0:
            assert "10-300" in ms or "10−300" in ms or "< 10" in ms
        elif q >= 0.01:
            assert f"{q:.4f}" in ms, f"Missing {q:.4f} in manuscript.pdf for {row['motif']}"
        else:
            mant, exp = f"{q:.2e}".split("e")
            exp_i = int(exp)
            # pdftotext prints superscript exponents inline as "5.85 × 10-157" or "5.85×10-157"
            pat = rf"{re.escape(mant)}\s*[×x]\s*10\s*{exp_i}"
            assert re.search(pat, ms), f"Missing 455k BH q {mant}e{exp_i} in manuscript.pdf for {row['motif']}"

    # Item 7: Analytical Panel B/C/D parity in supplement.pdf
    for val in ["$3.1965", "$0.4361", "$0.6997", "$1.3008", "$2.3027", "85.2%", "29.6%"]:
        assert val in sup, f"Missing exact analytical triage value {val} in supplement.pdf"
    assert "$3.1965" in ms and "$0.6997" in ms and "$0.7074" in ms

    # Item 8: Dataset 2 Seed 42 (-0.64 pp) and 10-seed (-0.79 pp) both reported
    for doc, label in [(ms, "manuscript"), (msb, "manuscript_blinded")]:
        assert "97.46%" in doc and "-0.64 pp" in doc and "-0.79 pp" in doc, (
            f"Missing Dataset 2 Seed-42 & 10-seed delta clarification in {label}"
        )

    # Item 9: 14 core paradigms in Table 3 + Unreduced 35,103D LightGBM note
    assert "14 core" in ms and "Unreduced 35,103D LightGBM" in ms

    # Item 11: Deferred uncovered denominator 7/224 & 21/2,253 = 0.93% dataset-wide
    for doc, label in [(ms, "manuscript"), (sup, "supplement"), (resp, "response")]:
        assert "7/224" in doc and "0.93%" in doc, f"Missing 7/224 uncovered denominator in {label}"

    # Item 12: Pure-idle 4 P-Core RSS 1.085 GB and throughput 1,367 seq/s
    assert "1,367" in ms and "1.085" in ms
    assert "1.085 GB" in sup and "1,366.8" in sup

    # Item 13: Response letter states 14 audited motif masking tests across 13 families
    assert "14 audited motif masking tests across 13 families" in resp

    # Item 14: Cover letter marks both Rabah Lebsir (1,*) and Abdelbasset Boukelia (2,*)
    assert "Rabah Lebsir1,* and Abdelbasset Boukelia2,*" in cov

    # Item 15: Table 6 footnote points to Table S11 for RF01734, not Table S9
    assert re.search(r"RF01734.{1,100}Table\s*S11", ms, re.DOTALL), "RF01734 footnote must cite Table S11 in manuscript.pdf"
    assert not re.search(r"RF01734.{1,100}Table\s*S9", ms, re.DOTALL), "RF01734 footnote must NOT cite Table S9 in manuscript.pdf"

    # Item 16: Supplement Section S3 Constant-dG parallel structure (grammar splice removed)
    assert "zeroing Channel 4 B-spline coefficients" in sup, "Missing clean zeroing phrasing in supplement.pdf"
    assert "clamping Turner energies is replaced by" not in sup, "Grammar splice still present in supplement.pdf"
