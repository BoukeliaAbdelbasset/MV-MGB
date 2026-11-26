"""
Post-Compilation LaTeX & Verbatim Rebuttal Integrity Gate (Checkpoint 3 & 4)
Checks:
  1. Zero unresolved LaTeX refs ('??', 'Table ??', 'Eq. (??)', undefined citations).
  2. Zero forbidden stale R0 strings or broken Supplement labels.
  3. Verbatim reviewer comment preservation in response_to_reviewers.tex against
     KNOSYS-D-26-26414-reviews.pdf (blocks hallucinated Reviewer 1 / Reviewer 2 quotes).
  4. Zero 'et al.' author placeholders in references.bib.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path
try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

FORBIDDEN_PATTERNS = [
    (r"64-bit\s+MD5", "Stale '64-bit MD5' label (MD5 is 128-bit)."),
    (r"Table\s*\?\?|Eq\.\s*\(\?\?\)|Figure\s*\?\?", "Unresolved LaTeX cross-reference '??'."),
    (r"Table\s+S-(Biophys|Confounders|Calib|Cost)", "Nonexistent symbolic Supplement table label."),
    (r"\\\$10\b", "Escaped literal '$10' section heading bug."),
    (r"12\s+of\s+(the\s+)?13", "Overclaimed '12 of 13' class wins (verify exact count)."),
    (r"0\.015\s*kWh", "Physically impossible stale energy figure (0.015 kWh)."),
    (r"70\.43\s*ms|66\.55\s*ms", "Stale contradictory latency figure."),
    (r"1\.93\s*\\times\s*10\^\{-11\}", "Stale Table 9 ncRDeep exponent typo."),
    (r"CLIA/CAP|clinical oncology", "Unsupported clinical/CLIA framing."),
    (r"Canonical\s+5'\s+Guide\s+Seed", "Unsupported miRNA UCAC 'Canonical 5' Guide Seed' claim."),
    (r"\bcausally\b|\bcausal\b", "Forbidden causal claim outside correlational/feature-ablation framing."),
    (r"\bautonomous(ly)?\b", "Forbidden 'autonomous' exaggeration for decision-support triage."),
    (r"Constitutional Law|MVBDSource|claims_turner_improves_tier1", "Leaked internal engineering/prompt artifact."),
    (r"0\.1758|60\.6\\%|358\.9|550\.4", "Stale R1 triage/cost calculation (replaced by 1.0 * C_FN & single-corpus OOD)."),
    (r"10\.1016/j\.compag\.2026|10\.1007/s11694-026|10\.1016/j\.optlaseng\.2026", "Off-topic agricultural/optics DOI still present outside verbatim quote."),
    (r"li2026identity|li2026latency|ahmed2026xai|nayanajith2026edge|manzoor2026temporal|hou2026diffusion", "Off-topic R1 BibTeX key still cited."),
]

# Mandatory verbatim anchor phrases from the REAL Reviewer 1 (12 pts) & Reviewer 2 (6 pts) PDF
REAL_REVIEWER_ANCHORS = {
    "R1-1": ["64-bit MD5", "1,114", "99.39%"],
    "R1-2": ["150 nt", "Reference Upper Bound", "RNA-FM"],
    "R1-3": ["Refit", "Fold-Average", "test-set selection"],
    "R1-4": ["McNemar", "positive sample efficiency", "0.43%"],
    "R1-5": ["0.8415", "0.9006", "12 of 13"],
    "R1-6": ["0.872", "1,856", "Mahalanobis"],
    "R1-7": ["2 kW", "253 W", "MinION"],
    "R1-8": ["permuted Turner", "positional-composition"],
    "R1-9": ["length-only", "Length-matched", "Box C/D"],
    "R1-10": ["C_FN", "cmscan alone", "CLIA/CAP"],
    "R1-11": ["attribution share", "UCAC", "Rfam seed"],
    "R1-12": ["112568", "112445", "112443"],
    "R2-1": ["MMnc", "Bioinformatics 2025"],
    "R2-2": ["unreduced features", "randomly split feature subsets"],
    "R2-3": ["View 3 is removed", "autonomous discovery"],
    "R2-4": ["information bottleneck", "richer intermediate representation"],
    "R2-5": ["sum to one", "strict collinearity"],
    "R2-6": ["temperature scaling", "deep learning baselines"],
}


def check_tex_files(paths: list[Path]) -> list[str]:
    errors = []
    for p in paths:
        if not p.exists():
            errors.append(f"Missing required file: {p}")
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat, msg in FORBIDDEN_PATTERNS:
            if re.search(pat, txt):
                errors.append(f"[{p.name}] {msg} (matched: {pat})")
    return errors


def check_bibtex(bib_path: Path) -> list[str]:
    errors = []
    if not bib_path.exists():
        return [f"Missing bibliography file: {bib_path}"]
    txt = bib_path.read_text(encoding="utf-8", errors="ignore")
    for m in re.finditer(r"author\s*=\s*[\{\"]([^\}\"]+)[\}\"]", txt, re.IGNORECASE):
        if "et al" in m.group(1).lower():
            errors.append(f"[{bib_path.name}] Truncated/hallucinated 'et al.' in author field: {m.group(1)}")
    return errors


def check_rebuttal_verbatim(rebuttal_tex: Path) -> list[str]:
    errors = []
    if not rebuttal_tex.exists():
        return [f"Missing rebuttal file: {rebuttal_tex}"]
    raw = rebuttal_tex.read_text(encoding="utf-8", errors="ignore")
    # Normalize standard LaTeX escapes (\%, \_, \text{...}) so verbatim LaTeX rendering matches plaintext anchors cleanly
    txt = re.sub(r"\\([%_&$])", r"\1", raw)
    txt = re.sub(r"_\{?\\text\{([^}]+)\}\}?", r"_\1", txt)
    txt = txt.replace("{", "").replace("}", "").lower()
    for pt_id, anchors in REAL_REVIEWER_ANCHORS.items():
        missing = [a for a in anchors if a.lower() not in txt]
        if missing:
            errors.append(
                f"[{rebuttal_tex.name}] Missing real reviewer anchors for {pt_id}: {missing}. "
                "Reviewer comment may have been rewritten or fabricated!"
            )
    return errors


def _extract_pdf_text(pdf_path: Path) -> str:
    if PdfReader is not None:
        reader = PdfReader(str(pdf_path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if shutil.which("pdftotext"):
        return subprocess.check_output(
            ["pdftotext", str(pdf_path), "-"], text=True, stderr=subprocess.DEVNULL
        )
    raise RuntimeError("Neither pypdf nor pdftotext is available to inspect compiled PDFs.")


def check_compiled_pdfs(pdf_paths: list[Path]) -> list[str]:
    errors = []
    for p in pdf_paths:
        if not p.exists():
            errors.append(f"Missing compiled PDF: {p}")
            continue
        full_text = _extract_pdf_text(p)
        if re.search(r"(Table|Figure|Fig\.|Section|Eq\.|Supplementary)\s*\(?\?\?\)?|\?\?", full_text):
            errors.append(f"[{p.name}] Rendered PDF contains unresolved '??' reference!")
    return errors


def main():
    root = Path(__file__).resolve().parents[1]
    r2_dir = root.parent / "Manuscripts" / "Revision_R2"
    if (r2_dir / "latex_source" / "manuscript_R2.tex").exists():
        tex_base = r2_dir / "latex_source"
        pdf_base = r2_dir
        tex_files = [
            tex_base / "manuscript_R2.tex",
            tex_base / "supplement_R2.tex",
            tex_base / "cover_letter_R2.tex",
            tex_base / "title_page_R2.tex",
            tex_base / "manuscript_R2_blinded.tex",
        ]
        bib_file = tex_base / "references_R2.bib"
        reb_file = tex_base / "response_to_reviewers_R2.tex"
        pdf_files = [
            pdf_base / "manuscript_R2.pdf",
            pdf_base / "manuscript_R2_blinded.pdf",
            pdf_base / "manuscript_R2_diff.pdf",
            pdf_base / "supplement_R2.pdf",
            pdf_base / "response_to_reviewers_R2.pdf",
            pdf_base / "cover_letter_R2.pdf",
            pdf_base / "title_page_R2.pdf",
        ]
    elif (root.parent / "Manuscripts" / "Revision_R1" / "latex_source" / "manuscript_R1.tex").exists():
        tex_base = root.parent / "Manuscripts" / "Revision_R1" / "latex_source"
        pdf_base = root.parent / "Manuscripts" / "Revision_R1"
        tex_files = [tex_base / "manuscript_R1.tex", tex_base / "supplement_R1.tex", tex_base / "cover_letter_R1.tex"]
        bib_file = tex_base / "references.bib"
        reb_file = tex_base / "response_to_reviewers.tex"
        pdf_files = [
            pdf_base / "manuscript_R1.pdf",
            pdf_base / "supplement_R1.pdf",
            pdf_base / "response_to_reviewers.pdf",
            pdf_base / "cover_letter_R1.pdf",
        ]
    else:
        tex_base = Path(".")
        pdf_base = Path(".")
        tex_files = [tex_base / "manuscript_R1.tex", tex_base / "supplement_R1.tex", tex_base / "cover_letter_R1.tex"]
        bib_file = tex_base / "references.bib"
        reb_file = tex_base / "response_to_reviewers.tex"
        pdf_files = [
            pdf_base / "manuscript_R1.pdf",
            pdf_base / "supplement_R1.pdf",
            pdf_base / "response_to_reviewers.pdf",
            pdf_base / "cover_letter_R1.pdf",
        ]
    errors = []
    errors += check_tex_files(tex_files)
    errors += check_bibtex(bib_file)
    errors += check_rebuttal_verbatim(reb_file)
    errors += check_compiled_pdfs(pdf_files)

    if errors:
        print(f"\nAUDIT FAILED ({len(errors)} violation(s)):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)
    print("\nALL LATEX, BIBTEX & VERBATIM REBUTTAL CHECKS PASSED (0 violations).")


if __name__ == "__main__":
    main()
