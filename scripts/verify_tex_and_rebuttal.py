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
    (r"0\.1758|60\.6\\%|358\.9|550\.4", "Stale triage/cost calculation (replaced by Option A Chow rule)."),
    (r"10\.1016/j\.compag\.2026|10\.1007/s11694-026|10\.1016/j\.optlaseng\.2026", "Off-topic agricultural/optics DOI still present outside verbatim quote."),
    (r"li2026identity|li2026latency|ahmed2026xai|nayanajith2026edge|manzoor2026temporal|hou2026diffusion", "Off-topic BibTeX key still cited."),
    (r"\bR0\b|\bR1\b|\bR2\b|\bR3\b|Revision\s+R[0123]|Major\s+Revision\s+R[0123]|BLOCKERS\.md|references_R2\.bib|manuscript_R[0123]|supplement_R[0123]", "Internal revision-round jargon leaked into deliverable."),
    (r"\u2013(tau|dataset|fasta|output|demo|verify)", "Unicode en-dash before CLI flag (use ASCII double-hyphen)."),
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


def check_tex_files(paths: list[Path], rebuttal_path: Path | None = None) -> list[str]:
    errors = []
    for p in paths:
        if not p.exists():
            errors.append(f"Missing required file: {p}")
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat, msg in FORBIDDEN_PATTERNS:
            if re.search(pat, txt):
                errors.append(f"[{p.name}] {msg} (matched: {pat})")
    if rebuttal_path is not None and rebuttal_path.exists():
        raw = rebuttal_path.read_text(encoding="utf-8", errors="ignore")
        # Strip verbatim reviewer blocks when checking author prose; also exempt quoted error citations
        non_rev = re.sub(r"\\begin\{reviewercomment\}.*?\\end\{reviewercomment\}", "", raw, flags=re.DOTALL)
        non_quoted = re.sub(r"``.*?''|\\texttt\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", "", non_rev, flags=re.DOTALL)
        for pat, msg in FORBIDDEN_PATTERNS:
            # Always check strict leak/DOI/stale-triage patterns across all non-reviewer rebuttal prose
            strict_reb = pat in {
                r"Table\s*\?\?|Eq\.\s*\(\?\?\)|Figure\s*\?\?",
                r"Table\s+S-(Biophys|Confounders|Calib|Cost)",
                r"\\\$10\b",
                r"1\.93\s*\\times\s*10\^\{-11\}",
                r"\bcausally\b|\bcausal\b",
                r"\bautonomous(ly)?\b",
                r"Constitutional Law|MVBDSource|claims_turner_improves_tier1",
                r"0\.1758|60\.6\\%|358\.9|550\.4",
                r"10\.1016/j\.compag\.2026|10\.1007/s11694-026|10\.1016/j\.optlaseng\.2026",
                r"li2026identity|li2026latency|ahmed2026xai|nayanajith2026edge|manzoor2026temporal|hou2026diffusion",
                r"\bR0\b|\bR1\b|\bR2\b|\bR3\b|Revision\s+R[0123]|Major\s+Revision\s+R[0123]|BLOCKERS\.md|references_R2\.bib|manuscript_R[0123]|supplement_R[0123]",
                r"\u2013(tau|dataset|fasta|output|demo|verify)",
            }
            target_txt = non_rev if strict_reb else non_quoted
            if re.search(pat, target_txt):
                errors.append(f"[{rebuttal_path.name}] {msg} (matched: {pat})")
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
        if re.search(r"503062doi:|1905\.06515\s+arXiv:", full_text):
            errors.append(f"[{p.name}] Rendered PDF contains BibTeX punctuation/duplicate arXiv glitch!")
        if re.search(r"\b(?:R0|R1|R2|R3)\b|Revision\s+R[0123]|BLOCKERS\.md|references_R2", full_text):
            if p.name != "manuscript_diff.pdf":
                errors.append(f"[{p.name}] Rendered PDF leaks internal revision-round jargon!")
        if p.name == "manuscript.pdf":
            bad_ms = [r"exceeds MV-MGB", r"81\.10% / 83\.59", r"explain_insta(?!nce)", r"Multimodal CNN \+ GIN GNN", r"MMnc-reimpl"]
            for bm in bad_ms:
                if re.search(bm, full_text):
                    errors.append(f"[{p.name}] Contains prohibited pre-hotfix phrase: {bm}")
        if p.name == "manuscript_blinded.pdf":
            if re.search(r"(lebsir|boukelia|guelma|crbt|constantine|algeria|23724491|github\.com|ORCID\s*\(s\):)", full_text, re.IGNORECASE):
                errors.append(f"[{p.name}] Blinded PDF leaks author, affiliation, archive ID, or empty ORCID header!")
    return errors


def check_highlights(highlights_txt: Path) -> list[str]:
    errors = []
    if not highlights_txt.exists():
        return [f"Missing highlights file: {highlights_txt}"]
    lines = [ln.strip() for ln in highlights_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bullets = [re.sub(r"^[-*•]\s*", "", ln) for ln in lines if not ln.startswith("#")]
    if not (3 <= len(bullets) <= 5):
        errors.append(f"[{highlights_txt.name}] Expected 3-5 highlight bullets, found {len(bullets)}.")
    for idx, b in enumerate(bullets, 1):
        if len(b) > 85:
            errors.append(f"[{highlights_txt.name}] Bullet {idx} exceeds 85 chars ({len(b)} chars): {b}")
    return errors


def main():
    root = Path(__file__).resolve().parents[1]
    rev_dir = root.parent / "Manuscripts" / "Major_Revision"
    tex_base = rev_dir / "latex_source"
    pdf_base = rev_dir
    tex_files = [
        tex_base / "manuscript.tex",
        tex_base / "manuscript_blinded.tex",
        tex_base / "supplement.tex",
        tex_base / "cover_letter.tex",
        tex_base / "title_page.tex",
    ]
    bib_file = tex_base / "references.bib"
    reb_file = tex_base / "response_to_reviewers.tex"
    pdf_files = [
        pdf_base / "manuscript.pdf",
        pdf_base / "manuscript_blinded.pdf",
        pdf_base / "manuscript_diff.pdf",
        pdf_base / "supplement.pdf",
        pdf_base / "response_to_reviewers.pdf",
        pdf_base / "cover_letter.pdf",
        pdf_base / "title_page.pdf",
    ]
    errors = []
    errors += check_tex_files(tex_files, rebuttal_path=reb_file)
    errors += check_bibtex(bib_file)
    errors += check_rebuttal_verbatim(reb_file)
    errors += check_compiled_pdfs(pdf_files)
    errors += check_highlights(pdf_base / "highlights.txt")

    if errors:
        print(f"\nAUDIT FAILED ({len(errors)} violation(s)):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)
    print("\nALL LATEX, BIBTEX, HIGHLIGHTS & VERBATIM REBUTTAL CHECKS PASSED (0 violations).")


if __name__ == "__main__":
    main()
