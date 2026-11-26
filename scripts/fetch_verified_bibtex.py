"""
Fetches 100% authentic BibTeX + Crossref JSON metadata directly from Crossref API.
Zero LLM-invented titles, initials, or 'et al.' author placeholders.
Usage: python scripts/fetch_verified_bibtex.py --out verified_refs.bib
"""
import argparse
import json
import sys
import time
import urllib.request
import urllib.error

TARGET_DOIS = {
    "creux2025mmnc": "10.1093/bioinformatics/btaf051",
    "li2026identity": "10.1016/j.compag.2026.112568",
    "li2026latency": "10.1016/j.compag.2026.112445",
    "ahmed2026xai": "10.1016/j.compag.2026.112443",
    "nayanajith2026edge": "10.1007/s11694-026-04869-8",
    "manzoor2026temporal": "10.1016/j.aiia.2026.03.001",
    "hou2026diffusion": "10.1364/AO.589146",
}


def fetch_crossref_bibtex(doi: str, cite_key: str) -> tuple[str, dict]:
    headers = {"User-Agent": "MV-MGB-Revision-Audit/1.0 (mailto:a.boukelia@crbt.dz)"}
    # 1. Fetch structured JSON for audit verification
    json_url = f"https://api.crossref.org/works/{doi}"
    req_json = urllib.request.Request(json_url, headers=headers)
    with urllib.request.urlopen(req_json, timeout=20) as resp:
        meta = json.loads(resp.read().decode("utf-8"))["message"]

    # 2. Fetch official BibTeX
    bib_url = f"https://api.crossref.org/works/{doi}/transform/application/x-bibtex"
    req_bib = urllib.request.Request(bib_url, headers=headers)
    with urllib.request.urlopen(req_bib, timeout=20) as resp:
        bib = resp.read().decode("utf-8").strip()

    # Replace auto-generated Crossref cite key with our clean cite_key
    first_brace = bib.find("{")
    first_comma = bib.find(",", first_brace)
    if first_brace != -1 and first_comma != -1:
        bib = bib[: first_brace + 1] + cite_key + bib[first_comma:]

    assert "et al." not in bib.lower(), f"Invalid truncated author list in {doi}"
    return bib, {
        "doi": doi,
        "title": meta.get("title", [""])[0],
        "authors": [f"{a.get('family', '')}, {a.get('given', '')}" for a in meta.get("author", [])],
        "container": meta.get("container-title", [""])[0],
        "year": meta.get("published", {}).get("date-parts", [[None]])[0][0],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="verified_refs.bib")
    parser.add_argument("--audit-json", default="artifacts/verified_refs_audit.json")
    args = parser.parse_args()

    bib_entries = []
    audit_records = {}
    failures = []

    for key, doi in TARGET_DOIS.items():
        try:
            bib, info = fetch_crossref_bibtex(doi, key)
            bib_entries.append(bib)
            audit_records[key] = info
            print(f"[OK] {key} -> {info['title'][:80]} ({info['year']})")
        except Exception as exc:
            failures.append((key, doi, str(exc)))
            print(f"[FAIL] {key} ({doi}): {exc}", file=sys.stderr)
        time.sleep(0.3)

    if failures:
        print(f"\nERROR: {len(failures)} DOI(s) failed verification. Do NOT invent metadata!", file=sys.stderr)
        sys.exit(1)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n\n".join(bib_entries) + "\n")
    with open(args.audit_json, "w", encoding="utf-8") as f:
        json.dump(audit_records, f, indent=2)
    print(f"\nSaved {len(bib_entries)} verified BibTeX entries to {args.out}")


if __name__ == "__main__":
    main()
