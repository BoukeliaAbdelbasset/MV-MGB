"""
View 3: Folding-Derived Structural Fingerprints (BSF, 22D canonical).
Supports modular circularity & confounder flags:
  - disable_snoRNA_regexes=True (excludes indices 8..15 -> 14D)
  - drop_length=True            (excludes indices 6..7)
  - drop_composition=True       (excludes GC quintiles & global GC indices 1..5, 21)
"""
from __future__ import annotations
import re
import numpy as np
from ..canonicalization import canonicalize_rna
from ..config import load_model_config


_ALL_BSF_NAMES = [
    "hairpin_score",          # 0
    "gc_quintile_1",          # 1
    "gc_quintile_2",          # 2
    "gc_quintile_3",          # 3
    "gc_quintile_4",          # 4
    "gc_quintile_5",          # 5
    "length_L",               # 6
    "log1p_length",           # 7
    "snorna_box_c_5p",        # 8  (snoRNA regex)
    "snorna_box_d_3p",        # 9  (snoRNA regex)
    "snorna_box_c_mid",       # 10 (snoRNA regex)
    "snorna_box_d_mid",       # 11 (snoRNA regex)
    "snorna_haca_mid",        # 12 (snoRNA regex)
    "snorna_tail_aca",        # 13 (snoRNA indicator)
    "snorna_tail_aga",        # 14 (snoRNA indicator)
    "snorna_haca_global",     # 15 (snoRNA regex)
    "are_density",            # 16
    "polypy_density",         # 17
    "gnra_tetraloop_density", # 18
    "palindrome_k4_frac",     # 19
    "palindrome_k6_frac",     # 20
    "gc_global",              # 21
]
_SNORNA_INDICES = set(range(8, 16))
_LENGTH_INDICES = {6, 7}
_COMPOSITION_INDICES = {1, 2, 3, 4, 5, 21}


class BSFEncoder:
    """
    Computes canonical 22-dimensional folding-derived structural fingerprints (BSF).
    Dimension locked cleanly to config/model_config.yaml (`view3_bsf.dim = 22`).
    """

    _IUPAC = {
        "A": "A", "C": "C", "G": "G", "U": "U",
        "R": "[AG]", "Y": "[CU]", "S": "[GC]", "W": "[AU]", "K": "[GU]",
        "M": "[AC]", "B": "[CGU]", "D": "[AGU]", "H": "[ACU]",
        "V": "[ACG]", "N": "[ACGUN]",
    }
    _COMPLEMENT = {"A": "U", "U": "A", "G": "C", "C": "G", "N": "N"}

    def _compile_motif(self, motif: str) -> re.Pattern:
        pattern = "".join(self._IUPAC.get(c, c) for c in canonicalize_rna(motif))
        return re.compile(pattern)

    def __init__(
        self,
        disable_snoRNA_regexes: bool | None = None,
        drop_length: bool | None = None,
        drop_composition: bool = False,
    ):
        cfg = load_model_config()["features"]["view3_bsf"]
        assert int(cfg["dim"]) == 22, f"Canonical View 3 BSF dimension must be 22, got {cfg['dim']}"

        self.disable_snoRNA_regexes = bool(
            disable_snoRNA_regexes
            if disable_snoRNA_regexes is not None
            else cfg.get("disable_snoRNA_regexes", False)
        )
        self.drop_length = bool(
            drop_length if drop_length is not None else cfg.get("drop_length", False)
        )
        self.drop_composition = bool(drop_composition)

        excluded = set()
        if self.disable_snoRNA_regexes:
            excluded |= _SNORNA_INDICES
        if self.drop_length:
            excluded |= _LENGTH_INDICES
        if self.drop_composition:
            excluded |= _COMPOSITION_INDICES
        self._keep_indices = [i for i in range(22) if i not in excluded]

        self._pat_box_c = self._compile_motif("RUGAUGA")
        self._pat_box_d = self._compile_motif("CUGA")
        self._pat_haca = self._compile_motif("ANANNA")
        self._pat_are = self._compile_motif("AUUUA")
        self._pat_polypy = self._compile_motif("YYYYYYY")
        self._pat_gnra = self._compile_motif("GNRA")

    @property
    def feature_names(self) -> list[str]:
        return [_ALL_BSF_NAMES[i] for i in self._keep_indices]

    @property
    def dim(self) -> int:
        return len(self._keep_indices)

    def _hairpin_score(self, seq: str) -> float:
        L = len(seq)
        if L < 12:
            return 0.0
        m = L // 2
        arm5 = seq[:m]
        arm3 = seq[L - m:]
        arm3_rc = "".join(self._COMPLEMENT.get(b, "N") for b in reversed(arm3))

        best = 0.0
        for delta in range(-3, 4):
            if delta >= 0:
                s5 = arm5[delta:]
                s3 = arm3_rc[:len(s5)]
            else:
                s5 = arm5[:len(arm3_rc) + delta]
                s3 = arm3_rc[-delta:]
            overlap = min(len(s5), len(s3))
            if overlap > 0:
                score = sum(1.0 for a, b in zip(s5[:overlap], s3[:overlap]) if a == b and a != "N") / float(m)
                if score > best:
                    best = score
        return float(best)

    def _palindrome_fraction(self, seq: str, k: int) -> float:
        L = len(seq)
        n = L - k + 1
        if n <= 0:
            return 0.0
        cnt = 0
        for i in range(n):
            kmer = seq[i:i + k]
            kmer_rc = "".join(self._COMPLEMENT.get(b, "N") for b in reversed(kmer))
            if kmer == kmer_rc and "N" not in kmer:
                cnt += 1
        return float(cnt) / float(n)

    def encode(self, seq: str) -> np.ndarray:
        seq = canonicalize_rna(seq)
        L = len(seq)
        if L == 0:
            return np.zeros(self.dim, dtype=np.float32)

        hp = self._hairpin_score(seq)

        step = max(1, L // 5)
        gc_quintiles = []
        for q in range(5):
            sub = seq[q * step:(q + 1) * step] if q < 4 else seq[q * step:]
            gc_val = (sub.count("G") + sub.count("C")) / float(max(len(sub), 1))
            gc_quintiles.append(gc_val)

        f_len = float(L)
        f_loglen = float(np.log1p(L))

        w5 = max(15, int(L * 0.25))
        w3_start = max(0, L - w5)
        reg_5p = seq[:w5]
        reg_3p = seq[w3_start:]
        reg_mid = seq[w5:w3_start] if w3_start > w5 else seq

        if self.disable_snoRNA_regexes:
            sno_feats = [0.0] * 8
        else:
            box_c_5p = float(len(self._pat_box_c.findall(reg_5p)))
            box_d_3p = float(len(self._pat_box_d.findall(reg_3p)))
            box_c_mid = float(len(self._pat_box_c.findall(reg_mid)))
            box_d_mid = float(len(self._pat_box_d.findall(reg_mid)))
            haca_mid = float(len(self._pat_haca.findall(reg_mid)))
            tail10 = seq[max(0, L - 10):]
            tail_aca = 1.0 if "ACA" in tail10 else 0.0
            tail_aga = 1.0 if "AGA" in tail10 else 0.0
            haca_glob = float(len(self._pat_haca.findall(seq)))
            sno_feats = [
                box_c_5p, box_d_3p, box_c_mid, box_d_mid,
                haca_mid, tail_aca, tail_aga, haca_glob,
            ]

        are_dens = float(len(self._pat_are.findall(seq))) / float(L)
        polypy_dens = float(len(self._pat_polypy.findall(seq))) / float(L)
        gnra_dens = float(len(self._pat_gnra.findall(seq))) / float(L)

        pal4 = self._palindrome_fraction(seq, 4)
        pal6 = self._palindrome_fraction(seq, 6)
        gc_glob = (seq.count("G") + seq.count("C")) / float(L)

        full_feats = (
            [hp]
            + gc_quintiles
            + [f_len, f_loglen]
            + sno_feats
            + [are_dens, polypy_dens, gnra_dens, pal4, pal6, gc_glob]
        )
        selected = [full_feats[i] for i in self._keep_indices]
        return np.array(selected, dtype=np.float32)

    def encode_dataset(self, sequences: list[str]) -> np.ndarray:
        if len(sequences) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.encode(s) for s in sequences])
