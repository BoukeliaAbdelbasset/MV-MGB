"""
View 4: Nearest-Neighbour Stacking-Propensity Profiles (60D canonical).
Five channels projected onto a 12-basis clamped cubic B-spline system.
Includes exact Reviewer 1 #8 thermodynamic negative-control ablations:
  - drop_dG=True                    -> 48D (4 channels without Turner Delta G)
  - permute_dG=True                 -> 60D shuffling ONLY Channel 4 Turner lookup table
                                       (Channel 5 Psi_pair is strictly untouched)
  - positional_composition_only=True -> 60D pure nucleotide-indicator B-splines
"""
from __future__ import annotations
import random
import numpy as np
from scipy.interpolate import BSpline
from ..canonicalization import canonicalize_rna
from ..config import load_model_config


def build_bspline_basis(n_points: int, n_basis: int = 12, degree: int = 3) -> np.ndarray:
    """
    Construct uniform cubic B-spline basis matrix B in R^(n_points x n_basis).
    Knots are clamped at [0, 1] with (n_basis - degree - 1) interior knots.
    """
    t = np.linspace(0.0, 1.0, max(n_points, 4))
    n_interior = n_basis - degree - 1
    interior = np.linspace(0.0, 1.0, n_interior + 2)[1:-1]
    knots = np.concatenate([np.zeros(degree + 1), interior, np.ones(degree + 1)])

    B = np.zeros((len(t), n_basis), dtype=np.float64)
    for k in range(n_basis):
        c = np.zeros(n_basis)
        c[k] = 1.0
        spl = BSpline(knots, c, degree, extrapolate=False)
        B[:, k] = np.nan_to_num(spl(t))
    return B[:n_points]


class StackingPropensityEncoder:
    """
    Projects raw RNA transcripts into a continuous functional feature space:
      Default (60D = 5 channels x 12 cubic B-spline basis):
        Ch1: GC indicator (0.0 / 1.0)
        Ch2: Purine-Pyrimidine Z-curve coordinate (+1.0 A,G; -1.0 C,U)
        Ch3: Amino-Keto Z-curve coordinate (+1.0 A,C; -1.0 G,U)
        Ch4: Turner nearest-neighbour dinucleotide stacking free energy (Delta G°37, kcal/mol)
        Ch5: Shift-tolerant antiparallel base-pairing propensity Psi_pair (delta in {-2..+2})
    """

    _TURNER_DELTA_G = {
        "AA": -0.9, "AC": -2.2, "AG": -2.1, "AU": -1.1,
        "CA": -2.1, "CC": -3.3, "CG": -2.4, "CU": -2.1,
        "GA": -2.4, "GC": -3.4, "GG": -3.3, "GU": -2.2,
        "UA": -1.3, "UC": -2.4, "UG": -2.1, "UU": -0.9,
    }
    _COMPATIBLE_PAIRS = {
        ("A", "U"), ("U", "A"),
        ("G", "C"), ("C", "G"),
        ("G", "U"), ("U", "G"),
    }

    def __init__(
        self,
        n_basis: int | None = None,
        degree: int | None = None,
        ridge_lambda: float | None = None,
        drop_dG: bool | None = None,
        permute_dG: bool | None = None,
        dG_permute_seed: int | None = None,
        positional_composition_only: bool | None = None,
    ):
        cfg = load_model_config()["features"]["view4_stacking_profiles"]
        self.n_basis = int(n_basis if n_basis is not None else cfg["n_basis"])
        self.degree = int(degree if degree is not None else cfg["degree"])
        self.ridge_lambda = float(ridge_lambda if ridge_lambda is not None else cfg["ridge_lambda"])

        self.drop_dG = bool(drop_dG if drop_dG is not None else cfg.get("drop_dG", False))
        self.permute_dG = bool(permute_dG if permute_dG is not None else cfg.get("permute_dG", False))
        self.dG_permute_seed = int(
            dG_permute_seed if dG_permute_seed is not None else cfg.get("dG_permute_seed", 42)
        )
        self.positional_composition_only = bool(
            positional_composition_only
            if positional_composition_only is not None
            else cfg.get("positional_composition_only", False)
        )

        if self.drop_dG and self.permute_dG:
            raise ValueError("drop_dG and permute_dG cannot both be True.")
        if self.positional_composition_only and (self.drop_dG or self.permute_dG):
            raise ValueError("positional_composition_only cannot be combined with drop_dG or permute_dG.")

        base_turner = {
            str(k): float(v)
            for k, v in cfg.get("turner_delta_g_kcal_mol", self._TURNER_DELTA_G).items()
        }
        if self.permute_dG:
            rng = random.Random(self.dG_permute_seed)
            keys = sorted(base_turner.keys())
            vals = [base_turner[k] for k in keys]
            rng.shuffle(vals)
            self.turner_table_ = dict(zip(keys, vals))
        else:
            self.turner_table_ = dict(base_turner)

    @property
    def n_channels(self) -> int:
        return 4 if self.drop_dG else 5

    @property
    def dim(self) -> int:
        return self.n_channels * self.n_basis

    @property
    def channel_names(self) -> list[str]:
        if self.positional_composition_only:
            return ["pos_A", "pos_C", "pos_G", "pos_U", "pos_GC"]
        if self.drop_dG:
            return ["ch1_gc", "ch2_ry_zcurve", "ch3_mk_zcurve", "ch5_psi_pair"]
        dG_name = "ch4_turner_dg_permuted" if self.permute_dG else "ch4_turner_dg"
        return ["ch1_gc", "ch2_ry_zcurve", "ch3_mk_zcurve", dG_name, "ch5_psi_pair"]

    def _compute_psi_pair(self, seq: str) -> np.ndarray:
        """Compute Channel 5 Psi_pair (strictly invariant to Turner Delta G permutations)."""
        L = len(seq)
        ch5 = np.zeros(L, dtype=np.float64)
        for i in range(L):
            target_j = L - 1 - i
            if target_j > i:
                match_cnt = 0.0
                for delta in range(-2, 3):
                    jd = target_j + delta
                    if 0 <= jd < L and jd != i:
                        if (seq[i], seq[jd]) in self._COMPATIBLE_PAIRS:
                            match_cnt += 1.0
                ch5[i] = match_cnt / 5.0
        return ch5

    def _build_signal_matrix(self, seq: str) -> np.ndarray:
        L = len(seq)
        if self.positional_composition_only:
            ch_A = np.array([1.0 if c == "A" else 0.0 for c in seq], dtype=np.float64)
            ch_C = np.array([1.0 if c == "C" else 0.0 for c in seq], dtype=np.float64)
            ch_G = np.array([1.0 if c == "G" else 0.0 for c in seq], dtype=np.float64)
            ch_U = np.array([1.0 if c == "U" else 0.0 for c in seq], dtype=np.float64)
            ch_GC = np.array([1.0 if c in "GC" else 0.0 for c in seq], dtype=np.float64)
            return np.stack([ch_A, ch_C, ch_G, ch_U, ch_GC], axis=1)

        ch1 = np.array([1.0 if c in "GC" else 0.0 for c in seq], dtype=np.float64)
        ch2 = np.array([1.0 if c in "AG" else (-1.0 if c in "CU" else 0.0) for c in seq], dtype=np.float64)
        ch3 = np.array([1.0 if c in "AC" else (-1.0 if c in "GU" else 0.0) for c in seq], dtype=np.float64)
        ch5 = self._compute_psi_pair(seq)

        if self.drop_dG:
            return np.stack([ch1, ch2, ch3, ch5], axis=1)

        ch4 = np.zeros(L, dtype=np.float64)
        for i in range(L - 1):
            ch4[i] = self.turner_table_.get(seq[i:i + 2], 0.0)
        if L >= 2:
            ch4[L - 1] = ch4[L - 2]

        return np.stack([ch1, ch2, ch3, ch4, ch5], axis=1)

    def encode(self, seq: str) -> np.ndarray:
        seq = canonicalize_rna(seq)
        L = len(seq)
        if L == 0:
            return np.zeros(self.dim, dtype=np.float32)

        S = self._build_signal_matrix(seq)
        if S.shape[0] < 4:
            S = np.pad(S, ((0, 4 - S.shape[0]), (0, 0)), mode="edge")

        B = build_bspline_basis(S.shape[0], n_basis=self.n_basis, degree=self.degree)
        reg = self.ridge_lambda * np.eye(self.n_basis)
        coef = np.linalg.solve(B.T @ B + reg, B.T @ S)
        return coef.flatten(order="F").astype(np.float32)

    def encode_dataset(self, sequences: list[str]) -> np.ndarray:
        if len(sequences) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.encode(s) for s in sequences])
