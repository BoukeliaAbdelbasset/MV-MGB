"""
View 2: Topological Natural Vector Moments (21D).
Exact Deng et al. (2011) normalized spatial coordinate distribution across {A, C, G, U}
(4 counts + 4 means + 12 central moments of orders 2..4 + sequence length L = 21D).
"""
from __future__ import annotations
import numpy as np
from ..canonicalization import canonicalize_rna
from ..config import load_model_config


class NaturalVectorEncoder:
    """
    Computes 21-dimensional Natural Vector representation (with modular confounder controls):
      For each nucleotide c in {A, C, G, U}:
        - Normalized frequency: n_c / L           (omitted if drop_composition=True)
        - Normalized mean position: mu_c / L
        - Normalized central moments D_m^(c) for m in {2, 3, 4}:
            D_m^(c) = sum_{j=1}^{n_c} (s_j^(c) - mu_c)^m / (n_c^(m-1) * L^(m-1))
      - Total sequence length: L                  (omitted if drop_length=True)

    Default dimensionality: 4 * 5 + 1 = 21D.
    """

    def __init__(
        self,
        max_moment: int | None = None,
        drop_length: bool = False,
        drop_composition: bool = False,
    ):
        cfg = load_model_config()["features"]["view2_natural_vectors"]
        self.max_moment = int(max_moment if max_moment is not None else cfg["max_moment"])
        self.chars = list(cfg.get("chars", ["A", "C", "G", "U"]))
        self.drop_length = bool(drop_length or not cfg.get("include_length", True))
        self.drop_composition = bool(drop_composition or not cfg.get("include_composition", True))

        # Validate locked dimensionality for default canonical configuration
        if not self.drop_length and not self.drop_composition and self.max_moment == 4:
            expected_cfg_dim = int(cfg["dim"])
            assert expected_cfg_dim == 21, f"Config Natural Vector dim must be 21, got {expected_cfg_dim}"

    @property
    def feature_names(self) -> list[str]:
        names = []
        for c in self.chars:
            if not self.drop_composition:
                names.append(f"nv_freq_{c}")
            names.append(f"nv_mean_pos_{c}")
            for m in range(2, self.max_moment + 1):
                names.append(f"nv_moment_d{m}_{c}")
        if not self.drop_length:
            names.append("nv_length_L")
        return names

    @property
    def dim(self) -> int:
        per_char = (0 if self.drop_composition else 1) + 1 + (self.max_moment - 1)
        return len(self.chars) * per_char + (0 if self.drop_length else 1)

    def encode(self, seq: str) -> np.ndarray:
        seq = canonicalize_rna(seq)
        L = len(seq)
        if L == 0:
            return np.zeros(self.dim, dtype=np.float32)

        vec = []
        for c in self.chars:
            pos = np.array([i + 1 for i, ch in enumerate(seq) if ch == c], dtype=np.float64)
            nc = len(pos)
            if nc == 0:
                per_char = (0 if self.drop_composition else 1) + 1 + (self.max_moment - 1)
                vec.extend([0.0] * per_char)
                continue

            if not self.drop_composition:
                vec.append(nc / float(L))
            mu = float(np.mean(pos))
            vec.append(mu / float(L))

            for m in range(2, self.max_moment + 1):
                denom = (float(nc) ** (m - 1)) * (float(L) ** (m - 1))
                val = float(np.sum((pos - mu) ** m)) / denom if denom > 0 else 0.0
                vec.append(val)

        if not self.drop_length:
            vec.append(float(L))
        return np.array(vec, dtype=np.float32)

    def encode_dataset(self, sequences: list[str]) -> np.ndarray:
        if len(sequences) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.encode(s) for s in sequences])
