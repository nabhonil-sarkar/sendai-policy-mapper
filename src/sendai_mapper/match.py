"""Score how well each document covers each Sendai item.

Notation: P = passage embeddings of one document, Q = item embeddings,
C = control-query embeddings (see controls.py). All rows L2-normalised.

1. Specificity (hub removal). Generic "disaster risk reduction" passages
   are similar to every Sendai item. We centre each passage's similarities
   by its mean similarity to all framework items:
       s(p, i) = cos(p, q_i) - mean_j cos(p, q_j)
   so a passage only scores high for item i if it is more about i than about
   the framework in general. Applied identically to control queries.

2. Document score. score(D, i) = mean of the top-k centred similarities
   (k = 3): a plan needs several specific passages, not one lucky hit.

3. Per-document calibration. The same top-k score for each control query
   gives a null distribution for D (absorbing language, length and style).
       z(D, i) = (score(D, i) - mean_null(D)) / sd_null(D)

4. Levels. z >= Z_ADDRESSED -> "addressed", z >= Z_PARTIAL -> "partial",
   otherwise "gap". Thresholds are set in config and justified in docs/METHOD.md.
"""
from __future__ import annotations

import numpy as np

Z_ADDRESSED = 3.0
Z_PARTIAL = 1.5


def centred(Qx: np.ndarray, P: np.ndarray, Qall: np.ndarray) -> np.ndarray:
    return Qx @ P.T - (Qall @ P.T).mean(0, keepdims=True)


def topk(S: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, S.shape[1])
    idx = np.argsort(-S, axis=1)[:, :k]
    return idx, np.take_along_axis(S, idx, axis=1)


def score_document(P: np.ndarray, Q: np.ndarray, Qall: np.ndarray, C: np.ndarray, k: int = 3) -> dict:
    S = centred(Q, P, Qall)
    idx, sims = topk(S, k)
    score = sims.mean(1)
    _, csims = topk(centred(C, P, Qall), k)
    null = csims.mean(1)
    mu, sd = float(null.mean()), float(null.std(ddof=1))
    z = (score - mu) / sd
    return {"score": score, "z": z, "idx": idx, "sims": sims, "null_mean": mu, "null_sd": sd}


def level(z: float, z_addr: float = Z_ADDRESSED, z_part: float = Z_PARTIAL) -> str:
    if z >= z_addr:
        return "addressed"
    if z >= z_part:
        return "partial"
    return "gap"
