import numpy as np
from sendai_mapper.match import score_document, level, centred

def _unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v, axis=-1, keepdims=True)

def test_centering_removes_generic_passage():
    Q = _unit([[1, 0, 0], [0, 1, 0]])
    generic = _unit([[1, 1, 0]])        # equally about both items
    specific = _unit([[1, 0.1, 0]])     # about item 0
    S = centred(Q, np.vstack([generic, specific]), Q)
    assert S[0, 1] > S[0, 0]            # item 0 prefers the specific passage
    assert abs(S[0, 0]) < 1e-9          # generic passage scores zero after centring

def test_z_is_relative_to_controls():
    rng = np.random.default_rng(0)
    P = _unit(rng.normal(size=(80, 32)))
    Q = _unit(P[:12] + 0.05 * rng.normal(size=(12, 32)))  # items copied from passages
    C = _unit(rng.normal(size=(20, 32)))                  # unrelated controls
    r = score_document(P, Q, Q, C, k=1)
    assert (r["z"] > 2).all()

def test_levels():
    assert level(3.1) == "addressed" and level(2) == "partial" and level(0) == "gap"
