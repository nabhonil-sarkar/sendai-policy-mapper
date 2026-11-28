"""Sentence embeddings.

Default backend: multilingual-e5-small exported to ONNX (Xenova/multilingual-e5-small),
run with onnxruntime + tokenizers. No PyTorch needed, runs on a laptop CPU.
If `sentence-transformers` is installed, `SentenceTransformerEmbedder` gives
identical-in-spirit results from `intfloat/multilingual-e5-small`.

E5 models expect "query: " / "passage: " prefixes. Sendai items are queries,
plan passages are passages.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

import numpy as np


class Embedder(Protocol):
    name: str
    def encode(self, texts: Sequence[str], kind: str) -> np.ndarray: ...


def _prefix(texts: Sequence[str], kind: str) -> list[str]:
    if kind not in {"query", "passage"}:
        raise ValueError(kind)
    return [f"{kind}: {t}" for t in texts]


class OnnxE5Embedder:
    def __init__(self, model_dir: str | Path, max_len: int = 512, batch: int = 16):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        onnx = _find(model_dir, ["model_quantized.onnx", "*.onnx"])
        tok = _find(model_dir, ["tokenizer.json", "*tokenizer*.json"])
        self.name = f"multilingual-e5-small ({onnx.name})"
        self.tok = Tokenizer.from_file(str(tok))
        self.tok.enable_truncation(max_len)
        self.tok.enable_padding(pad_id=1, pad_token="<pad>")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.batch = batch

    def encode(self, texts: Sequence[str], kind: str) -> np.ndarray:
        texts = _prefix(texts, kind)
        # Sort by length so padding is small; restore order at the end.
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for s in range(0, len(texts), self.batch):
            idx = order[s:s + self.batch]
            enc = self.tok.encode_batch([texts[i] for i in idx])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feed)[0]           # (b, t, 384)
            m = mask[..., None].astype(np.float32)
            pooled = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            out[idx] = pooled
        return _l2(out)


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "intfloat/multilingual-e5-small"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)
        self.name = model

    def encode(self, texts: Sequence[str], kind: str) -> np.ndarray:
        v = self.model.encode(_prefix(texts, kind), batch_size=32, normalize_embeddings=True,
                              show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)


def _l2(v: np.ndarray) -> np.ndarray:
    return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)


def _find(d: Path, patterns: list[str]) -> Path:
    for p in patterns:
        hits = sorted(d.glob(p))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"none of {patterns} in {d}")
