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


class OnnxEmbedder:
    """Generic ONNX sentence encoder (transformers.js / Xenova exports).

    pooling: "mean" (E5) or "cls" (BGE-M3). prefixes: E5 needs "query: "/"passage: ".
    """

    def __init__(self, model_dir: str | Path, name: str, pooling: str = "mean", prefixes: bool = True,
                 max_len: int = 512, batch: int = 16):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        onnx = _find(model_dir, ["model_quantized.onnx", "*.onnx"])
        tok = _find(model_dir, ["tokenizer.json", "*tokenizer*.json"])
        self.name = f"{name} ({onnx.name})"
        self.pooling, self.prefixes = pooling, prefixes
        self.tok = Tokenizer.from_file(str(tok))
        self.tok.enable_truncation(max_len)
        self.tok.enable_padding(pad_id=1, pad_token="<pad>")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.batch = batch

    def encode(self, texts: Sequence[str], kind: str) -> np.ndarray:
        texts = _prefix(texts, kind) if self.prefixes else list(texts)
        # Sort by length so padding is small; restore order at the end.
        order = np.argsort([len(t) for t in texts])
        out = None
        for s in range(0, len(texts), self.batch):
            idx = order[s:s + self.batch]
            enc = self.tok.encode_batch([texts[i] for i in idx])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feed)[0]           # (b, t, d)
            if self.pooling == "cls":
                pooled = hidden[:, 0]
            else:
                m = mask[..., None].astype(np.float32)
                pooled = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            if out is None:
                out = np.zeros((len(texts), hidden.shape[-1]), dtype=np.float32)
            out[idx] = pooled
        return _l2(out)


def OnnxE5Embedder(model_dir, **kw):
    return OnnxEmbedder(model_dir, "multilingual-e5-small", pooling="mean", prefixes=True, **kw)


def OnnxBgeM3Embedder(model_dir, **kw):
    return OnnxEmbedder(model_dir, "bge-m3", pooling="cls", prefixes=False, **kw)


class OnnxReranker:
    """Cross-encoder (bge-reranker-v2-m3): scores (query, passage) pairs jointly.

    Returns sigmoid(logit), a relevance probability in [0, 1].
    """

    def __init__(self, model_dir: str | Path, max_len: int = 512, batch: int = 16):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        onnx = _find(model_dir, ["model_quantized.onnx", "*.onnx"])
        self.name = f"bge-reranker-v2-m3 ({onnx.name})"
        self.tok = Tokenizer.from_file(str(_find(model_dir, ["tokenizer.json"])))
        self.tok.enable_truncation(max_len)
        self.tok.enable_padding(pad_id=1, pad_token="<pad>")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.batch = batch

    def score(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        order = np.argsort([len(q) + len(p) for q, p in pairs])
        out = np.zeros(len(pairs), dtype=np.float32)
        for s in range(0, len(pairs), self.batch):
            idx = order[s:s + self.batch]
            enc = self.tok.encode_batch([pairs[i] for i in idx])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            logits = self.sess.run(None, feed)[0].reshape(len(idx), -1)[:, 0]
            out[idx] = 1 / (1 + np.exp(-logits))
        return out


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
