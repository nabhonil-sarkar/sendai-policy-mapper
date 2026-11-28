"""Command line pipeline.

    python -m sendai_mapper.cli run --pdfs <dir> --model <onnx dir> --out data/

Stages (each writes to --out):
  1. identify   which PDF is which source            -> manifest.json
  2. extract    pages -> passages                    -> passages.jsonl
  3. framework  Sendai PDF -> targets and actions    -> framework_items.json
  4. embed      items and passages                   -> embeddings.npz
  5. score      top-k similarity per doc x item      -> scores.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .framework import parse_framework, PRIORITIES
from .controls import CONTROL_QUERIES
from .match import score_document, score_document_rerank
from .pdftext import chunk_pages, printed_page_labels, read_pages
from .sources import identify, load_sources


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = load_sources(args.sources)

    t0 = time.time()
    found = identify(args.pdfs, src)
    manifest = {sid: {"file": p.name, "sha256": sha256(p)} for sid, p in found.items()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    missing = [d["id"] for d in [src["framework"], *src["documents"]] if d["id"] not in found]
    print(f"identified {len(found)} PDFs; missing: {missing or 'none'}")
    if "sendai" not in found:
        raise SystemExit("Sendai Framework PDF not found")

    sendai_pages = read_pages(found["sendai"])
    items = parse_framework("\n".join(sendai_pages))
    (out / "framework_items.json").write_text(json.dumps([i.to_dict() for i in items], indent=2, ensure_ascii=False))
    print(f"framework items: {len(items)}")

    passages = []
    for d in src["documents"]:
        if d["id"] not in found:
            continue
        pages = read_pages(found[d["id"]])
        ps = chunk_pages(d["id"], pages, target_words=args.words, max_words=int(args.words * 1.6), min_words=20)
        labels = printed_page_labels(found[d["id"]])
        for p in ps:
            p.page_label, p.page_end_label = labels[p.page - 1], labels[p.page_end - 1]
        manifest[d["id"]].update(pages=len(pages), passages=len(ps))
        passages.extend(ps)
        print(f"{d['id']:14s} {len(pages):4d} pages {len(ps):5d} passages")
    with open(out / "passages.jsonl", "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p.to_dict() | {"page_label": p.page_label, "page_end_label": p.page_end_label},
                               ensure_ascii=False) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if args.extract_only:
        return

    from .embed import OnnxBgeM3Embedder, OnnxE5Embedder, OnnxReranker, SentenceTransformerEmbedder
    emb = {"st": lambda: SentenceTransformerEmbedder(), "e5": lambda: OnnxE5Embedder(args.model),
           "bge-m3": lambda: OnnxBgeM3Embedder(args.model)}[args.backend]()
    reranker = OnnxReranker(args.reranker) if args.reranker else None
    # Only national/local actions and targets are scored (see framework.py).
    items = [i for i in items if i.level != "global_regional"]
    # Query text = hand-written label + full item text (see docs/METHOD.md).
    texts = {"en": ([f"{i.short}. {i.text}" for i in items], list(CONTROL_QUERIES))}
    for lang in ("id", "th"):
        qs = json.loads((Path(__file__).parent / "queries" / f"{lang}.json").read_text(encoding="utf-8"))
        texts[lang] = ([qs["items"][i.id] for i in items], qs["controls"])
    query_sets = {k: (emb.encode(q, "query"), emb.encode(c, "query")) for k, (q, c) in texts.items()}
    P = emb.encode([p.text for p in passages], "passage")
    doc_ids = np.array([p.doc_id for p in passages])
    np.savez_compressed(out / "embeddings.npz", P=P, doc_ids=doc_ids,
                        **{f"Q_{k}": v[0] for k, v in query_sets.items()},
                        **{f"C_{k}": v[1] for k, v in query_sets.items()})
    print(f"embedded {len(items)} items and {len(passages)} passages with {emb.name} in {time.time()-t0:.0f}s")

    scores = {}
    for d in src["documents"]:
        mask = doc_ids == d["id"]
        if not mask.any():
            continue
        lang = d["language"] if d["language"] in query_sets else "en"
        Q, C = query_sets[lang]
        local = np.flatnonzero(mask)
        if reranker:
            r = score_document_rerank(P[mask], [passages[i].text for i in local], Q, texts[lang][0],
                                      C, texts[lang][1], reranker, k=args.k, n=args.rerank_n)
            print(f"  reranked {d['id']} ({time.time()-t0:.0f}s)", flush=True)
        else:
            r = score_document(P[mask], Q, Q, C, k=args.k)
        scores[d["id"]] = {
            "query_language": lang,
            "null_mean": round(r["null_mean"], 5), "null_sd": round(r["null_sd"], 5),
            "items": {it.id: {"score": round(float(r["score"][j]), 5), "z": round(float(r["z"][j]), 3),
                              "top": [[int(local[r["idx"][j, q]]), round(float(r["sims"][j, q]), 5)]
                                      for q in range(r["idx"].shape[1])]}
                      for j, it in enumerate(items)},
        }
    model = emb.name + (f" + {reranker.name} (top {args.rerank_n})" if reranker else "")
    (out / "scores.json").write_text(json.dumps({"model": model, "k": args.k, "reranked": bool(reranker), "scores": scores}))
    print("done")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sendai_mapper")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--pdfs", required=True)
    r.add_argument("--model", default="models/multilingual-e5-small")
    r.add_argument("--backend", choices=["e5", "bge-m3", "st"], default="e5")
    r.add_argument("--reranker", default=None, help="folder with bge-reranker-v2-m3 ONNX + tokenizer.json")
    r.add_argument("--rerank-n", type=int, default=20, help="candidates per item passed to the reranker")
    r.add_argument("--sources", default="sources.yaml")
    r.add_argument("--out", default="data")
    r.add_argument("--k", type=int, default=3)
    r.add_argument("--words", type=int, default=60, help="target passage length in words")
    r.add_argument("--extract-only", action="store_true", help="stop after writing passages.jsonl")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a)


if __name__ == "__main__":
    main()
