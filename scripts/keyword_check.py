"""Keyword-anchored retrieval check.

For a handful of Sendai items with an unambiguous English keyword, treat
passages that contain the keyword as (weak) positives and measure how often
the embedding ranking puts a positive in the top 3 of that document.
Only documents that contain at least one positive count. This checks
specificity (does the model find *the* insurance passage, not just a DRR
passage), not coverage.
"""
import json, re, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sendai_mapper.embed import OnnxE5Embedder
from sendai_mapper.pdftext import chunk_pages, read_pages
from sendai_mapper.sources import identify, load_sources
from sendai_mapper.framework import parse_framework

ANCHORS = {
    "P3-30b": r"insurance", "P3-30q": r"touris", "P3-30d": r"heritage", "P4-33n": r"mortality|death toll|fatalit",
    "P3-30h": r"building code", "P4-33b": r"early warning", "P1-24i": r"indigenous|traditional knowledge|local knowledge",
    "P3-30l": r"displace|migra|mobility", "P4-33o": r"psychosocial|mental health", "P3-30p": r"livestock|seed",
    "P2-27i": r"parliament|legislat", "P1-24l": r"curricul|school", "P4-33h": r"drill|simulation exercise",
    "P3-30i": r"health (?:system|facilit|sector)", "P1-24d": r"loss(?:es)? (?:data|database)|damage and loss",
    "P3-30n": r"ecosystem|mangrove", "P2-27h": r"local government|local authorit", "P1-24f": r"\bGIS\b|satellite|remote sensing",
}
ENGLISH = ["PHL_NDRRMP", "VNM_NDMP", "MYS_NDRRP", "MMR_MAPDRR", "ASEAN_AADMER"]


def main(pdfs, model, configs):
    src = load_sources("sources.yaml")
    found = identify(pdfs, src)
    items = {i.id: i for i in parse_framework("\n".join(read_pages(found["sendai"])))}
    pages = {d: read_pages(found[d]) for d in ENGLISH}
    emb = OnnxE5Embedder(model)
    for size in configs["sizes"]:
        ps = [p for d in ENGLISH for p in chunk_pages(d, pages[d], target_words=size, max_words=int(size * 1.6), min_words=min(25, size // 3))]
        P = emb.encode([p.text for p in ps], "passage")
        doc = np.array([p.doc_id for p in ps])
        for qmode in configs["queries"]:
            qt = [items[k].text if qmode == "full" else f"{items[k].short}. {items[k].text}" if qmode == "short+full" else items[k].short for k in ANCHORS]
            Q = emb.encode(qt, "query")
            Qall = emb.encode([i.text for i in items.values()], "query")
            for centre in configs["centre"]:
                S = Q @ P.T
                if centre:
                    S = S - (Qall @ P.T).mean(0, keepdims=True)
                hits = tot = 0
                for j, (k, rx) in enumerate(ANCHORS.items()):
                    pos = np.array([bool(re.search(rx, p.text, re.I)) for p in ps])
                    for d in ENGLISH:
                        m = doc == d
                        if not pos[m].any():
                            continue
                        loc = np.flatnonzero(m)
                        top = loc[np.argsort(-S[j, loc])[:3]]
                        hits += pos[top].any(); tot += 1
                base = np.mean([np.mean([bool(re.search(rx, p.text, re.I)) for p in ps]) for rx in ANCHORS.values()])
                print(f"size={size:3d} query={qmode:10s} centre={centre!s:5s} hit@3={hits/tot:.2f} (n={tot}, avg positive rate {base:.2f})", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], {"sizes": [60, 100, 160], "queries": ["full", "short", "short+full"], "centre": [False, True]})
