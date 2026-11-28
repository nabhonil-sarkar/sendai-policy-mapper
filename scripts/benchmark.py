"""Graded retrieval benchmark on the English-language plans.

    python scripts/benchmark.py pairs                 # sample (doc, item) pairs -> bench/pairs.json
    python scripts/benchmark.py pool <run_dir> <tag>   # add a system's top-3 to the pool
    python scripts/benchmark.py todo                  # print pooled passages still ungraded
    python scripts/benchmark.py score                 # P@1, P@3, nDCG@3 per system

Grades (bench/labels.csv): 0 = not about the item, 1 = relevant (discusses the
item's subject), 2 = specific (states an action/commitment matching the item).
"""
import csv, json, math, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "bench"
DOCS = ["PHL_NDRRMP", "VNM_NDMP", "MYS_NDRRP", "MMR_MAPDRR", "LAO_NSDRR", "ASEAN_AADMER"]


def pairs():
    items = [i["id"] for i in json.load(open(ROOT / "data/framework_items.json")) if i["level"] != "global_regional"]
    rnd = random.Random(2026)
    out = [{"pair": f"{d}|{it}", "doc": d, "item": it} for d in DOCS for it in rnd.sample(items, 4)]
    (B / "pairs.json").write_text(json.dumps(out, indent=1))
    print(len(out), "pairs")


def pool(run, tag):
    sc = json.load(open(Path(run) / "scores.json"))["scores"]
    P = json.loads((B / "pairs.json").read_text())
    path = B / "runs.json"
    runs = json.loads(path.read_text()) if path.exists() else {}
    runs[tag] = {p["pair"]: [t[0] for t in sc[p["doc"]]["items"][p["item"]]["top"][:3]] for p in P}
    path.write_text(json.dumps(runs, indent=1))
    print("pooled", tag)


def labels():
    f = B / "labels.csv"
    if not f.exists():
        return {}
    return {(r["pair"], int(r["passage"])): int(r["grade"]) for r in csv.DictReader(open(f, encoding="utf-8"))}


def todo():
    runs = json.loads((B / "runs.json").read_text())
    L = labels()
    items = {i["id"]: i for i in json.load(open(ROOT / "data/framework_items.json"))}
    ps = [json.loads(l) for l in open(ROOT / "data/passages.jsonl", encoding="utf-8")]
    for p in json.loads((B / "pairs.json").read_text()):
        need = sorted({i for r in runs.values() for i in r[p["pair"]]} - {k[1] for k in L if k[0] == p["pair"]})
        if need:
            print(f"\n## {p['pair']} :: {items[p['item']]['short']}")
            for i in need:
                print(f"[{i}] {' '.join(ps[i]['text'].split())[:420]}")


def score():
    runs = json.loads((B / "runs.json").read_text())
    L = labels()
    for tag, r in runs.items():
        p1 = p3 = nd = n = 0
        missing = 0
        for pair, top in r.items():
            g = [L.get((pair, i)) for i in top]
            if None in g:
                missing += 1
                continue
            n += 1
            p1 += g[0] >= 1
            p3 += sum(x >= 1 for x in g) / 3
            dcg = sum((2 ** x - 1) / math.log2(k + 2) for k, x in enumerate(g))
            ideal_pool = sorted([L[(pair, i)] for (pp, i) in L if pp == pair], reverse=True)[:3]
            idcg = sum((2 ** x - 1) / math.log2(k + 2) for k, x in enumerate(ideal_pool)) or 1
            nd += dcg / idcg
        print(f"{tag:22s} n={n:2d}  P@1 {p1/n:.2f}  P@3 {p3/n:.2f}  nDCG@3 {nd/n:.2f}" + (f"  ({missing} ungraded)" if missing else ""))


if __name__ == "__main__":
    {"pairs": pairs, "pool": lambda: pool(sys.argv[2], sys.argv[3]), "todo": todo, "score": score}[sys.argv[1]]()
