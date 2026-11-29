"""Held-out test: does a lower within-plan rank predict a lower chance that the
second search finds a documented objective or action?

  python scripts/heldout.py sample   freeze inputs, draw the sample, write blind batches
  python scripts/heldout.py merge    verify quotes, merge the two runs -> bench/heldout/heldout.csv
  python scripts/heldout.py report   counts by rank band and plan

Design (fixed before grading):
* Bands are the dashboard's relative-attention thirds (low / medium / high) per country.
* 6 plan-item pairs per band per plan (9 plans, AADMER kept separate), drawn at random
  with a fixed seed. Pairs used in the benchmark or as calibration cases are excluded.
* Every low-band pair had already been through the second search with exactly the same
  frozen keywords, instructions and candidate limit, so low-band pairs reuse those two
  runs; medium and high pairs are new and graded the same way (two blind runs,
  shuffled, quotes verified).
* Candidate limit: top 3 passages of the two embedding models (RRF) + top 3 keyword hits.
* Primary measure: share of pairs where both runs label at least one candidate
  stated_objective or specified_action (the two runs may differ between those two).
"""
import csv, hashlib, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import regrade as R
import second_search as S

H = ROOT / "bench" / "heldout"
OUT = Path("/tmp/grade3")
PER = 6
SEED = 20261129
OA = {"stated_objective", "specified_action"}


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def sample():
    H.mkdir(parents=True, exist_ok=True)
    freeze = {"keywords_sha256": _sha((ROOT / "src/sendai_mapper/keywords/keywords.json").read_bytes()),
              "instructions_sha256": _sha(R.INSTRUCTIONS.encode()), "grader_version": R.GRADER_VERSION,
              "per_band_per_plan": PER, "seed": SEED, "candidate_limit": "3 embedding (RRF of e5-small, bge-m3) + 3 keyword"}
    (H / "freeze.json").write_text(json.dumps(freeze, indent=1))
    P, items, titles, _ = R._load()
    D = json.load(open(ROOT / "dashboard" / "data.json", encoding="utf-8"))
    e5 = json.load(open(ROOT / "data" / "scores.json"))["scores"]
    m3 = json.load(open(ROOT / "data" / "bge-m3" / "scores.json"))["scores"]
    excl = {(p["doc"], p["item"]) for p in json.load(open(ROOT / "bench" / "pairs.json"))}
    excl |= {(P[pidx]["doc_id"], item) for _, pidx, item, _, _ in R.CALIBRATION}
    lang = {d["id"]: d["language"] for c in D["countries"] for d in c["docs"]}
    by_doc = defaultdict(list)
    for i, p in enumerate(P):
        by_doc[p["doc_id"]].append(i)
    rng = random.Random(SEED)
    pairs = []
    for c in D["countries"]:
        row = D["cells"].get(c["code"])
        if not row:
            continue
        for d in c["docs"]:
            for band in ("low", "medium", "high"):
                pool = sorted(k for k, v in row.items() if v["rel"] == band and (d["id"], k) not in excl)
                for item in rng.sample(pool, PER):
                    pairs.append({"country": c["code"], "doc": d["id"], "item": item, "band": band})
    cands = []
    for pr in pairs:
        rrf = Counter()
        for run in (e5, m3):
            for r, (pidx, _) in enumerate(run[pr["doc"]]["items"][pr["item"]]["top"][:3]):
                rrf[pidx] += 1 / (60 + r)
        emb = [p for p, _ in rrf.most_common(3)]
        kw = S.keyword_top(P, by_doc[pr["doc"]], lang[pr["doc"]], pr["item"])
        pr["kw_hits"] = len(kw)
        for pidx in dict.fromkeys(emb + kw):
            src = "+".join(s for s, l in (("embedding", emb), ("keyword", kw)) if pidx in l)
            cands.append(pr | {"passage": pidx, "source": src, "key": f"{pr['doc']}|{pr['item']}|{pidx}"})
    (H / "pairs.json").write_text(json.dumps(pairs, indent=0))
    (H / "candidates.json").write_text(json.dumps(cands, indent=0))
    prev = {c["key"] for c in json.load(open(ROOT / "bench" / "second_search_candidates.json"))}
    todo = [c for c in cands if c["key"] not in prev]
    low_new = [c for c in todo if c["band"] == "low"]
    print(f"{len(pairs)} pairs ({Counter(p['band'] for p in pairs)}), {len(cands)} candidates, "
          f"{len(cands) - len(todo)} reuse earlier grades, {len(todo)} to grade; low-band new: {len(low_new)}")
    OUT.mkdir(exist_ok=True)
    nb = max(1, -(-len(todo) // 80))
    for run, seed in (("A", 21), ("B", 22)):
        order = todo[:]
        random.Random(seed).shuffle(order)
        key = {f"{run}{n:04d}": j["key"] for n, j in enumerate(order)}
        (H / f"key_{run}.json").write_text(json.dumps(key, indent=0))
        inv = {v: k for k, v in key.items()}
        size = -(-len(order) // nb)
        for b in range(nb):
            lines = [R.INSTRUCTIONS, "", "TASKS", ""]
            for j in order[b * size:(b + 1) * size]:
                it, p = items[j["item"]], P[j["passage"]]
                lines += [f"=== task {inv[j['key']]}",
                          f"Sendai item ({it['id']}, {it['short']}): {R._norm(it['text'])}",
                          f"Plan: {titles[p['doc_id']]}", f"Passage: {R._norm(p['text'])}", ""]
            (OUT / f"batch_{run}{b}.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"{nb} batches per run in {OUT}")


def merge():
    P, items, titles, _ = R._load()
    cands = json.load(open(H / "candidates.json"))
    got = defaultdict(dict)
    for r in csv.DictReader(open(ROOT / "bench" / "second_search.csv", encoding="utf-8")):
        k = f"{r['doc']}|{r['item']}|{r['passage']}"
        got[k] = {"A": (r["label_A"], r["quote_A"]), "B": (r["label_B"], r["quote_B"]), "from": "second_search"}
    for run in "AB":
        key = json.loads((H / f"key_{run}.json").read_text())
        for f in sorted(OUT.glob(f"out_{run}*.jsonl")):
            for line in open(f, encoding="utf-8"):
                if line.strip():
                    g = json.loads(line)
                    k = key[g["task"]]
                    text = R._norm(P[int(k.split("|")[2])]["text"])
                    q = (g.get("quote") or "").strip()
                    ok = g["label"] in R.LABELS and (g["label"] not in R.NEEDS_QUOTE or (q and R._norm(q) in text))
                    got[k][run] = (g["label"] if ok else "invalid_quote", q)
                    got[k]["from"] = "heldout"
    fields = ["band", "country", "doc", "plan", "item", "item_short", "passage", "source", "kw_hits", "pdf_page",
              "printed_page", "passage_text", "label_A", "quote_A", "label_B", "quote_B", "graded_in",
              "human_label", "human_notes"]
    miss = 0
    with open(H / "heldout.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for c in cands:
            g = got.get(c["key"], {})
            miss += not ("A" in g and "B" in g)
            p = P[c["passage"]]
            w.writerow({"band": c["band"], "country": c["country"], "doc": c["doc"], "plan": titles[c["doc"]],
                        "item": c["item"], "item_short": items[c["item"]]["short"], "passage": c["passage"],
                        "source": c["source"], "kw_hits": c["kw_hits"], "pdf_page": p["page"],
                        "printed_page": p.get("page_label") or "", "passage_text": R._norm(p["text"]),
                        "label_A": g.get("A", ("", ""))[0], "quote_A": g.get("A", ("", ""))[1],
                        "label_B": g.get("B", ("", ""))[0], "quote_B": g.get("B", ("", ""))[1],
                        "graded_in": g.get("from", ""), "human_label": "", "human_notes": ""})
    print("wrote", H / "heldout.csv", "| candidates missing a run:", miss)


def summarise():
    rows = list(csv.DictReader(open(H / "heldout.csv", encoding="utf-8")))
    pair = defaultdict(list)
    for r in rows:
        pair[(r["band"], r["doc"], r["item"])].append(r)
    POS = OA | {"background_or_mention"}
    res = defaultdict(Counter)
    for (band, doc, item), rs in pair.items():
        reg = "regional" if doc == "ASEAN_AADMER" else "national"
        for scope in (reg, "all"):
            c = res[(band, scope)]
            c["pairs"] += 1
            c["oa_both"] += any(r["label_A"] in OA and r["label_B"] in OA for r in rs)
            c["oa_same"] += any(r["label_A"] == r["label_B"] and r["label_A"] in OA for r in rs)
            c["action_both"] += any(r["label_A"] == r["label_B"] == "specified_action" for r in rs)
            c["relevant_both"] += any(r["label_A"] in POS and r["label_B"] in POS for r in rs)
            c["no_kw"] += rs[0]["kw_hits"] == "0"
        res[(band, doc)]["pairs"] += 1
        res[(band, doc)]["oa_both"] += any(r["label_A"] in OA and r["label_B"] in OA for r in rs)
    return res


def report():
    res = summarise()
    for scope in ("all", "national", "regional"):
        print(scope)
        for band in ("low", "medium", "high"):
            c = res[(band, scope)]
            print(f"  {band:6s} pairs {c['pairs']:3d}  objective/action (both runs) {c['oa_both']:3d} "
                  f"({c['oa_both']/max(1,c['pairs']):.0%})  same label {c['oa_same']}  action {c['action_both']}  "
                  f"any relevant {c['relevant_both']}  no keyword match {c['no_kw']}")
    docs = sorted({k[1] for k in res if k[1] not in ("all", "national", "regional")})
    print("by plan (objective/action by both runs, of 6):")
    for d in docs:
        print(f"  {d:14s}", "  ".join(f"{b} {res[(b, d)]['oa_both']}" for b in ("low", "medium", "high")))


if __name__ == "__main__":
    {"sample": sample, "merge": merge, "report": report}[sys.argv[1]]()
