"""Second search for items ranked low within a plan.

  python scripts/second_search.py candidates   build candidate passages + blind grading batches
  python scripts/second_search.py merge        verify quotes, merge two runs -> bench/second_search.csv

Candidates for each (plan, low-ranked item): the top 3 passages of the two
embedding models combined by reciprocal-rank fusion, plus the top 3 passages of a
keyword search in the plan's language (keywords/keywords.json). Every candidate
is graded blind with the same evidence-type labels as scripts/regrade.py.
"""
import csv, json, math, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import regrade as R

OUT = Path("/tmp/grade2")
KW = json.load(open(ROOT / "src" / "sendai_mapper" / "keywords" / "keywords.json", encoding="utf-8"))
LANGS = {"id": ["id", "en"], "th": ["th", "en"]}          # other plans: English keywords
RANK = {"unrelated": 0, "insufficient_context": 0, "background_or_mention": 1,
        "stated_objective": 2, "specified_action": 3}


def _pattern(w):
    """Latin-script keywords match at a word start (whole word if 4 letters or
    fewer, e.g. "gis", "ict"); Thai has no word spaces, so it matches anywhere."""
    if re.search(r"[a-z]", w):
        return re.compile(r"\b" + re.escape(w) + (r"\b" if len(w) <= 4 else ""))
    return re.compile(re.escape(w))


def keyword_top(P, doc_ids, lang, item, k=3):
    idx = [i for i in doc_ids]
    texts = {i: P[i]["text"].lower() for i in idx}
    kws = [w for l in LANGS.get(lang, ["en"]) for w in KW[item].get(l, [])]
    pats = {w: _pattern(w) for w in kws}
    hits = {w: {i for i, t in texts.items() if pats[w].search(t)} for w in kws}
    N = len(idx)
    scored = []
    for i, t in texts.items():
        s = sum(math.log((N + 1) / (len(hits[w]) + 0.5)) for w in kws if i in hits[w])
        if s > 0:
            scored.append((s, i))
    scored.sort(reverse=True)
    return [i for _, i in scored[:k]]


def candidates():
    P, items, titles, _ = R._load()
    D = json.load(open(ROOT / "dashboard" / "data.json", encoding="utf-8"))
    e5 = json.load(open(ROOT / "data" / "scores.json"))["scores"]
    m3 = json.load(open(ROOT / "data" / "bge-m3" / "scores.json"))["scores"]
    prev = {r["key"]: r for r in csv.DictReader(open(ROOT / "bench" / "regraded_v2.csv", encoding="utf-8"))
            if r["kind"] == "benchmark"}
    lang = {d["id"]: d["language"] for c in D["countries"] for d in c["docs"]}
    by_doc = defaultdict(list)
    for i, p in enumerate(P):
        by_doc[p["doc_id"]].append(i)
    cands, reuse = [], 0
    for c in D["countries"]:
        row = D["cells"].get(c["code"])
        if not row:
            continue
        for item, v in row.items():
            if v["rel"] != "low":
                continue
            for d in c["docs"]:
                rrf = Counter()
                for run in (e5, m3):
                    for r, (pidx, _) in enumerate(run[d["id"]]["items"][item]["top"][:3]):
                        rrf[pidx] += 1 / (60 + r)
                emb = [p for p, _ in rrf.most_common(3)]
                kw = keyword_top(P, by_doc[d["id"]], lang[d["id"]], item)
                for pidx in dict.fromkeys(emb + kw):
                    key = f"{d['id']}|{item}|{pidx}"
                    src = "+".join(s for s, l in (("embedding", emb), ("keyword", kw)) if pidx in l)
                    cands.append({"key": key, "country": c["code"], "doc": d["id"], "item": item,
                                  "passage": pidx, "source": src, "prev": prev.get(key)})
                    reuse += key in prev
    (ROOT / "bench" / "second_search_candidates.json").write_text(json.dumps(
        [{k: v for k, v in c.items() if k != "prev"} for c in cands], indent=0))
    todo = [c for c in cands if not c["prev"]]
    print(f"{len(cands)} candidates, {reuse} already graded, {len(todo)} to grade; "
          f"sources {Counter(c['source'] for c in cands)}")
    OUT.mkdir(exist_ok=True)
    nb = -(-len(todo) // 80)
    for run, seed in (("A", 11), ("B", 12)):
        order = todo[:]
        random.Random(seed).shuffle(order)
        key = {f"{run}{n:04d}": j["key"] for n, j in enumerate(order)}
        (ROOT / "bench" / f"second_search_key_{run}.json").write_text(json.dumps(key, indent=0))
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
    cands = json.load(open(ROOT / "bench" / "second_search_candidates.json"))
    prev = {r["key"]: r for r in csv.DictReader(open(ROOT / "bench" / "regraded_v2.csv", encoding="utf-8"))
            if r["kind"] == "benchmark"}
    got = defaultdict(dict)
    for run in "AB":
        key = json.loads((ROOT / "bench" / f"second_search_key_{run}.json").read_text())
        for f in sorted(OUT.glob(f"out_{run}*.jsonl")):
            for line in open(f, encoding="utf-8"):
                if line.strip():
                    g = json.loads(line)
                    k = key[g["task"]]
                    text = R._norm(P[int(k.split("|")[2])]["text"])
                    q = (g.get("quote") or "").strip()
                    ver = bool(q) and R._norm(q) in text
                    lab = g["label"] if g["label"] in R.LABELS and (g["label"] not in R.NEEDS_QUOTE or ver) else "invalid_quote"
                    got[k][run] = (lab, q, ver)
    for k, r in prev.items():
        got.setdefault(k, {})
        if "A" not in got[k]:
            got[k]["A"] = (r["label_A"], r["quote_A"], r["quote_verified_A"] == "True")
            got[k]["B"] = (r["label_B"], r["quote_B"], r["quote_verified_B"] == "True")
    fields = ["country", "doc", "plan", "item", "item_short", "passage", "source", "pdf_page", "pdf_page_end",
              "printed_page", "passage_text", "label_A", "quote_A", "label_B", "quote_B", "machine_label",
              "disagreement", "grader_version", "human_label", "human_notes"]
    missing = 0
    with open(ROOT / "bench" / "second_search.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for c in cands:
            g = got.get(c["key"], {})
            if "A" not in g or "B" not in g:
                missing += 1
            (la, qa, _), (lb, qb, _) = g.get("A", ("", "", False)), g.get("B", ("", "", False))
            agree = la == lb and la not in ("", "invalid_quote")
            p = P[c["passage"]]
            w.writerow({"country": c["country"], "doc": c["doc"], "plan": titles[c["doc"]], "item": c["item"],
                        "item_short": items[c["item"]]["short"], "passage": c["passage"], "source": c["source"],
                        "pdf_page": p["page"], "pdf_page_end": p["page_end"], "printed_page": p.get("page_label") or "",
                        "passage_text": R._norm(p["text"]), "label_A": la, "quote_A": qa, "label_B": lb, "quote_B": qb,
                        "machine_label": la if agree else "uncertain", "disagreement": not agree,
                        "grader_version": R.GRADER_VERSION + " (claude-opus-5-5, two blind runs, shuffled order)",
                        "human_label": "", "human_notes": ""})
    print("wrote bench/second_search.csv; candidates missing a run:", missing)


if __name__ == "__main__":
    {"candidates": candidates, "merge": merge}[sys.argv[1]]()
