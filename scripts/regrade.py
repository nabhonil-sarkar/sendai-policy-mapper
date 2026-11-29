"""Blind machine regrading of benchmark judgements with evidence-type labels.

  python scripts/regrade.py tasks           write blind grading batches (no scores, no old grades)
  python scripts/regrade.py merge RUN...    verify quotes, merge runs into bench/regraded_v2.csv
  python scripts/regrade.py report          summary tables

Labels: unrelated, background_or_mention, stated_objective, specified_action,
insufficient_context. Every label except unrelated / insufficient_context
must come with an exact quotation from the passage; quotes are checked
automatically (whitespace-normalised substring match).
"""
import csv, hashlib, json, random, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
OUT = Path("/tmp/grade")          # grader working dir, outside the repo
LABELS = ["unrelated", "background_or_mention", "stated_objective", "specified_action", "insufficient_context"]
NEEDS_QUOTE = {"background_or_mention", "stated_objective", "specified_action"}
GRADER_VERSION = "v2-evidence-type-2026-11-28"

# Test cases with clear expected answers. C01/C02 were specified by the project
# author; the rest were written by Claude and should be checked.
CALIBRATION = [
    ("C01", 2816, "T-b", {"stated_objective", "specified_action"}, "author"),
    ("C02", 2816, "T-a", {"unrelated", "background_or_mention"}, "author"),
    ("C03", 2984, "T-a", {"stated_objective", "specified_action"}, "claude"),
    ("C04", 2984, "T-c", {"unrelated", "insufficient_context"}, "claude"),
    ("C05", 159, "T-a", {"background_or_mention"}, "claude"),
    ("C06", 3217, "P3-30i", {"specified_action"}, "claude"),
    ("C07", 3217, "P3-30d", {"unrelated"}, "claude"),
    ("C08", 152, "P3-30d", {"background_or_mention"}, "claude"),
    ("C09", 238, "P3-30b", {"background_or_mention"}, "claude"),
    ("C10", 226, "P3-30b", {"stated_objective", "specified_action"}, "claude"),
    ("C11", 2843, "P4-33d", {"background_or_mention"}, "claude"),
    ("C12", 2789, "T-a", {"background_or_mention"}, "claude"),
]

INSTRUCTIONS = """You are grading what a passage from a national disaster plan says about one item of
the Sendai Framework for Disaster Risk Reduction. Judge each task on its own. You see
the full Sendai item and the full passage, nothing else. Choose exactly one label:

- unrelated: the passage is not about this Sendai item (it may be about a different item).
- background_or_mention: the passage refers to the item's topic only as context, history,
  statistics, a definition, a quotation of the Sendai Framework or another framework, or a
  passing mention. The plan does not set its own goal or action for it here.
- stated_objective: the plan sets its own goal, target, outcome, priority or strategy for
  this item, without saying concretely what will be done.
- specified_action: the plan names a concrete activity, programme or measure for this item
  (for example with a responsible agency, timeline, budget or indicator, though not
  necessarily all of these).
- insufficient_context: the passage is too fragmentary to judge (cut off mid-sentence before
  anything relevant, a lone heading, a table fragment).

Be strict about item specificity: a passage about affected people is not evidence for a
mortality item, and a passage about one hazard service is not evidence for another.
For background_or_mention, stated_objective and specified_action, copy an exact supporting
quotation from the passage (verbatim, in the passage's language, at most 40 words, the
shortest span that justifies the label). Quotes are checked by exact string match after
collapsing whitespace, so do not paraphrase, translate, fix typos or join separate fragments.
"""


def _norm(s):
    return re.sub(r"\s+", " ", s).strip()


def _load():
    P = [json.loads(l) for l in open(ROOT / "data" / "passages.jsonl", encoding="utf-8")]
    items = {i["id"]: i for i in json.load(open(ROOT / "data" / "framework_items.json", encoding="utf-8"))}
    src = __import__("yaml").safe_load(open(ROOT / "sources.yaml", encoding="utf-8"))
    titles = {d["id"]: d["title"] for d in src["documents"]}
    rows = list(csv.DictReader(open(BENCH / "labels.csv", encoding="utf-8")))
    return P, items, titles, rows


def judgements():
    P, items, titles, rows = _load()
    out = []
    for r in rows:
        doc, item = r["pair"].split("|")
        out.append({"key": f"{r['pair']}|{r['passage']}", "kind": "benchmark", "doc": doc, "item": item,
                    "passage": int(r["passage"]), "old_grade": r["grade"]})
    for cid, pidx, item, expect, by in CALIBRATION:
        out.append({"key": cid, "kind": "calibration", "doc": P[pidx]["doc_id"], "item": item,
                    "passage": pidx, "expected": sorted(expect), "expected_by": by})
    return out, P, items, titles


def tasks(nbatch=3):
    J, P, items, titles = judgements()
    OUT.mkdir(exist_ok=True)
    for run, seed in (("A", 1), ("B", 2)):
        order = J[:]
        random.Random(seed).shuffle(order)
        key = {}
        for n, j in enumerate(order):
            tid = f"{run}{n:03d}"
            key[tid] = j["key"]
            j.setdefault("_t", {})[run] = tid
        (BENCH / f"regrade_key_{run}.json").write_text(json.dumps(key, indent=0))
        size = -(-len(order) // nbatch)
        for b in range(nbatch):
            lines = [INSTRUCTIONS, "", "TASKS", ""]
            for j in order[b * size:(b + 1) * size]:
                it, p = items[j["item"]], P[j["passage"]]
                lines += [f"=== task {j['_t'][run]}",
                          f"Sendai item ({it['id']}, {it['short']}): {_norm(it['text'])}",
                          f"Plan: {titles[p['doc_id']]}",
                          f"Passage: {_norm(p['text'])}", ""]
            (OUT / f"batch_{run}{b}.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(J)} judgements x 2 runs -> {OUT}")


def merge(run_files):
    J, P, items, titles = judgements()
    bykey = {j["key"]: j for j in J}
    for f in run_files:
        run = Path(f).stem[-1]
        key = json.loads((BENCH / f"regrade_key_{run}.json").read_text())
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            g = json.loads(line)
            j = bykey[key[g["task"]]]
            lab, q = g["label"], (g.get("quote") or "").strip()
            ok = lab in LABELS and (lab not in NEEDS_QUOTE or (q and _norm(q) in _norm(P[j["passage"]]["text"])))
            j[run] = {"label": lab, "quote": q, "quote_verified": bool(q) and _norm(q) in _norm(P[j["passage"]]["text"]),
                      "valid": ok}
    fields = ["key", "kind", "doc", "plan", "item", "item_short", "item_text", "passage", "pdf_page", "pdf_page_end",
              "printed_page", "passage_text", "old_grade", "label_A", "quote_A", "quote_verified_A",
              "label_B", "quote_B", "quote_verified_B", "machine_label", "disagreement", "expected",
              "expected_by", "calibration_pass", "grader_version", "human_label", "human_notes"]
    with open(BENCH / "regraded_v2.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for j in J:
            p, it = P[j["passage"]], items[j["item"]]
            a, b = j.get("A", {}), j.get("B", {})
            la = a.get("label") if a.get("valid") else (a and "invalid_quote")
            lb = b.get("label") if b.get("valid") else (b and "invalid_quote")
            agree = la == lb and la not in (None, "invalid_quote")
            row = {"key": j["key"], "kind": j["kind"], "doc": j["doc"], "plan": titles[j["doc"]], "item": j["item"],
                   "item_short": it["short"], "item_text": _norm(it["text"]), "passage": j["passage"],
                   "pdf_page": p["page"], "pdf_page_end": p["page_end"],
                   "printed_page": p.get("page_label") or "", "passage_text": _norm(p["text"]),
                   "old_grade": j.get("old_grade", ""), "label_A": la or "", "quote_A": a.get("quote", ""),
                   "quote_verified_A": a.get("quote_verified", ""), "label_B": lb or "",
                   "quote_B": b.get("quote", ""), "quote_verified_B": b.get("quote_verified", ""),
                   "machine_label": la if agree else "uncertain", "disagreement": not agree,
                   "expected": "|".join(j.get("expected", [])), "expected_by": j.get("expected_by", ""),
                   "calibration_pass": "" if j["kind"] != "calibration" else
                       f"A:{la in j['expected']} B:{lb in j['expected']}",
                   "grader_version": GRADER_VERSION + " (claude-opus-5-5, two blind runs, shuffled order)",
                   "human_label": "", "human_notes": ""}
            w.writerow(row)
    print("wrote", BENCH / "regraded_v2.csv")


def report():
    rows = list(csv.DictReader(open(BENCH / "regraded_v2.csv", encoding="utf-8")))
    bench = [r for r in rows if r["kind"] == "benchmark"]
    cal = [r for r in rows if r["kind"] == "calibration"]
    print("benchmark judgements", len(bench))
    print("  run A", Counter(r["label_A"] for r in bench))
    print("  run B", Counter(r["label_B"] for r in bench))
    print("  agreed", sum(r["disagreement"] == "False" for r in bench), "| machine_label", Counter(r["machine_label"] for r in bench))
    print("  quotes verified A/B", sum(r["quote_verified_A"] == "True" for r in bench), sum(r["quote_verified_B"] == "True" for r in bench))
    print("  old grade vs agreed label", Counter((r["old_grade"], r["machine_label"]) for r in bench))
    print("calibration")
    for r in cal:
        print(f"  {r['key']} {r['item']:7s} p{r['passage']:>5s} expect {r['expected']:40s} A {r['label_A']:22s} B {r['label_B']:22s} {r['calibration_pass']} ({r['expected_by']})")


def systems():
    """Per-system retrieval metrics from the regraded labels, reported separately:
    topical relevance (mention, objective or action), specified action, and the
    share of judgements the two grader runs disagreed on."""
    rows = {r["key"]: r for r in csv.DictReader(open(BENCH / "regraded_v2.csv", encoding="utf-8"))}
    runs = json.load(open(BENCH / "runs.json"))
    REL = {"background_or_mention", "stated_objective", "specified_action"}
    out = {}
    for sysname, pairs in runs.items():
        m = Counter()
        for pair, top in pairs.items():
            labs = [rows[f"{pair}|{p}"]["machine_label"] for p in top[:3]]
            m["n"] += 1
            m["rel@1"] += labs[0] in REL
            m["act@1"] += labs[0] == "specified_action"
            m["rel_any3"] += any(l in REL for l in labs)
            m["act_any3"] += any(l == "specified_action" for l in labs)
            m["unc@1"] += labs[0] == "uncertain"
            r1 = rows[f"{pair}|{top[0]}"]
            m["bothrel@1"] += r1["label_A"] in REL and r1["label_B"] in REL
            m["unc3"] += sum(l == "uncertain" for l in labs)
            m["j3"] += len(labs)
        out[sysname] = m
        print(f"{sysname:18s} n={m['n']}  relevant by both runs@1 {m['bothrel@1']}/{m['n']}  same positive label@1 {m['rel@1']}/{m['n']}  action@1 {m['act@1']}/{m['n']}  "
              f"relevant in top3 {m['rel_any3']}/{m['n']}  action in top3 {m['act_any3']}/{m['n']}  "
              f"uncertain@1 {m['unc@1']}  uncertain in top3 {m['unc3']}/{m['j3']}")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"tasks": lambda: tasks(), "merge": lambda: merge(sys.argv[2:]), "report": report, "systems": systems}[cmd]()
