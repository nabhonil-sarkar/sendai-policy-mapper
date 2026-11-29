"""Assemble dashboard/data.json from pipeline outputs in data/."""
import json, sys
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sendai_mapper.framework import PRIORITIES
from sendai_mapper.match import Z_ADDRESSED, Z_PARTIAL, level


# Second model whose within-plan ranking is averaged with the primary one.
SECOND = ROOT / "data" / "bge-m3" / "scores.json"


def _pct(run, cdocs, item_ids):
    z = {i: max(run["scores"][d["id"]]["items"][i]["z"] for d in cdocs) for i in item_ids}
    order = sorted(item_ids, key=lambda k: z[k])
    return {k: r / (len(order) - 1) for r, k in enumerate(order)}


def _lv(p):
    return "high" if p >= 2 / 3 else "medium" if p >= 1 / 3 else "low"


RANK = {"specified_action": 3, "stated_objective": 2, "background_or_mention": 1}


POS = {"background_or_mention": 1, "stated_objective": 2, "specified_action": 3}
KW_LANGS = {"id": ["Indonesian", "English"], "th": ["Thai", "English"]}


def kw_languages(doc_lang):
    if doc_lang in KW_LANGS:
        return KW_LANGS[doc_lang]
    if doc_lang.startswith("lo"):
        return ["English only (the plan is bilingual Lao and English; Lao text was not searched)"]
    return ["English"]


def second_search(path=ROOT / "bench" / "second_search.csv"):
    """Evidence per (country, item) from the second search, using both grading runs.

    A passage counts when both runs gave it a positive label. If they agree on the
    label it is shown with that label; if both are positive but differ (for
    example objective versus action) it is shown with both labels. Passages where
    only one run found relevance are not shown. Original labels are not changed.
    """
    import csv
    from collections import defaultdict
    if not path.exists():
        return {}
    cells = defaultdict(list)
    for r in csv.DictReader(open(path, encoding="utf-8")):
        cells[(r["country"], r["item"])].append(r)
    out = {}
    for k, rs in cells.items():
        both = [r for r in rs if r["label_A"] in POS and r["label_B"] in POS]
        both.sort(key=lambda r: (-min(POS[r["label_A"]], POS[r["label_B"]]),
                                 -max(POS[r["label_A"]], POS[r["label_B"]]),
                                 r["label_A"] != r["label_B"], r["source"] == "keyword"))
        out[k] = {"n": len(rs),
                  "unc": sum(r["machine_label"] == "uncertain" for r in rs),
                  "rel_split": sum((r["label_A"] in POS) != (r["label_B"] in POS) for r in rs),
                  "kw": sum("keyword" in r["source"] for r in rs),
                  "docs": sorted({r["doc"] for r in rs}),
                  "best": [{"p": int(r["passage"]), "labels": sorted({r["label_A"], r["label_B"]}, key=lambda l: -POS[l]),
                            "quote": r["quote_A"] if r["quote_A"] else r["quote_B"], "src": r["source"]}
                           for r in both[:2]]}
    return out


def heldout():
    """Held-out rank-band test (scripts/heldout.py): pairs per band and pairs where
    both grading runs found a stated objective or specified action."""
    if not (ROOT / "bench" / "heldout" / "heldout.csv").exists():
        return None
    sys.path.insert(0, str(ROOT / "scripts"))
    import heldout as H
    res = H.summarise()
    return {scope: {b: {"n": res[(b, scope)]["pairs"], "oa": res[(b, scope)]["oa_both"],
                        "action": res[(b, scope)]["action_both"], "rel": res[(b, scope)]["relevant_both"],
                        "no_kw": res[(b, scope)]["no_kw"]} for b in ("low", "medium", "high")}
            for scope in ("all", "national", "regional")}


def evaluation():
    sys.path.insert(0, str(ROOT / "scripts"))
    import io, contextlib, regrade
    with contextlib.redirect_stdout(io.StringIO()):
        m = regrade.systems()
    import csv
    rows = [r for r in csv.DictReader(open(ROOT / "bench" / "regraded_v2.csv", encoding="utf-8")) if r["kind"] == "benchmark"]
    cal = [r for r in csv.DictReader(open(ROOT / "bench" / "regraded_v2.csv", encoding="utf-8")) if r["kind"] == "calibration"]
    return {"systems": {k: dict(v) for k, v in m.items()},
            "judgements": len(rows), "disagree": sum(r["disagreement"] == "True" for r in rows),
            "calibration": len(cal), "calibration_pass": sum(r["calibration_pass"] == "A:True B:True" for r in cal)}


def main(data=ROOT / "data", out=ROOT / "dashboard" / "data.json"):
    src = yaml.safe_load(open(ROOT / "sources.yaml", encoding="utf-8"))
    run = json.load(open(data / "scores.json"))
    second = json.load(open(SECOND)) if SECOND.exists() else None
    manifest = json.load(open(data / "manifest.json"))
    items = [i for i in json.load(open(data / "framework_items.json", encoding="utf-8")) if i["level"] != "global_regional"]
    passages = [json.loads(l) for l in open(data / "passages.jsonl", encoding="utf-8")]

    docs = {d["id"]: d for d in src["documents"]}
    countries = []
    for code, name in src["countries"].items():
        cdocs = [d for d in src["documents"] if d["country"] == code and d["id"] in run["scores"]]
        nd = next((n for n in src.get("no_document", []) if n["country"] == code), None)
        countries.append({
            "code": code, "name": name, "regional": code == "ASEAN",
            "docs": [{"id": d["id"], "title": d["title"], "period": str(d["period"]), "language": d["language"],
                      "url": d["url"], "pages": manifest[d["id"]].get("pages"),
                      "passages": manifest[d["id"]].get("passages"), "note": d.get("note")} for d in cdocs],
            "note": nd["note"] if nd else None,
        })

    ss = second_search()
    cells, used = {}, set()
    for c in countries:
        if not c["docs"]:
            continue
        row = {}
        for it in items:
            per = [run["scores"][d["id"]]["items"][it["id"]] | {"doc": d["id"]} for d in c["docs"]]
            best = max(per, key=lambda r: r["z"])
            for r in per:
                for pidx, _ in r["top"][:2]:
                    used.add(pidx)
            row[it["id"]] = {"z": round(best["z"], 2), "lv": level(best["z"]), "doc": best["doc"],
                             "ev": [[pidx, round(sim, 3)] for pidx, sim in best["top"][:2]]}
            if len(per) > 1:   # keep each plan's own result so they stay distinguishable
                row[it["id"]]["by_doc"] = [{"doc": r["doc"], "z": round(r["z"], 2),
                                            "ev": [[pidx, round(sim, 3)] for pidx, sim in r["top"][:2]]}
                                           for r in per]
        # Within-plan relative attention (language-neutral; see docs/METHOD.md).
        # With a second model, each item's percentile is the mean of the two
        # models' percentiles, re-ranked; `agree` says whether both models put
        # the item in the same third on their own.
        ids = [it["id"] for it in items]
        pa = _pct(run, c["docs"], ids)
        pb = _pct(second, c["docs"], ids) if second else pa
        mean = {k: (pa[k] + pb[k]) / 2 for k in ids}
        order = sorted(ids, key=lambda k: mean[k])
        for r, k in enumerate(order):
            pct = r / (len(order) - 1)
            row[k].update(pct=round(pct, 3), rel=_lv(pct), agree=_lv(pa[k]) == _lv(pb[k]),
                          pa=round(pa[k], 2), pb=round(pb[k], 2))
        for k in ids:
            if (c["code"], k) in ss:
                row[k]["ss"] = ss[(c["code"], k)] | {"langs": {d["id"]: kw_languages(d["language"]) for d in c["docs"]}}
                used.update(b["p"] for b in ss[(c["code"], k)]["best"])
        cells[c["code"]] = row

    out.write_text(json.dumps({
        "meta": {"generated": date.today().isoformat(), "model": run["model"], "k": run["k"],
                 "model2": second["model"] if second else None,
                 "z_addressed": Z_ADDRESSED, "z_partial": Z_PARTIAL,
                 "framework_url": src["framework"]["url"], "eval": evaluation(), "heldout": heldout()},
        "priorities": {str(k): v for k, v in PRIORITIES.items()},
        "items": [{k: it[k] for k in ("id", "kind", "priority", "para", "letter", "short", "text")} for it in items],
        "countries": countries, "cells": cells,
        # Full passage text, keyed by line number in data/passages.jsonl. Pages are
        # 1-based PDF page indexes; *_label is the number printed on that page, if read.
        "passages": {str(i): {"doc": passages[i]["doc_id"], "page": passages[i]["page"],
                              "page_end": passages[i]["page_end"], "label": passages[i].get("page_label"),
                              "label_end": passages[i].get("page_end_label"),
                              "text": " ".join(passages[i]["text"].split())} for i in sorted(used)},
    }, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size/1e3:.0f} KB)")


if __name__ == "__main__":
    main()
