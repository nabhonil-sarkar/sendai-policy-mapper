"""Assemble dashboard/data.json from pipeline outputs in data/."""
import json, sys
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sendai_mapper.framework import PRIORITIES
from sendai_mapper.match import Z_ADDRESSED, Z_PARTIAL, level

SNIPPET = 340


# Second model whose within-plan ranking is averaged with the primary one.
SECOND = ROOT / "data" / "bge-m3" / "scores.json"


def _pct(run, cdocs, item_ids):
    z = {i: max(run["scores"][d["id"]]["items"][i]["z"] for d in cdocs) for i in item_ids}
    order = sorted(item_ids, key=lambda k: z[k])
    return {k: r / (len(order) - 1) for r, k in enumerate(order)}


def _lv(p):
    return "high" if p >= 2 / 3 else "medium" if p >= 1 / 3 else "low"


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

    cells = {}
    for c in countries:
        if not c["docs"]:
            continue
        row = {}
        for it in items:
            best = max((run["scores"][d["id"]]["items"][it["id"]] | {"doc": d["id"]} for d in c["docs"]), key=lambda r: r["z"])
            ev = []
            for pidx, sim in best["top"][:2]:
                p = passages[pidx]
                t = " ".join(p["text"].split())
                ev.append({"doc": p["doc_id"], "page": p["page"], "s": round(sim, 3),
                           "text": t[:SNIPPET] + ("…" if len(t) > SNIPPET else "")})
            row[it["id"]] = {"z": round(best["z"], 2), "lv": level(best["z"]), "doc": best["doc"], "ev": ev}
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
        cells[c["code"]] = row

    out.write_text(json.dumps({
        "meta": {"generated": date.today().isoformat(), "model": run["model"], "k": run["k"],
                 "model2": second["model"] if second else None,
                 "z_addressed": Z_ADDRESSED, "z_partial": Z_PARTIAL,
                 "framework_url": src["framework"]["url"]},
        "priorities": {str(k): v for k, v in PRIORITIES.items()},
        "items": [{k: it[k] for k in ("id", "kind", "priority", "para", "letter", "short", "text")} for it in items],
        "countries": countries, "cells": cells,
    }, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size/1e3:.0f} KB)")


if __name__ == "__main__":
    main()
