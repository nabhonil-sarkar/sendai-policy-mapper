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


def main(data=ROOT / "data", out=ROOT / "dashboard" / "data.json"):
    src = yaml.safe_load(open(ROOT / "sources.yaml", encoding="utf-8"))
    run = json.load(open(data / "scores.json"))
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
        # Within-plan relative attention: percentile rank of z among this
        # country's items (language-neutral; see docs/METHOD.md).
        order = sorted(row, key=lambda k: row[k]["z"])
        n = len(order)
        for r, k in enumerate(order):
            pct = r / (n - 1)
            row[k]["pct"] = round(pct, 3)
            row[k]["rel"] = "high" if pct >= 2 / 3 else "medium" if pct >= 1 / 3 else "low"
        cells[c["code"]] = row

    out.write_text(json.dumps({
        "meta": {"generated": date.today().isoformat(), "model": run["model"], "k": run["k"],
                 "z_addressed": Z_ADDRESSED, "z_partial": Z_PARTIAL,
                 "framework_url": src["framework"]["url"]},
        "priorities": {str(k): v for k, v in PRIORITIES.items()},
        "items": [{k: it[k] for k in ("id", "kind", "priority", "para", "letter", "short", "text")} for it in items],
        "countries": countries, "cells": cells,
    }, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size/1e3:.0f} KB)")


if __name__ == "__main__":
    main()
