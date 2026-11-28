"""Heuristic tags for commitment language in a passage.

A passage that only describes a problem ("floods displaced 500,000 people")
and one that commits to action ("NADMA shall establish ... by 2025, indicator: ...")
can be equally similar to a Sendai item. These cues separate the two roughly.
They are lexical and incomplete, and a reader should treat them as a flag.

Status: EXPERIMENTAL, not used in the dashboard. On the graded benchmark
(bench/labels.csv), only 3 of 18 passages graded 2 ("specific action") carried
>= 2 cue types, versus 4 of 21 graded 1. At the ~60-word passage level the
cues (agency, timeline, budget columns) are usually split from the action text,
so the tags did not separate commitment from mention. A section-aware chunker
that keeps action-table rows together is the likely prerequisite.
"""
import re

CUES = {
    "en": {
        "obligation": r"\b(shall|must|will (?:be )?(?:establish|develop|strengthen|implement|ensure|provide|promote|conduct|review))\b",
        "target": r"(\btarget|\bby 20[2-5]\d|\bpercent|%|\btime ?frame|\b20[12]\d\s*[-\u2013]\s*20[2-5]\d\b|\bexpected outcome)",
        "indicator": r"\b(indicator|KPI|baseline|means of verification|milestone|outcome \d)",
        "budget": r"\b(budget|allocat\w*|funding|estimated cost|financ\w+ (?:source|mechanism))",
        "responsibility": r"\b(lead (?:agency|department|ministry)|co-lead|responsible (?:agency|agencies|ministry)|focal point|implementing agenc\w+|in charge of|in cooperation with|Ministry of|People.s Committee)",
    },
    "id": {
        "obligation": r"\b(wajib|harus|akan|melaksanakan|menetapkan)\b",
        "target": r"\b(target|sasaran|tahun 20[2-5]\d|persen|%)\b",
        "indicator": r"\b(indikator|capaian|baseline|tolok ukur)\b",
        "budget": r"\b(anggaran|pendanaan|pembiayaan|APBN|APBD)\b",
        "responsibility": r"\b(penanggung jawab|bertanggung jawab|instansi pelaksana|kementerian/lembaga|K/L)\b",
    },
    "th": {
        "obligation": r"(ต้อง|จะดำเนินการ|ให้หน่วยงาน)",
        "target": r"(เป้าหมาย|ภายในปี|ร้อยละ)",
        "indicator": r"(ตัวชี้วัด|ค่าเป้าหมาย)",
        "budget": r"(งบประมาณ|แหล่งเงิน)",
        "responsibility": r"(หน่วยงานรับผิดชอบ|หน่วยงานหลัก|หน่วยงานสนับสนุน)",
    },
}


def cues(text: str, lang: str) -> list[str]:
    table = CUES.get(lang.split("+")[-1] if lang not in CUES else lang, CUES["en"])
    found = [name for name, rx in table.items() if re.search(rx, text, re.I)]
    if lang != "en" and lang in CUES:  # bilingual or translated plans may carry English cues too
        found += [n for n, rx in CUES["en"].items() if n not in found and re.search(rx, text, re.I)]
    return found


def is_commitment(texts: list[str], lang: str, min_kinds: int = 2) -> bool:
    """True if any passage carries at least `min_kinds` distinct cue types."""
    return any(len(cues(t, lang)) >= min_kinds for t in texts)
