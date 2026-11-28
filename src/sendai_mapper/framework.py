"""Parse the Sendai Framework text into scoreable items.

Items kept:
  * the seven global targets (paragraph 18, (a)-(g));
  * the national and local actions under each of the four priorities
    (paragraphs 24, 27, 30 and 33, lettered sub-items).
Global and regional actions (25, 28, 31, 34) are parsed too but flagged
`level="global_regional"`; the dashboard focuses on national/local items
because those are what a national plan is expected to address.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

PRIORITIES = {
    1: "Understanding disaster risk",
    2: "Strengthening disaster risk governance to manage disaster risk",
    3: "Investing in disaster risk reduction for resilience",
    4: "Enhancing disaster preparedness for effective response and to "
       "“Build Back Better” in recovery, rehabilitation and reconstruction",
}
# paragraph number -> (priority, level)
ACTION_PARAS = {
    24: (1, "national_local"), 25: (1, "global_regional"),
    27: (2, "national_local"), 28: (2, "global_regional"),
    30: (3, "national_local"), 31: (3, "global_regional"),
    33: (4, "national_local"), 34: (4, "global_regional"),
}
TARGET_PARA = 18
TARGET_NAMES = {
    "a": "Reduce disaster mortality",
    "b": "Reduce number of affected people",
    "c": "Reduce direct economic loss",
    "d": "Reduce damage to critical infrastructure and basic services",
    "e": "More countries with national and local DRR strategies by 2020",
    "f": "Enhance international cooperation with developing countries",
    "g": "Increase availability of multi-hazard early warning and risk information",
}

# Hand-written labels for national/local actions (paraphrased from the text).
SHORT = {
    "P1-24a": "Collect, manage and disseminate risk data",
    "P1-24b": "Baselines and periodic risk assessment",
    "P1-24c": "Risk maps and location-based risk information",
    "P1-24d": "Record and account for disaster losses",
    "P1-24e": "Open access to risk and loss data",
    "P1-24f": "Real-time data, GIS, space and ICT",
    "P1-24g": "Train officials, communities and volunteers",
    "P1-24h": "Science-policy interface",
    "P1-24i": "Traditional, indigenous and local knowledge",
    "P1-24j": "Technical and scientific capacity, risk models",
    "P1-24k": "Research and innovation investment",
    "P1-24l": "DRR in formal and non-formal education",
    "P1-24m": "Public awareness campaigns",
    "P1-24n": "Apply risk information in DRR policy",
    "P1-24o": "Community-level risk communication",
    "P2-27a": "Mainstream DRR across sectors and laws",
    "P2-27b": "National and local DRR strategies with targets",
    "P2-27c": "Assess DRM capacity",
    "P2-27d": "Compliance with safety laws, land use, building",
    "P2-27e": "Monitor and publicly report on plans",
    "P2-27f": "Community roles in DRM institutions",
    "P2-27g": "National and local DRR platforms, focal point",
    "P2-27h": "Empower local authorities",
    "P2-27i": "Parliamentarians, legislation and budgets",
    "P2-27j": "Quality standards and certification",
    "P2-27k": "Settlements in risk-prone zones, relocation",
    "P3-30a": "Allocate finance and resources for DRR",
    "P3-30b": "Risk transfer, insurance, financial protection",
    "P3-30c": "Resilient investment, schools and hospitals",
    "P3-30d": "Protect cultural heritage",
    "P3-30e": "Resilient workplaces",
    "P3-30f": "Risk in land-use and urban planning",
    "P3-30g": "Risk in rural, river and coastal planning",
    "P3-30h": "Building codes and standards",
    "P3-30i": "Resilient health systems",
    "P3-30j": "Inclusive policies and social safety nets",
    "P3-30k": "People with chronic disease",
    "P3-30l": "Disaster-induced human mobility",
    "P3-30m": "DRR in financial and fiscal instruments",
    "P3-30n": "Ecosystem-based DRR",
    "P3-30o": "Business resilience and supply chains",
    "P3-30p": "Protect livelihoods, livestock and seeds",
    "P3-30q": "DRM in tourism",
    "P4-33a": "Preparedness and contingency plans",
    "P4-33b": "Multi-hazard early warning systems",
    "P4-33c": "Resilient critical infrastructure",
    "P4-33d": "Community centres and stockpiles",
    "P4-33e": "Relief coordination and funding",
    "P4-33f": "Train response workforce and volunteers",
    "P4-33g": "Continuity of operations and basic services",
    "P4-33h": "Drills, exercises and evacuation",
    "P4-33i": "Multi-stakeholder post-disaster cooperation",
    "P4-33j": "Build Back Better in recovery",
    "P4-33k": "Reconstruction guidance",
    "P4-33l": "Relocate public facilities out of risk",
    "P4-33m": "Local evacuation capacity",
    "P4-33n": "Disaster mortality registry",
    "P4-33o": "Psychosocial and mental health support",
    "P4-33p": "Laws on international relief (IDRL)",
}

_PARA_START = re.compile(r"(?:^|\s)(\d{1,2})\.\s+(?=[A-Z“\"])")
_ITEM_START = re.compile(r"(?:^|\s)\(([a-z])\)\s+")


@dataclass
class FrameworkItem:
    id: str           # e.g. "P1-24a", "T-a"
    kind: str         # "target" | "action"
    priority: int | None
    level: str        # "target" | "national_local" | "global_regional"
    para: int
    letter: str
    text: str
    short: str        # compact label for the dashboard

    def to_dict(self) -> dict:
        return asdict(self)


def split_paragraphs(full_text: str) -> dict[int, str]:
    """Split the framework body into numbered paragraphs.

    Numbered paragraphs in the Sendai text run 1..50 in order; we accept a
    paragraph start only when its number is the next expected one, which
    rejects stray numbers inside sentences and page numbers.
    """
    paras: dict[int, str] = {}
    expected = 1
    last_pos, last_num = None, None
    for m in _PARA_START.finditer(full_text):
        n = int(m.group(1))
        if n != expected:
            continue
        if last_num is not None:
            paras[last_num] = full_text[last_pos:m.start()].strip()
        last_num, last_pos = n, m.end()
        expected += 1
    if last_num is not None:
        paras[last_num] = full_text[last_pos:].strip()
    return paras


def split_items(para_text: str) -> list[tuple[str, str]]:
    """Split a paragraph into its lettered sub-items, in alphabetical order."""
    out = []
    expected = "a"
    starts = []
    for m in _ITEM_START.finditer(para_text):
        if m.group(1) == expected:
            starts.append((m.group(1), m.start(), m.end()))
            expected = chr(ord(expected) + 1)
    for i, (letter, _s, e) in enumerate(starts):
        end = starts[i + 1][1] if i + 1 < len(starts) else len(para_text)
        out.append((letter, _norm(para_text[e:end])))
    return out


_TRAILING_HEADING = re.compile(r"\s+(?:[IVX]+\.\s+[A-Z]|Priority\s+\d\b).*$", re.S)


_TRAILING_LEVEL = re.compile(r"\s*Global and regional levels\s*$")
_FOOTNOTE_MARK = re.compile(r"(?<=[;.,a-z])\d{1,2}(?=\s|$)")
_TRAILING_AND = re.compile(r"[;,]?\s*(?:and)?\s*$")


def _norm(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    s = _TRAILING_HEADING.sub("", s)
    s = _TRAILING_LEVEL.sub("", s)
    s = _FOOTNOTE_MARK.sub("", s)
    return _TRAILING_AND.sub("", s).strip()


def _cut_target(s: str) -> str:
    """Drop footnote text that follows the last target on the page ("9. Categories ...")."""
    return re.sub(r"\.?\s+\d{1,2}\.\s+[A-Z].*$", "", s)


def short_label(text: str, n: int = 9) -> str:
    """First ~n words with a leading infinitive stripped ("To promote ...")."""
    t = re.sub(r"^(To|to)\s+", "", text)
    words = t.split()
    lab = " ".join(words[:n])
    return lab[0].upper() + lab[1:] + ("…" if len(words) > n else "")


def parse_framework(full_text: str) -> list[FrameworkItem]:
    paras = split_paragraphs(full_text)
    items: list[FrameworkItem] = []
    for letter, text in split_items(paras.get(TARGET_PARA, "")):
        text = _cut_target(text)
        items.append(FrameworkItem(f"T-{letter}", "target", None, "target",
                                   TARGET_PARA, letter, text, TARGET_NAMES.get(letter, short_label(text))))
    for para, (prio, level) in ACTION_PARAS.items():
        for letter, text in split_items(paras.get(para, "")):
            iid = f"P{prio}-{para}{letter}"
            items.append(FrameworkItem(iid, "action", prio, level,
                                       para, letter, text, SHORT.get(iid, short_label(text))))
    return items
