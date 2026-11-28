"""Load sources.yaml and identify downloaded PDFs by their text."""
from __future__ import annotations

from pathlib import Path

import yaml

from .pdftext import read_pages


def load_sources(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def identify(pdf_dir: str | Path, sources: dict, probe_pages: int = 10) -> dict[str, Path]:
    """Map source id -> PDF path by matching fingerprint phrases.

    Each PDF is assigned to the source whose fingerprints match most phrases in
    its first pages; ties and zero matches are left unassigned.
    """
    entries = [sources["framework"], *sources["documents"]]
    found: dict[str, Path] = {}
    for pdf in sorted(Path(pdf_dir).iterdir()):
        if pdf.suffix.lower() != ".pdf" and not _is_pdf(pdf):
            continue
        try:
            head = " ".join(" ".join(read_pages(pdf)[:probe_pages]).lower().split())
        except Exception:
            continue
        scored = sorted(((sum(fp in head for fp in e["fingerprint"]), e["id"]) for e in entries), reverse=True)
        (best, bid), (second, _) = scored[0], scored[1]
        if best > 0 and best > second and bid not in found:
            found[bid] = pdf
    return found


def _is_pdf(p: Path) -> bool:
    try:
        with open(p, "rb") as f:
            return f.read(5) == b"%PDF-"
    except OSError:
        return False
