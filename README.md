# Sendai policy mapper

Embeds ASEAN national disaster risk reduction plans and maps their text onto the
**Sendai Framework for Disaster Risk Reduction 2015–2030**: 7 global targets and 59
national and local actions across its four priorities. A static dashboard shows, for each country,
which Sendai items its plan gives the least attention to, and the passages behind each score.

* Dashboard: `dashboard/index.html` (reads `dashboard/data.json`). Serve the folder with
  `python -m http.server -d dashboard` and open http://localhost:8000.
* Method, checks and limits: [`docs/METHOD.md`](docs/METHOD.md).

## Run

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .[dev]
# PDFs: download the URLs in sources.yaml into one folder (any file names; they are
# identified from their text). Model: tokenizer.json + onnx/model_quantized.onnx from
# huggingface.co/Xenova/multilingual-e5-small into models/multilingual-e5-small/
python -m sendai_mapper.cli run --pdfs path/to/pdfs --model models/multilingual-e5-small --out data
python scripts/build_dashboard_data.py
pytest
```

With `pip install -e .[st]`, `--backend st` uses sentence-transformers instead of ONNX.

## Layout

```
sources.yaml                 documents, URLs, fingerprints, countries without a plan
src/sendai_mapper/
  pdftext.py                 extraction, cleaning, passage chunking
  framework.py               Sendai PDF -> targets and actions (+ hand-written labels)
  embed.py                   multilingual-e5 via onnxruntime or sentence-transformers
  match.py                   centred similarity, top-k score, control-query z-score
  controls.py, queries/      off-topic controls; Thai and Indonesian query sets
  cli.py                     pipeline
scripts/
  build_dashboard_data.py    data/ -> dashboard/data.json
  keyword_check.py           keyword-anchored retrieval check
data/                        pipeline outputs; validation_sample.csv for manual coding
dashboard/                   static dashboard
```

The source PDFs and model weights are not included in this repository. Each document belongs to its publisher.
