# Sendai policy mapper

Embeds ASEAN national disaster risk reduction plans and maps their text onto the
**Sendai Framework for Disaster Risk Reduction 2015–2030**: 7 global targets and 59
national and local actions across its four priorities. A static dashboard answers, for each
plan and item, "which passages did the search find, and what kind of evidence are they?",
with the page of every passage. Evaluation is machine-graded (two blind LLM runs with
verified quotes); see the method notes. A low rank means the search found less, not that a
plan neglects the item.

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

The dashboard also uses a second run with bge-m3 (int8 ONNX, about 570 MB, from an ONNX export
of `BAAI/bge-m3`) to flag items where the two models disagree:

```bash
python -m sendai_mapper.cli run --pdfs path/to/pdfs --backend bge-m3 --model models/bge-m3 --out data/bge-m3
# optional cross-encoder reranking of the top 20 passages (did not help on the benchmark):
python -m sendai_mapper.cli run --pdfs path/to/pdfs --backend bge-m3 --model models/bge-m3 \
    --reranker models/bge-reranker-v2-m3 --rerank-n 20 --out data/bge-m3-reranker
python scripts/regrade.py tasks      # blind grading batches for the benchmark judgements
python scripts/regrade.py merge RUN_A.jsonl RUN_B.jsonl && python scripts/regrade.py systems
python scripts/second_search.py candidates   # second search for low-ranked items, then grade
python scripts/second_search.py merge
```

## Layout

```
sources.yaml                 documents, URLs, fingerprints, countries without a plan
src/sendai_mapper/
  pdftext.py                 extraction, cleaning, passage chunking
  framework.py               Sendai PDF -> targets and actions (+ hand-written labels)
  embed.py                   e5 / bge-m3 embedders and bge reranker via onnxruntime
  commitment.py              cue-phrase tagging (experimental, negative result)
  match.py                   centred similarity, top-k score, control-query z-score
  controls.py, queries/      off-topic controls; Thai and Indonesian query sets
  cli.py                     pipeline
scripts/
  build_dashboard_data.py    data/ -> dashboard/data.json
  keyword_check.py           keyword-anchored retrieval check
  benchmark.py               v1 pooled benchmark (0-2 grades, superseded)
  regrade.py                 v2 evidence-type labels, blind double grading, quote check
  second_search.py           embedding + keyword second search for low-ranked items
bench/                       benchmark pairs and runs; regraded_v2.csv, second_search.csv
                             (machine labels, quotes, disagreement flag, blank human_label);
                             raw/ holds the grader outputs
data/                        pipeline outputs; validation_sample.csv for manual coding
dashboard/                   static dashboard
```

The source PDFs and model weights are not included in this repository. Each document belongs to its publisher.
