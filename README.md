# Persona Memory Selector

Can an AI agent find dialogue examples that express a requested trait? This DSCI 310 project trains a text classifier on labeled synthetic replies, then tests whether its scores help retrieve examples that fit the requested trait.

[Project showcase](https://wenyuchiou.github.io/persona-memory-ranker/) · [Final report](reports/selector/m2/README.md) · [Interactive demo in Traditional Chinese](https://wenyuchiou.github.io/persona-memory-ranker/selector/) · [Project archive](#what-we-archived)

## What we found

| Held-out evaluation | Logistic baseline | Calibrated linear SVM |
| :--- | ---: | ---: |
| Trait classification accuracy, 14,577 replies | 59.2% | **75.1%** |
| Trait classification Macro-F1 | 0.588 | **0.751** |
| Mean share of selected examples that match the target label, 80 queries | 71.9% | **84.6%** |

The retrieval comparison uses the same queries, candidates, ranking weights, and context budget. Changing the source of the trait scores improved label match by **12.7 percentage points** (paired 95% interval, 6.8–18.6 points). The project evaluates synthetic labels and example selection. Whether the selected examples improve generated answers awaits blinded human evaluation.

## Try it with your own examples

Clone the repository and run from its root with Python 3.11 or newer. The first run downloads the pinned MiniLM text encoder.

```sh
git clone https://github.com/WenyuChiou/persona-memory-ranker.git
cd persona-memory-ranker
python -m pip install -e ".[encoder]"
pms retrieve --input examples/selector_request.json --output selection.json
```

Edit the [example request](examples/selector_request.json) to change the query, set one target trait, and provide dialogue examples the caller is authorized to use. The CLI returns selected original text, source references, and scores. The runnable CLI uses the bundled logistic classifier; the hosted demo displays the original validation cases and saved local model answers.

## What we archived

[Download the final course snapshot (ZIP)](https://github.com/WenyuChiou/persona-memory-ranker/archive/2a98d84e58409e1e8d7462573bbe395095ac8f76.zip) or [browse the pinned commit](https://github.com/WenyuChiou/persona-memory-ranker/tree/2a98d84e58409e1e8d7462573bbe395095ac8f76). The snapshot preserves the public course deliverables at commit `2a98d84`. To reproduce the analysis, start with the [final report and instructions](reports/selector/m2/README.md).

| Deliverable | What you can inspect or reuse |
| :--- | :--- |
| Runnable software | [Python selector](src/persona_memory_selector/) with the [bundled logistic model](models/selector/logistic.json), a [sample request](examples/selector_request.json), and the [interactive demo](https://wenyuchiou.github.io/persona-memory-ranker/selector/). |
| Data preparation | [Source revision and SHA-256](reports/selector/source_manifest.json), [cleaning summary](reports/selector/cleaning.json), and [R EDA](reports/selector/eda.html). Cleaning retained 99,656 of 100,000 records and grouped related replies before splitting. |
| Model and retrieval code | [R training](R/selector/train.R), [Python comparison and replay scripts](scripts/m2/README.md), and the [locked measurement protocol](scripts/m2/PROTOCOL.md). |
| Evaluation evidence | [Held-out predicted labels](reports/selector/m2/heldout_labels.csv), [results per query](reports/selector/m2/per_query.csv), and [selected examples](reports/selector/m2/selected_examples.csv). The [R Notebook](R/selector/final_report.Rmd) recalculates the headline metrics from these records. |
| Presentation | [Slides with speaker notes](deliverables/selector/M2-final.pptx), [English transcript](deliverables/selector/M2-final-transcript.txt), and [workflow diagram](deliverables/selector/figures/m2-workflow.png). |

The source data are [BIG5-CHAT](https://huggingface.co/datasets/wenkai-li/big5_chat), revision `adf1cd37997b498ff7b220827eaacdeb8aa6d905`, [Apache-2.0](docs/third-party/BIG5-CHAT-APACHE-2.0.txt). Its labels describe five traits at two settings in generated replies. The project code is [MIT-licensed](LICENSE).
