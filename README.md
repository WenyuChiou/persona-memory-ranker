# Persona Memory Selector

Can an AI agent find dialogue examples that express a requested trait? This DSCI 310 project trains a text classifier on labeled synthetic replies, then tests whether its scores help retrieve examples that fit the requested trait.

[Project showcase](https://wenyuchiou.github.io/persona-memory-ranker/) · [Final report](reports/selector/m2/README.md) · [Interactive demo in Traditional Chinese](https://wenyuchiou.github.io/persona-memory-ranker/selector/) · [Final slides](deliverables/selector/M2-final.pptx)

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

## Read or reproduce the study

1. **Data and EDA.** Start with [the data walkthrough in Traditional Chinese](deliverables/selector/DATA_WALKTHROUGH.md) or the [R EDA report](reports/selector/eda.html). Cleaning retained 99,656 of 100,000 records. Each source scenario's associated replies stay in one split.
2. **Final analysis.** The [results and reproduction guide](reports/selector/m2/README.md) links the [R Notebook](R/selector/final_report.Rmd), saved predictions, and selected examples. The notebook recalculates the held-out metrics from the published records.
3. **Models and retrieval.** The [R training pipeline](R/selector/train.R) fits regularized logistic regression and random forests. The [final Python research scripts](scripts/m2/README.md) cover XGBoost, the linear SVM, training-only calibration, and the locked retrieval replay. The [locked protocol](scripts/m2/PROTOCOL.md) records settings and inputs for the original model runs.
4. **Presentation.** The [final slides with speaker notes](deliverables/selector/M2-final.pptx) and [English transcript](deliverables/selector/M2-final-transcript.txt) explain the results in classroom terms.

The source data are [BIG5-CHAT](https://huggingface.co/datasets/wenkai-li/big5_chat), revision `adf1cd37997b498ff7b220827eaacdeb8aa6d905`, [Apache-2.0](docs/third-party/BIG5-CHAT-APACHE-2.0.txt). Its labels describe five traits at two settings in generated replies. The project code is [MIT-licensed](LICENSE).
