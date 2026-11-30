# DSCI 310 final results

Can machine learning identify the trait expressed in a reply, and can the resulting scores help an agent select examples of a requested trait? [BIG5-CHAT](https://huggingface.co/datasets/wenkai-li/big5_chat) supplies the ten labels as synthetic generation settings. Cleaning retained 99,656 of 100,000 source rows. Grouping related scenarios before splitting left 14,577 test replies in 1,239 held-out groups.

## Held-out classification

| Pipeline | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Response-only logistic regression | 59.2% | 0.588 |
| Two-model soft vote | 64.5% | 0.641 |
| Linear SVM | 74.9% | 0.749 |
| **Calibrated linear SVM** | **75.1%** | **0.751** |

The [validation comparison](validation.csv) considers multinomial logistic regression, random forests, XGBoost, two soft votes, and linear SVM. The strongest validation pipeline uses word and character TF-IDF. Three grouped folds within training produce the out-of-fold scores for calibration. [Results by label](per_class_f1.csv) and [paired group-bootstrap intervals](classification_intervals.csv) accompany the [test metrics](classification.csv).

![Macro-F1 on held-out replies for the four pipelines](svm-holdout-classification.png)

## Held-out example selection

| Classifier supplying trait scores | Mean target-label share |
| --- | ---: |
| Logistic regression | 71.9% |
| Two-model soft vote | 79.6% |
| **Calibrated linear SVM** | **84.6%** |

All three variants replay the same 80 queries with the same 50 candidates per query. Ranking uses 25% scenario similarity and 75% estimated target-label probability. The packer selects up to five examples within 2,000 UTF-8 bytes. The metric averages the fraction of selected examples carrying the requested label across queries. The calibrated SVM improves this measure by **12.7 percentage points** over logistic regression, with a paired 95% interval of 6.8 to 18.6 points.

![Average target-label share and paired confidence intervals](svm-holdout-retrieval.png)

The study measures recognition of generation labels and selection of examples under this protocol. Whether these examples improve generated answers remains open for blinded human evaluation. See the [locked protocol](../../../scripts/m2/PROTOCOL.md) and [replay verification](retrieval_verification.json).

## Reproduce the results from the saved evaluations

From the root of a clean checkout with Python 3.11 or newer, R, and Pandoc installed:

```sh
python -m pip install -e .
pms prepare
Rscript R/selector/bootstrap.R
Rscript -e 'source("R/common.R"); pmr_use_library(getwd()); pmr_use_pandoc(getwd()); rmarkdown::render("R/selector/final_report.Rmd")'
```

The data preparation command downloads the pinned public CSV, checks its SHA-256, and recreates the grouped rows. The [notebook](../../../R/selector/final_report.Rmd) audits cleaning and grouping, then recalculates classification metrics from [saved predictions](heldout_labels.csv) and computes selection results from the [selected examples](selected_examples.csv) and [query records](per_query.csv). The notebook uses the saved validation table and bootstrap intervals. [Training and replay source](../../../scripts/m2/README.md) documents the original model runs and their local prerequisites.

The [final presentation](../../../deliverables/selector/M2-final.pptx) and [English transcript](../../../deliverables/selector/M2-final-transcript.txt) follow the same analysis.
