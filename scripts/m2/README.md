# Final study source

These are the research scripts used for the final course comparison. [The R Notebook](../../R/selector/final_report.Rmd) reproduces the reported metrics from the published evaluation records. Rerunning the original models uses the full local model and embedding inputs.

| Script | Original job |
| --- | --- |
| [model_extension.py](model_extension.py) | Extend the validation comparison with XGBoost, the word-and-character SVM, and soft votes. |
| [fit_locked_svm.py](fit_locked_svm.py) | Fit the locked SVM, learn the train-only calibration, and evaluate on the frozen test split. |
| [replay_retrieval.py](replay_retrieval.py) | Replay the existing queries and candidate sets with each source of trait scores. |

The [protocol](PROTOCOL.md) records the seed, fixed settings, evaluation split, and retrieval budget. The [classification receipt](../../reports/selector/m2/classification_run.json) and [replay receipt](../../reports/selector/m2/retrieval_verification.json) record the input hashes and run details. Keep `PROTOCOL.md` next to `fit_locked_svm.py`. For refitting, restore the hashed inputs from the receipts to their original paths, including `artifacts/selector/model-extension-2026-11-11/model_extension.py` and that directory's `comparison/validation_predictions.npz`. The scripts also rely on the prepared rows, saved R predictions, cached embeddings and query cases, and the recorded library versions.
