# Persona Memory Selector

This DSCI 310 project asks whether machine learning can identify the trait expressed in a written reply and whether its scores help an AI agent find examples that match a requested trait.

## The idea in plain language

Two replies about a weekend outing can express different reactions. One suggests trying something new, while another favors the familiar plan. Vector search can find both replies. A trait classifier adds a score that the selector can use to prioritize examples of the requested reaction.

The classifier reads one reply and predicts one of ten BIG5-CHAT generation labels. The selector uses the estimated target-trait probability alongside scenario similarity to reorder candidate examples.

## Complete project flow

1. **Download one fixed dataset version.** BIG5-CHAT contains 100,000 synthetic dialogue records with five Big Five traits, each generated at a high or low setting.
2. **Clean the records.** Remove rows without an input or response, preserve the original text and source row, replace names only in model input, and record every exclusion.
3. **Keep related scenarios together.** Ten personality versions of the same situation must stay in one split. This prevents the model from seeing a near-copy of a test question during training.
4. **Turn text into numbers.** TF-IDF represents distinctive words. A fixed MiniLM encoder represents semantic similarity. Long passages are processed in overlapping windows.
5. **Train and compare models.** The R logistic and random forest pipelines use grouped cross-validation for tuning. The validation comparison also includes XGBoost, soft-vote ensembles, and a linear SVM using word and character TF-IDF. The selected SVM uses three training folds to calibrate its scores.
6. **Build one shared candidate set.** For each new question, semantic similarity retrieves the same top 50 candidates for methods B, C, and D.
7. **Evaluate the classifier.** Score accuracy and Macro-F1 against the source labels on scenario-held-out replies.
8. **Evaluate example selection.** Replay the same 80 queries with the same candidates, ranking weights, five-example maximum, and 2,000-byte budget. Compare the match rate of selected examples when the source of the trait scores changes.

See the [Chinese data walkthrough](deliverables/selector/DATA_WALKTHROUGH.md) for row-level examples and the [study protocol](docs/SELECTOR_PROTOCOL.md) for the fixed experimental rules.

## Final course results

Cleaning retained 99,656 of 100,000 records. On 14,577 test replies from 1,239 scenario groups, the calibrated linear SVM achieved **75.1% accuracy and 0.751 Macro-F1**. The response-only logistic baseline achieved 59.2% accuracy and 0.588 Macro-F1.

Across the same 80 retrieval queries, the mean share of selected examples carrying the requested label increased from **71.9% with logistic scores to 84.6% with calibrated SVM scores**. The two-model ensemble scored 79.6%. A blinded evaluation is still needed to determine whether better example selection improves generated answers. See the [final report and reproducibility instructions](reports/selector/m2/README.md).

## Demo and course materials

- [Interactive demo for the original selector](https://wenyuchiou.github.io/persona-memory-ranker/selector/)
- [Final classification and selection results](reports/selector/m2/README.md)
- [R cleaning and EDA report](reports/selector/eda.html)
- [M0 proposal](deliverables/M0-proposal.md)
- [M1 presentation](deliverables/selector/M1-presentation-v4.pptx)
- [M2 final presentation with speaker notes](deliverables/selector/M2-final.pptx)
- [M2 English transcript](deliverables/selector/M2-final-transcript.txt)
- [M2 R Notebook](R/selector/final_report.Rmd)
- [Blind-review guide](deliverables/selector/REVIEW_GUIDE.md)

Formal rating pages and method keys stay local so the public repository cannot reveal the answer conditions to reviewers.

## Run the reusable selector

```powershell
python -m pip install -e ".[encoder]"
pms retrieve --input examples/selector_request.json --output selection.json
```

The command accepts a question, one target trait, and a list of permitted dialogue examples. It returns selected original text, source references, classification scores, and retrieval scores. It does not generate an AI answer.

## Reproduce the analysis

The [M2 notebook instructions](reports/selector/m2/README.md) show how to prepare BIG5-CHAT and reproduce the published metrics from saved predictions and selections. The original R pipeline and optional local generation study can also be run from the repository root:

```powershell
python -m pip install -e ".[encoder,test]"
Rscript R/selector/bootstrap.R
powershell -File scripts/run_selector.ps1 -Generate
Rscript R/selector/render.R
```

The generation stage requires local Ollama installations of `qwen2.5:7b` and `llama3.1:8b`. Raw data, embeddings, local response caches, blind-review files, and private method keys are excluded from Git.

## Data and research limits

The project uses [BIG5-CHAT](https://huggingface.co/datasets/wenkai-li/big5_chat), revision `adf1cd37997b498ff7b220827eaacdeb8aa6d905`. The official dataset card identifies the license as Apache-2.0.

The labels describe synthetic generation settings. They are not diagnoses, calibrated measurements of people, or proof of psychological causality. The project evaluates an AI role-playing method under controlled conditions.
