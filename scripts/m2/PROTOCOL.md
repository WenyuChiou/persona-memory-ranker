# Locked SVM holdout and retrieval protocol

Freeze before computing new test predictions or new retrieval outcomes.
Reuse the previously reported BIG5-CHAT group holdout. Its results were
available for the original pipeline, but its rows were excluded from the
validation-only SVM selection and two-model ensemble specification. No
configuration is selected or modified using this comparison.

- Fit on 69,783 training rows only. Use anonymized target replies, word TF-IDF
  (1–2 grams, 20,000 features) and character-within-word TF-IDF (3–5 grams,
  30,000 features), both min_df=3, sublinear TF, float32, sklearn defaults
  otherwise. Concatenate sparse blocks and use LinearSVC(C=1, dual=False,
  max_iter=3000, random_state=310), one versus rest.
- Train calibration on 3-fold GroupKFold out-of-fold training margins.
  Refit both vectorizers and the SVM within every fold. Fit a separate
  LogisticRegression(C=1, solver=lbfgs, max_iter=1000) sigmoid to each
  class's OOF margins and binary labels. Normalize the ten sigmoid outputs
  to sum to one. Score validation and test using the full-training SVM.
  Confirm the raw validation predictions match the exploratory artifact.
- Compare archived response-MiniLM logistic and a 50/50 soft vote with
  archived context-plus-reply TF-IDF logistic. Compute macro-F1, accuracy,
  per-class F1, multiclass log loss and Brier score (mean squared error summed
  across classes) where probabilities exist. Report raw and calibrated
  SVM results. Compare calibrated SVM with each comparator using 2,000 paired
  percentile bootstrap draws of test scenario groups (seed 310).
- On the 80 archived persona test queries, reproduce the original logistic
  selections, use the same 50 candidates, original context cosine, 0.75
  trait weight, selection algorithm, maximum 5 examples and 2,000 UTF-8
  bytes (the original conservative token upper bound). Swap only the ten-class
  probability source. Score labels only after selection. Primary endpoint:
  average per-query fraction of packed examples bearing the requested
  generation label. Also record any-match, cosine similarity, pack size,
  bytes and paired case-bootstrap intervals (2,000 draws, seed 310).
- This replay measures selected examples with synthetic labels. Reuse old
  responses only for replay provenance. No new generated answers, human
  ratings, graph retuning, external data or paid services.
