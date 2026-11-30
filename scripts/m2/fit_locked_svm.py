"""Evaluate the locked text SVM and its train-only calibration."""

import argparse
import csv
import hashlib
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import scipy
from scipy.sparse import hstack
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

SEED = 310
FITS = ("response_glmnet", "tfidf_glmnet")
INPUT_HASHES = {
    "data/processed/selector/rows.csv": "e2e979f06a1b32a143cc41a5c37cdd4fd26bb0fecc624fdfdad287d1c0a26cdb",
    "artifacts/selector/test_probabilities.csv": "c06074781f07e41f4685a8e09cdb1235e84720d79e1c0a180407d2e74041aeaa",
    "artifacts/selector/model-extension-2026-11-11/model_extension.py": "d4f90b0e494dc7513ff783f73120f7cdaffe10627b1fb1377e0cba991f6f0487",
}
VALIDATION_PATH = "artifacts/selector/model-extension-2026-11-11/comparison/validation_predictions.npz"


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def dump_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_rows(root):
    splits = {"train": [], "val": [], "test": []}
    with (root / "data/processed/selector/rows.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            splits[row["split"]].append(
                (row["row_id"], row["group_id"], row["label"], row["model_response"])
            )
    assert len({r[0] for rows in splits.values() for r in rows}) == 99656
    assert [len(rows) for rows in splits.values()] == [69783, 15296, 14577]
    groups = [set(r[1] for r in rows) for rows in splits.values()]
    assert list(map(len, groups)) == [5853, 1288, 1239]
    assert len(set.union(*groups)) == sum(map(len, groups))
    return {split: tuple(np.asarray(col) for col in zip(*rows)) for split, rows in splits.items()}


def fit_svm(texts, truth):
    shared = dict(min_df=3, sublinear_tf=True, dtype=np.float32)
    word = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, **shared)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=30000, **shared)
    matrix = hstack([word.fit_transform(texts), char.fit_transform(texts)], format="csr")
    model = LinearSVC(C=1, dual=False, max_iter=3000, random_state=SEED)
    model.fit(matrix, truth)
    assert np.array_equal(model.classes_, np.arange(10))
    return word, char, model


def margins(bundle, texts):
    word, char, model = bundle
    matrix = hstack([word.transform(texts), char.transform(texts)], format="csr")
    scores = model.decision_function(matrix)
    assert scores.shape == (len(texts), 10) and np.isfinite(scores).all()
    return scores


def validate_probs(prob, n):
    assert prob.shape == (n, 10) and np.isfinite(prob).all()
    assert (prob >= 0).all() and (prob <= 1).all()
    assert np.allclose(prob.sum(axis=1), 1, rtol=0, atol=1e-8)
    return prob


def saved_baselines(root, ids, classes):
    by_id = {name: {} for name in FITS}
    with (root / "artifacts/selector/test_probabilities.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames[4:] == classes.tolist()
        for row in reader:
            if row["candidate"] in by_id:
                dest = by_id[row["candidate"]]
                assert row["row_id"] not in dest
                dest[row["row_id"]] = [float(row[cls]) for cls in classes]
    assert all(set(table) == set(ids) for table in by_id.values())
    original, tfidf = (validate_probs(np.array([by_id[k][i] for i in ids]), len(ids)) for k in FITS)
    return original, (original + tfidf) / 2


def paired_bootstrap(truth, predictions, groups):
    _, index = np.unique(groups, return_inverse=True)
    g, k = int(index.max()) + 1, 10
    models = list(predictions)
    counts = np.zeros((g, len(models), k, k), dtype=np.float32)
    for i, pred in enumerate(predictions.values()):
        np.add.at(counts[:, i], (index, truth, pred), 1)
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(20):
        weights = rng.multinomial(g, np.full(g, 1 / g), size=100).astype(np.float32)
        confusion = (weights @ counts.reshape(g, -1)).reshape(100, len(models), k, k)
        diag = np.diagonal(confusion, axis1=2, axis2=3)
        denom = confusion.sum(2) + confusion.sum(3)
        f1 = np.divide(2 * diag, denom, out=np.zeros_like(diag), where=denom != 0).mean(2)
        diffs.append(f1[:, [models.index("svm_calibrated")]] - f1)
    bounds = np.quantile(np.concatenate(diffs), [.025, .975], axis=0)
    return dict(zip(models, bounds.T))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    protocol = Path(__file__).with_name("PROTOCOL.md")
    assert protocol.is_file(), "The protocol must be present before scoring"
    for name, expected in INPUT_HASHES.items():
        assert sha(root / name) == expected, name
    out.mkdir(parents=True, exist_ok=False)
    splits = load_rows(root)
    train_ids, train_groups, train_labels, train_text = splits["train"]
    classes = np.unique(train_labels)
    assert len(classes) == 10 and all(np.isin(s[2], classes).all() for s in splits.values())
    train_truth = np.searchsorted(classes, train_labels)
    warnings.filterwarnings("error", category=ConvergenceWarning)

    oof = np.full((len(train_text), 10), np.nan)
    fold_index = np.full(len(train_text), -1)
    start = time.perf_counter()
    for i, (fit, held) in enumerate(GroupKFold(n_splits=3).split(train_text, train_truth, train_groups)):
        assert not set(train_groups[fit]) & set(train_groups[held])
        assert (fold_index[held] == -1).all()
        print(f"OOF fold {i+1}/3: fit {len(fit)}, held {len(held)}", flush=True)
        fold_bundle = fit_svm(train_text[fit], train_truth[fit])
        oof[held] = margins(fold_bundle, train_text[held])
        fold_index[held] = i
    assert np.isfinite(oof).all() and (fold_index >= 0).all()
    calibrators = [
        LogisticRegression(C=1, solver="lbfgs", max_iter=1000).fit(oof[:, [k]], train_truth == k)
        for k in range(10)
    ]
    assert all(m.coef_[0, 0] > 0 for m in calibrators)
    np.savez_compressed(out / "train_oof_margins.npz", row_ids=train_ids, groups=train_groups,
                        classes=classes, truth=train_truth, fold=fold_index, margins=oof)

    print("Fit frozen SVM on all training rows", flush=True)
    bundle = fit_svm(train_text, train_truth)
    val_ids, val_groups, val_labels, val_text = splits["val"]
    val_pred = margins(bundle, val_text).argmax(axis=1)
    with np.load(root / VALIDATION_PATH, allow_pickle=False) as saved:
        for observed, key in [(classes, "classes"), (val_ids, "row_ids"), (val_groups, "group_ids"),
                              (np.searchsorted(classes, val_labels), "truth"),
                              (val_pred, "pred_response_word_char_svm")]:
            assert np.array_equal(observed, saved[key]), f"Validation reproduction failed: {key}"
    print(f"Exact validation prediction parity: {len(val_pred)} rows", flush=True)
    joblib.dump({"word": bundle[0], "char": bundle[1], "model": bundle[2], "classes": classes,
                 "calibrators": calibrators}, out / "svm_calibrated.joblib", compress=3)

    ids, groups, labels, texts = splits["test"]
    truth = np.searchsorted(classes, labels)
    scores = margins(bundle, texts)
    raw = scores.argmax(axis=1)
    sigmoids = np.column_stack([m.predict_proba(scores[:, [k]])[:, 1] for k, m in enumerate(calibrators)])
    prob = validate_probs(sigmoids / sigmoids.sum(axis=1, keepdims=True), len(truth))
    logistic, ensemble = saved_baselines(root, ids, classes)
    probs = {"logistic": logistic, "ensemble": ensemble, "svm_calibrated": prob}
    predictions = {name: values.argmax(axis=1) for name, values in probs.items()}
    predictions["svm_raw"] = raw
    intervals = paired_bootstrap(truth, predictions, groups)
    per_class = []
    metrics = []
    onehot = np.eye(10)[truth]
    for name, pred in predictions.items():
        values = probs.get(name)
        scores_by_class = f1_score(truth, pred, labels=np.arange(10), average=None)
        metrics.append(dict(model=name, n=len(ids), groups=len(np.unique(groups)),
                            macro_f1=float(scores_by_class.mean()), accuracy=accuracy_score(truth, pred),
                            log_loss=log_loss(truth, values, labels=np.arange(10)) if values is not None else "",
                            brier=np.square(values - onehot).sum(axis=1).mean() if values is not None else ""))
        per_class.extend(dict(model=name, label=cls, f1=f1, n=int((truth == k).sum()))
                         for k, (cls, f1) in enumerate(zip(classes, scores_by_class)))
    assert abs(metrics[0]["macro_f1"] - .5877555) < 1e-7
    by_model = {row["model"]: row for row in metrics}
    dump_csv(out / "metrics.csv", metrics)
    dump_csv(out / "per_class_f1.csv", per_class)
    dump_csv(out / "paired_intervals.csv", [
        dict(model="svm_calibrated", comparator=name,
             delta_macro_f1=by_model["svm_calibrated"]["macro_f1"] - by_model[name]["macro_f1"],
             ci_low=intervals[name][0], ci_high=intervals[name][1], draws=2000)
        for name in ("logistic", "ensemble", "svm_raw")
    ])
    np.savez_compressed(out / "holdout_predictions.npz", row_ids=ids, group_ids=groups, classes=classes,
                        truth=truth, prob_logistic=logistic, prob_ensemble=ensemble,
                        prob_svm=prob, pred_svm_raw=raw)
    summary = dict(
        source_sha256={**INPUT_HASHES, VALIDATION_PATH: sha(root / VALIDATION_PATH)},
        protocol_sha256=sha(protocol), script_sha256=sha(Path(__file__)),
        versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__,
                      joblib=joblib.__version__),
        elapsed_seconds=time.perf_counter()-start,
        fold_sizes=np.bincount(fold_index).tolist(),
        validation_exact_matches=len(val_pred),
        training_rows=len(train_ids), train_groups=len(np.unique(train_groups)),
        word_features=len(bundle[0].vocabulary_), char_features=len(bundle[1].vocabulary_),
        test_predictions_changed_by_calibration=int((raw != predictions["svm_calibrated"]).sum()),
        artifacts_sha256={p.name: sha(p) for p in sorted(out.iterdir())},
    )
    (out / "run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
