"""Fixed train/validation-only selector comparisons; no test predictions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time
import warnings

import numpy as np
import scipy.sparse as sp
from sklearn import __version__ as sklearn_version
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
import xgboost as xgb

BASELINES = ("response_glmnet", "tfidf_glmnet", "response_rf", "context_glmnet", "context_rf")
BASE = "response_glmnet"
SEED = 310
ROUND_COUNT = 300
DEPTHS = (4, 6)
BOOTSTRAPS = 1500


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked_probs(prob, n, k):
    assert prob.shape == (n, k) and np.isfinite(prob).all()
    assert (prob >= 0).all() and np.allclose(prob.sum(axis=1), 1, atol=1e-6)
    return prob


def read_existing(root, output, rscript, ids):
    rcode = """
args <- commandArgs(trailingOnly=TRUE)
m <- readRDS(args[[1]])
v <- read.csv(args[[2]], check.names=FALSE)
for (k in names(m$candidates)) {
  p <- m$candidates[[k]]$probabilities
  stopifnot(nrow(p)==nrow(v), identical(colnames(p), m$class_order))
  if (k == "response_glmnet") stopifnot(max(abs(p-as.matrix(v[,m$class_order])))<1e-10)
  write.csv(data.frame(row_id=v$row_id,p,check.names=FALSE), file.path(args[[3]], paste0(k,".csv")), row.names=FALSE)
}
"""
    rfile = output / "export_saved_validation.R"
    rfile.write_text(rcode, encoding="utf-8")
    src = root / "artifacts/selector"
    subprocess.run([str(rscript), "--vanilla", str(rfile), str(src/"model_bundle.rds"),
                    str(src/"val_probabilities.csv"), str(output)], check=True, timeout=60)
    result, classes = {}, None
    for name in BASELINES:
        with (output / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)
        assert header[0] == "row_id" and [r[0] for r in rows] == ids
        if classes is None:
            classes = header[1:]
        assert header[1:] == classes and len(classes) == 10
        result[name] = checked_probs(np.array([r[1:] for r in rows], dtype=np.float64), len(ids), 10)
    return result, classes


def paired_group_intervals(truth, preds, groups, k):
    _, group_num = np.unique(groups, return_inverse=True)
    g = int(group_num.max()) + 1
    names = list(preds)
    counts = np.zeros((g, len(names), k, k), np.float32)
    for i, name in enumerate(names):
        np.add.at(counts[:, i], (group_num, truth, preds[name]), 1)
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(BOOTSTRAPS // 100):
        w = rng.multinomial(g, np.full(g, 1 / g), size=100).astype(np.float32)
        confusion = (w @ counts.reshape(g, -1)).reshape(100, len(names), k, k)
        diag = np.diagonal(confusion, axis1=2, axis2=3)
        denom = confusion.sum(2) + confusion.sum(3)
        f1 = np.divide(2 * diag, denom, out=np.zeros_like(diag), where=denom != 0).mean(2)
        draws.append(f1 - f1[:, [names.index(BASE)]])
    ci = np.quantile(np.concatenate(draws), [.025, .975], axis=0)
    return g, dict(zip(names, ci.T.tolist()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.cwd())
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--rscript", type=Path, default=Path("C:/Program Files/R/R-4.6.1/bin/Rscript.exe"))
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = cli.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = root/"artifacts/selector"
    rows_path = root/"data/processed/selector/rows.csv"
    npy = source/"features_response.npy"
    meta = source/"features_response.json"
    manifest = json.loads((root/"reports/selector/frozen.json").read_text(encoding="utf-8"))
    inputs = {str(p.relative_to(root).as_posix()): sha(p) for p in
              (rows_path, npy, meta, source/"model_bundle.rds", source/"val_probabilities.csv",
               root/"reports/selector/validation_metrics.csv")}
    for rel in ("data/processed/selector/rows.csv", "artifacts/selector/features_response.npy",
                "artifacts/selector/features_response.json", "artifacts/selector/model_bundle.rds"):
        expected = manifest["hashes"].get(rel) or manifest["artifact_hashes"][rel]
        assert inputs[rel] == expected, rel
    features = np.load(npy, mmap_mode="r")
    metadata = json.loads(meta.read_text(encoding="utf-8"))
    all_ids, splits = [], {"train": [], "val": []}
    with rows_path.open(encoding="utf-8", newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            all_ids.append(r["row_id"])
            if r["split"] in splits:
                splits[r["split"]].append((i, r["row_id"], r["label"], r["group_id"], r["model_response"]))
    assert features.shape == (99656, 384) and all_ids == metadata["row_ids"] and len(set(all_ids)) == len(all_ids)
    train, val = splits["train"], splits["val"]
    assert len(train) == 69783 and len(val) == 15296
    assert not {r[3] for r in train} & {r[3] for r in val}
    ids = [r[1] for r in val]
    prob, classes = read_existing(root, out, args.rscript, ids)
    y_train = np.array([classes.index(r[2]) for r in train])
    y = np.array([classes.index(r[2]) for r in val])
    groups = [r[3] for r in val]
    with (root/"reports/selector/validation_metrics.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            k = row["candidate"]
            measured = f1_score(y, prob[k].argmax(1), average="macro")
            assert abs(measured - float(row["validation_macro_f1"])) < 1e-12, k
    print("REPRODUCED frozen validation metrics for all five models; test excluded", flush=True)
    prob["soft_vote_logistic_tfidf"] = (prob[BASE] + prob["tfidf_glmnet"]) / 2

    x_train = features[[r[0] for r in train]]
    x_val = features[[r[0] for r in val]]
    assert np.isfinite(x_train).all() and np.isfinite(x_val).all()
    dtrain = xgb.QuantileDMatrix(x_train, label=y_train, max_bin=128, nthread=8)
    dval = xgb.QuantileDMatrix(x_val, ref=dtrain, max_bin=128, nthread=8)
    params = dict(objective="multi:softprob", num_class=10, tree_method="hist", max_bin=128,
                  eta=0.1, subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                  reg_lambda=2, nthread=8, seed=SEED, device=args.device)
    fits = {}
    for depth in DEPTHS:
        name = f"xgboost_depth{depth}"
        print("FITTING", name, args.device, ROUND_COUNT, flush=True)
        start = time.perf_counter()
        model = xgb.train({**params, "max_depth": depth}, dtrain, num_boost_round=ROUND_COUNT)
        actual = json.loads(model.save_config())["learner"]["generic_param"]["device"]
        assert actual.split(":")[0] == args.device, actual
        prob[name] = checked_probs(model.predict(dval, strict_shape=True), len(y), 10)
        model.save_model(out / f"{name}.ubj")
        fits[name] = {"elapsed_seconds": time.perf_counter()-start, "device": actual}
        print("FITTED", name, fits[name], flush=True)
    prob["soft_vote_logistic_tfidf_xgb6"] = (prob[BASE]+prob["tfidf_glmnet"]+prob["xgboost_depth6"])/3

    print("FITTING response word/character TF-IDF + LinearSVC", flush=True)
    start = time.perf_counter()
    train_text, val_text = [r[4] for r in train], [r[4] for r in val]
    word = TfidfVectorizer(ngram_range=(1,2), min_df=3, max_features=20000, sublinear_tf=True, dtype=np.float32)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), min_df=3, max_features=30000,
                           sublinear_tf=True, dtype=np.float32)
    svm = LinearSVC(C=1, dual=False, max_iter=3000, random_state=SEED)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConvergenceWarning)
        svm.fit(sp.hstack([word.fit_transform(train_text), char.fit_transform(train_text)], format="csr"), y_train)
    svm_pred = svm.predict(sp.hstack([word.transform(val_text), char.transform(val_text)], format="csr"))
    fits["response_word_char_svm"] = {"elapsed_seconds": time.perf_counter()-start,
                                     "word_features": len(word.vocabulary_), "char_features": len(char.vocabulary_)}
    print("FITTED response_word_char_svm", fits["response_word_char_svm"], flush=True)
    preds = {k: v.argmax(1) for k, v in prob.items()}
    preds["response_word_char_svm"] = svm_pred
    group_count, intervals = paired_group_intervals(y, preds, groups, len(classes))
    assert group_count == 1288
    base_f1 = f1_score(y, preds[BASE], average="macro")
    summaries, per_class = [], []
    for k, pred in preds.items():
        score = f1_score(y, pred, average="macro")
        summaries.append(dict(candidate=k, n=len(y), groups=group_count, macro_f1=score,
                              accuracy=float(np.mean(y == pred)), delta_vs_response_glmnet=score-base_f1,
                              delta_ci_low=intervals[k][0], delta_ci_high=intervals[k][1]))
        for label, f1 in zip(classes, f1_score(y, pred, average=None, labels=np.arange(len(classes)))):
            per_class.append(dict(candidate=k, label=label, f1=f1))
    for name, data in (("metrics", summaries), ("per_class_f1", per_class)):
        with (out/f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    np.savez_compressed(out/"validation_predictions.npz", row_ids=np.array(ids), truth=y,
                        group_ids=np.array(groups), classes=np.array(classes),
                        **{f"pred_{k}": v for k,v in preds.items()}, **{f"prob_{k}": v for k,v in prob.items()})
    payload = dict(scope="exploratory reused validation only; no new test evaluation", inputs_sha256=inputs,
                   xgboost_version=xgb.__version__, sklearn_version=sklearn_version,
                   xgboost_parameters=params, max_depths=DEPTHS, boosting_rounds=ROUND_COUNT,
                   model_fits=fits, bootstrap={"unit": "group_id", "resamples": BOOTSTRAPS, "seed": SEED,
                                               "paired": True, "adjusted_for_multiple_comparisons": False},
                   fixed_soft_votes={"soft_vote_logistic_tfidf": [BASE,"tfidf_glmnet"],
                                      "soft_vote_logistic_tfidf_xgb6": [BASE,"tfidf_glmnet","xgboost_depth6"]})
    (out/"protocol_and_run.json").write_text(json.dumps(payload, indent=2)+"\n", encoding="utf-8")
    for row in sorted(summaries, key=lambda r:r["macro_f1"], reverse=True):
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
